"""Learned representations and segmentation (PyTorch, CPU-friendly).

MaskedSeqAE: per-pixel 1-D autoencoder that reconstructs a thermal curve from
a randomly masked and noised copy, inspired by masked sequence autoencoding
for thermography (Salah et al.). Its latent codes form a few denoised
"latent images" per specimen.

UNet: a small U-Net that segments defects from a stack of input channels
(latent images, PCT components or TSR derivatives).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedSeqAE(nn.Module):
    def __init__(self, T, latent=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(T, 64), nn.GELU(), nn.Linear(64, latent))
        self.dec = nn.Sequential(nn.Linear(latent, 64), nn.GELU(), nn.Linear(64, T))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def normalise_curves(seq):
    T = seq.shape[0]
    X = np.log(np.clip(seq.reshape(T, -1).T, 1e-6, None))       # pixels × time
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


def train_masked_ae(specimens, latent=4, epochs=300, mask_ratio=0.5, seed=0):
    torch.manual_seed(seed)
    X = np.concatenate([normalise_curves(s["seq"]) for s in specimens])
    X = torch.tensor(X, dtype=torch.float32)
    model = MaskedSeqAE(X.shape[1], latent)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        idx = torch.randint(len(X), (2048,), generator=g)
        x = X[idx]
        keep = (torch.rand(x.shape, generator=g) > mask_ratio).float()
        xin = x * keep + 0.05 * torch.randn(x.shape, generator=g)
        rec, _ = model(xin)
        loss = F.mse_loss(rec, x)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def latent_images(model, spec):
    X = torch.tensor(normalise_curves(spec["seq"]), dtype=torch.float32)
    with torch.no_grad():
        z = model.enc(X).numpy()
    H, W = spec["mask"].shape
    return z.T.reshape(-1, H, W)


class UNet(nn.Module):
    def __init__(self, c_in, c=16):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
        self.e1, self.e2, self.e3 = block(c_in, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), block(4 * c, 2 * c)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1)); d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def standardise(stack):
    s = np.asarray(stack, dtype=np.float32)
    return (s - s.mean((1, 2), keepdims=True)) / (s.std((1, 2), keepdims=True) + 1e-6)


def train_unet(inputs, masks, epochs=150, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(np.stack([standardise(i) for i in inputs]))
    Y = torch.tensor(np.stack([(m > 0).astype(np.float32) for m in masks]))[:, None]
    net = UNet(X.shape[1]); opt = torch.optim.Adam(net.parameters(), 2e-3)
    pos = Y.mean().item()
    for _ in range(epochs):
        for b in torch.randperm(len(X)).split(16):
            xb, yb = X[b], Y[b]
            if torch.rand(1) < 0.5: xb, yb = xb.flip(-1), yb.flip(-1)
            if torch.rand(1) < 0.5: xb, yb = xb.flip(-2), yb.flip(-2)
            logits = net(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=torch.tensor((1 - pos) / pos)) \
                + (1 - (2 * (torch.sigmoid(logits) * yb).sum() + 1) / (torch.sigmoid(logits).sum() + yb.sum() + 1))
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def predict(net, inp):
    with torch.no_grad():
        return (torch.sigmoid(net(torch.tensor(standardise(inp))[None]))[0, 0] > 0.5).numpy()
