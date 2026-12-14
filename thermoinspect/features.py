"""Classical thermography processing.

- TSR (Shepard's thermographic signal reconstruction): fit a low-order
  polynomial to log T vs log t per pixel; the first and second log-derivatives
  are much less noisy than raw frames and less sensitive to uneven heating.
- PCT (principal component thermography): SVD of the standardised pixel
  sequences; the leading components separate heating patterns from defects.
- Contrast and SNR between defect and sound regions.
"""
import numpy as np


def tsr(t, seq, order=5):
    T, H, W = seq.shape
    lt = np.log(t)
    y = np.log(np.clip(seq.reshape(T, -1), 1e-6, None))
    V = np.vander(lt, order + 1)
    coef, *_ = np.linalg.lstsq(V, y, rcond=None)
    powers = np.arange(order, -1, -1)
    d1 = sum(coef[i] * powers[i] * lt[:, None] ** max(powers[i] - 1, 0) for i in range(order))
    d2 = sum(coef[i] * powers[i] * (powers[i] - 1) * lt[:, None] ** max(powers[i] - 2, 0) for i in range(order - 1))
    return d1.reshape(T, H, W), d2.reshape(T, H, W)


def pct(seq, k=4):
    T, H, W = seq.shape
    X = seq.reshape(T, -1)
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[:k].reshape(k, H, W)


def contrast_snr(img, mask):
    d, s = img[mask > 0], img[mask == 0]
    if len(d) == 0:
        return 0.0, 0.0
    c = abs(d.mean() - s.mean())
    return float(c / (abs(s.mean()) + 1e-9)), float(20 * np.log10(c / (s.std() + 1e-12)))


def best_frame(feature_stack, mask):
    """Index and SNR of the most informative frame/component (oracle choice,
    used only to report the best achievable SNR of a representation)."""
    snrs = [contrast_snr(f, mask)[1] for f in feature_stack]
    i = int(np.argmax(snrs))
    return i, snrs[i]
