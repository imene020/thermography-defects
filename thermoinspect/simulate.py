"""Synthetic pulsed (flash) thermography of composite plates.

1-D conduction through the thickness, per pixel. After an instantaneous flash
of energy Q on the front face of a plate of thickness L with an adiabatic back
face, the front-face temperature rise is (method of images)

    T(t) = Q / (e·sqrt(π t)) · [1 + 2 Σ_{n≥1} exp(-n² L² / (α t))]

A delamination (air gap) at depth d < L acts as an adiabatic boundary, so the
pixels above it behave like a thinner plate: they stay hotter, and the
excess appears later for deeper defects (t ~ d²/α). We add lateral diffusion
(per-frame Gaussian blur growing with time), non-uniform heating, a slow
drift and camera noise. Every specimen comes with ground-truth masks and
depths, so detection, segmentation and depth estimation can be scored.
Defaults loosely follow CFRP (α ≈ 4e-7 m²/s) and a 4 mm plate.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

ALPHA = 4e-7          # thermal diffusivity (m²/s)
PLATE = 4e-3          # plate thickness (m)
EFFUS = 1.0           # effusivity scale (arbitrary units)


def surface_temperature(t, depth, n_terms=30):
    t = np.asarray(t)[:, None]
    depth = np.atleast_1d(depth)[None, :]
    n = np.arange(1, n_terms + 1)[:, None, None]
    images = np.exp(-(n ** 2) * depth ** 2 / (ALPHA * t)).sum(0)
    return 1.0 / (EFFUS * np.sqrt(np.pi * t)) * (1 + 2 * images)


def make_specimen(rng, size=64, n_frames=100, t_max=20.0, max_defects=4, noise=0.02):
    t = np.geomspace(0.05, t_max, n_frames)                       # seconds, log-spaced like real acquisitions
    depth_map = np.full((size, size), PLATE)
    mask = np.zeros((size, size), dtype=np.int32)                 # 0 = sound, k = defect k
    defects = []
    yy, xx = np.mgrid[:size, :size]
    for k in range(1, int(rng.integers(1, max_defects + 1)) + 1):
        r = rng.uniform(2, 8)
        cy, cx = rng.uniform(r + 2, size - r - 2, 2)
        d = rng.uniform(0.4e-3, 3.2e-3)
        shape = (yy - cy) ** 2 / r ** 2 + (xx - cx) ** 2 / (r * rng.uniform(0.6, 1.4)) ** 2 <= 1
        shape &= mask == 0
        if shape.sum() < 10:
            continue
        mask[shape] = k
        depth_map[shape] = d
        defects.append({"id": k, "depth_mm": d * 1e3, "area_px": int(shape.sum()),
                        "centroid": [float(yy[shape].mean()), float(xx[shape].mean())]})
    uniq, inv = np.unique(depth_map, return_inverse=True)
    curves = surface_temperature(t, uniq)[:, inv].reshape(len(t), size, size)
    seq = np.empty_like(curves)
    for i, ti in enumerate(t):
        sigma = 0.6 + 2.2 * np.sqrt(ti / t_max)                   # lateral diffusion blurs contrast over time
        seq[i] = gaussian_filter(curves[i], sigma)
    phase = rng.uniform(0, 2 * np.pi)
    heat = 1 + 0.35 * (xx / size - 0.5) + 0.25 * np.sin(yy / size * np.pi + phase)   # non-uniform flash
    seq = seq * heat[None] + 0.02 * (t / t_max)[:, None, None]
    seq += rng.normal(0, noise, seq.shape) * seq.mean()
    return {"t": t, "seq": seq.astype(np.float32), "mask": mask, "depth_map": depth_map, "defects": defects}


def make_dataset(n, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return [make_specimen(rng, **kw) for _ in range(n)]
