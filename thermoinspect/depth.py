"""Defect depth from the timing of thermal contrast.

Heat reaches a defect at depth d after a time of order d²/α, so deeper
defects show contrast later. For each detected region we compute the
running contrast against a ring of sound material around it and take the
half-rise time t½ (first time the contrast reaches half its maximum).
A log-log calibration fitted on training specimens maps t½ to depth:
log d = a·log t½ + b. (In pure 1-D conduction a = 0.5; lateral diffusion
and blur change it, which is why it is calibrated.)
"""
import numpy as np
from scipy.ndimage import binary_dilation


def half_rise_time(t, seq, region, sound):
    ring = binary_dilation(region, iterations=4) & sound & ~region
    if ring.sum() < 5 or region.sum() == 0:
        return None
    ref = seq[:, ring].mean(1)
    c = (seq[:, region].mean(1) - ref) / ref
    if c.max() <= 0:
        return None
    return float(t[np.argmax(c >= 0.5 * c.max())])


class DepthCalibration:
    def fit(self, specimens):
        x, y = [], []
        for s in specimens:
            sound = s["mask"] == 0
            for d in s["defects"]:
                th = half_rise_time(s["t"], s["seq"], s["mask"] == d["id"], sound)
                if th:
                    x.append(np.log(th)); y.append(np.log(d["depth_mm"]))
        self.a, self.b = np.polyfit(x, y, 1)
        return self

    def predict(self, t_half):
        return float(np.exp(self.a * np.log(t_half) + self.b))
