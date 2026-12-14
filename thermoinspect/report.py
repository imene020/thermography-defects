"""Grounded inspection reports.

The measurement pipeline produces a JSON of defects (id, area, centroid,
estimated depth, severity). The text report is generated ONLY from that
JSON, and a check verifies that every number in the text appears in the
JSON, so a language model (or a template) can never introduce a value that
was not measured. This mirrors the "rules decide, the LLM explains" design
used in LabLens. A vision-language model can be plugged in to phrase the
report; the check stays the same.
"""
import json, re
import numpy as np
from scipy.ndimage import label
from .depth import half_rise_time

PX_MM = 0.5  # assumed pixel size (mm)


def severity(area_mm2, depth_mm):
    if area_mm2 >= 15 and depth_mm <= 1.2:
        return "major"
    if area_mm2 >= 15 or depth_mm <= 1.2:
        return "moderate"
    return "minor"


def measure(spec, pred_mask, calib, min_px=8):
    lab, n = label(pred_mask)
    sound = ~pred_mask
    out = []
    for k in range(1, n + 1):
        reg = lab == k
        if reg.sum() < min_px:
            continue
        th = half_rise_time(spec["t"], spec["seq"], reg, sound)
        depth = calib.predict(th) if th else None
        yy, xx = np.nonzero(reg)
        area = float(reg.sum() * PX_MM ** 2)
        out.append({"id": len(out) + 1, "area_mm2": round(area, 1),
                    "centroid_mm": [round(float(yy.mean()) * PX_MM, 1), round(float(xx.mean()) * PX_MM, 1)],
                    "depth_mm": round(depth, 2) if depth else None,
                    "severity": severity(area, depth if depth else 9)})
    return out


def render(defects, specimen_id="S-001"):
    if not defects:
        return f"Specimen {specimen_id}: no subsurface defect detected."
    lines = [f"Specimen {specimen_id}: {len(defects)} subsurface defect(s) detected."]
    for d in defects:
        dep = f"at an estimated depth of {d['depth_mm']} mm" if d["depth_mm"] else "at an undetermined depth"
        lines.append(f"Defect {d['id']} ({d['severity']}): area {d['area_mm2']} mm², centred at "
                     f"({d['centroid_mm'][0]}, {d['centroid_mm'][1]}) mm, {dep}.")
    return "\n".join(lines)


def grounding_check(text, defects):
    """Every number in the text must be a value present in the JSON (or an id/count)."""
    allowed = {str(len(defects))}
    for d in defects:
        for v in [d["id"], d["area_mm2"], d["depth_mm"], *d["centroid_mm"]]:
            if v is not None:
                allowed.add(str(v))
    body = re.sub(r"^Specimen [^:]+:", "", text)          # the specimen identifier is not a measurement
    nums = re.findall(r"\d+(?:\.\d+)?", body)
    bad = [n for n in nums if n not in allowed]
    return len(bad) == 0, bad
