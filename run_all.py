"""Full study: representations, segmentation, depth and grounded reports.
Writes results/REPORT.md, results/metrics.json and figures.

    python run_all.py           # ~3 minutes on CPU
    python run_all.py --quick
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import label

from thermoinspect.simulate import make_dataset
from thermoinspect.features import tsr, pct, best_frame
from thermoinspect.models import train_masked_ae, latent_images, train_unet, predict
from thermoinspect.depth import DepthCalibration, half_rise_time
from thermoinspect import report

OUT = Path("results")


def inputs_for(spec, kind, ae=None):
    t, seq = spec["t"], spec["seq"]
    idx = np.linspace(10, len(t) - 1, 4).astype(int)
    if kind == "raw frames":
        return seq[idx]
    if kind == "PCT":
        return pct(seq, 4)
    if kind == "TSR":
        d1, d2 = tsr(t, seq)
        return np.concatenate([d1[idx[:2]], d2[idx[:2]]])
    if kind == "masked AE latents":
        return latent_images(ae, spec)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def main(quick):
    OUT.mkdir(exist_ok=True); torch.set_num_threads(2)
    n_tr, n_te = (40, 15) if quick else (120, 40)
    train, test = make_dataset(n_tr, seed=1), make_dataset(n_te, seed=2)
    ae = train_masked_ae(train[:40], epochs=150 if quick else 400)
    calib = DepthCalibration().fit(train)
    res = {"setup": {"train": n_tr, "test": n_te, "image": "64x64", "frames": 100,
                     "depth_calibration": {"a": float(calib.a), "b": float(calib.b)}}}

    # 1. Signal quality of each representation (best frame/component, averaged over test)
    snr = {k: [] for k in ["raw", "TSR d1", "TSR d2", "PCT", "masked AE"]}
    for s in test:
        m = s["mask"]
        if m.max() == 0: continue
        d1, d2 = tsr(s["t"], s["seq"])
        snr["raw"].append(best_frame(s["seq"], m)[1]); snr["TSR d1"].append(best_frame(d1, m)[1])
        snr["TSR d2"].append(best_frame(d2, m)[1]); snr["PCT"].append(best_frame(pct(s["seq"]), m)[1])
        snr["masked AE"].append(best_frame(latent_images(ae, s), m)[1])
    res["snr_db"] = {k: round(float(np.mean(v)), 2) for k, v in snr.items()}

    # 2. Segmentation with a U-Net on each representation
    kinds = ["raw frames", "PCT", "TSR", "masked AE latents"]
    seg, preds = {}, {}
    for kind in kinds:
        net = train_unet([inputs_for(s, kind, ae) for s in train], [s["mask"] for s in train],
                         epochs=40 if quick else 120)
        P = [predict(net, inputs_for(s, kind, ae)) for s in test]
        preds[kind] = P
        ious = [iou(p, s["mask"] > 0) for p, s in zip(P, test)]
        det = {"shallow (<1.2 mm)": [], "mid (1.2–2.2 mm)": [], "deep (>2.2 mm)": []}
        fp = 0
        for p, s in zip(P, test):
            for d in s["defects"]:
                reg = s["mask"] == d["id"]
                hit = (p & reg).sum() / reg.sum() >= 0.5
                key = "shallow (<1.2 mm)" if d["depth_mm"] < 1.2 else "mid (1.2–2.2 mm)" if d["depth_mm"] <= 2.2 else "deep (>2.2 mm)"
                det[key].append(hit)
            lab, n = label(p)
            fp += sum(1 for k in range(1, n + 1) if ((lab == k) & (s["mask"] > 0)).sum() == 0 and (lab == k).sum() >= 8)
        seg[kind] = {"iou": round(float(np.mean(ious)), 3),
                     "detection_rate": {k: round(float(np.mean(v)), 3) if v else None for k, v in det.items()},
                     "false_positive_regions": int(fp)}
    res["segmentation"] = seg
    best = max(seg, key=lambda k: seg[k]["iou"])
    res["best_representation"] = best

    # 3. Depth estimation: oracle masks vs predicted masks
    err_or, err_pr = [], []
    for p, s in zip(preds[best], test):
        sound_true = s["mask"] == 0
        for d in s["defects"]:
            reg = s["mask"] == d["id"]
            th = half_rise_time(s["t"], s["seq"], reg, sound_true)
            if th: err_or.append(abs(calib.predict(th) - d["depth_mm"]))
            pr = p & reg
            if pr.sum() >= 8:
                th = half_rise_time(s["t"], s["seq"], pr, ~p)
                if th: err_pr.append(abs(calib.predict(th) - d["depth_mm"]))
    res["depth_mae_mm"] = {"true_masks": round(float(np.mean(err_or)), 3),
                           "predicted_masks": round(float(np.mean(err_pr)), 3), "n_defects": len(err_pr)}

    # 4. Grounded reports
    ok = 0
    examples = []
    for i, (p, s) in enumerate(zip(preds[best], test)):
        defs = report.measure(s, p, calib)
        text = report.render(defs, f"S-{i + 1:03d}")
        good, bad = report.grounding_check(text, defs)
        ok += good
        if i < 2: examples.append({"json": defs, "text": text})
    res["reports"] = {"grounded": ok, "total": len(test), "examples": examples}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))

    # Figure: one specimen through the pipeline
    s, p = test[0], preds[best][0]
    d1, _ = tsr(s["t"], s["seq"])
    fig, ax = plt.subplots(1, 5, figsize=(13, 2.9))
    panels = [(s["seq"][40], "raw frame"), (d1[60], "TSR 1st derivative"), (pct(s["seq"])[1], "PCT component"),
              (latent_images(ae, s)[0], "masked-AE latent"), (None, "U-Net vs ground truth")]
    for a, (img, title) in zip(ax, panels):
        if img is None:
            a.imshow(s["mask"] > 0, cmap="Greys", alpha=.35); a.contour(p, colors="r", linewidths=1.2)
        else:
            a.imshow(img, cmap="inferno")
        a.set_title(title, fontsize=9); a.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "pipeline.png", dpi=130); plt.close()

    L = ["# Results", "", f"{n_tr} training and {n_te} test specimens (64×64 px, 100 frames, 0.05–20 s), 1–4 delaminations at 0.4–3.2 mm, heavy noise and uneven heating.", "",
         "## Signal quality (best frame or component, mean SNR in dB over test specimens)", "",
         "| Raw | TSR 1st deriv. | TSR 2nd deriv. | PCT | Masked AE |", "|---|---|---|---|---|",
         "| " + " | ".join(f"{res['snr_db'][k]:.1f}" for k in ["raw", "TSR d1", "TSR d2", "PCT", "masked AE"]) + " |", "",
         "## Segmentation (U-Net per input representation)", "",
         "| Input | IoU | Detected: shallow | mid | deep | False-positive regions |", "|---|---|---|---|---|---|"]
    for k, v in seg.items():
        dr = v["detection_rate"]
        L.append(f"| {k} | {v['iou']:.3f} | " + " | ".join("–" if dr[x] is None else f"{dr[x]:.2f}" for x in dr) + f" | {v['false_positive_regions']} |")
    L += ["", f"## Depth estimation (half-rise time, calibrated log d = {calib.a:.2f}·log t½ {calib.b:+.2f})", "",
          f"Mean absolute error: **{res['depth_mae_mm']['true_masks']:.3f} mm** with true masks, **{res['depth_mae_mm']['predicted_masks']:.3f} mm** with the U-Net's masks ({res['depth_mae_mm']['n_defects']} defects).", "",
          f"## Grounded reports\n\n{ok}/{len(test)} reports passed the number-grounding check.\n\nExample:\n\n```\n{examples[0]['text']}\n```"]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
