import numpy as np
from thermoinspect.simulate import surface_temperature, make_dataset
from thermoinspect.features import tsr, contrast_snr
from thermoinspect.depth import DepthCalibration, half_rise_time
from thermoinspect import report


def test_shallow_defect_is_hotter_and_earlier():
    t = np.geomspace(0.05, 20, 200)
    sound, shallow, deep = surface_temperature(t, [4e-3, 0.8e-3, 2.4e-3]).T
    c_sh, c_dp = (shallow - sound) / sound, (deep - sound) / sound
    assert c_sh.max() > c_dp.max() > 0
    assert t[np.argmax(c_sh >= 0.5 * c_sh.max())] < t[np.argmax(c_dp >= 0.5 * c_dp.max())]


def test_semi_infinite_limit():
    t = np.array([0.1, 1.0])
    T = surface_temperature(t, [1.0])[:, 0]           # 1 m thick: no reflection within 1 s
    assert np.allclose(T, 1 / np.sqrt(np.pi * t), rtol=1e-6)


def test_dataset_has_ground_truth():
    s = make_dataset(2, seed=0)[0]
    assert s["seq"].shape == (100, 64, 64)
    assert set(np.unique(s["mask"])) == {0} | {d["id"] for d in s["defects"]}


def test_tsr_improves_snr_over_raw_frame():
    s = make_dataset(1, seed=5)[0]
    d1, _ = tsr(s["t"], s["seq"])
    raw = max(contrast_snr(f, s["mask"])[1] for f in s["seq"])
    der = max(contrast_snr(f, s["mask"])[1] for f in d1)
    assert der > raw


def test_depth_calibration_is_accurate():
    cal = DepthCalibration().fit(make_dataset(120, seed=1))
    errs = []
    for s in make_dataset(40, seed=2):
        for d in s["defects"]:
            th = half_rise_time(s["t"], s["seq"], s["mask"] == d["id"], s["mask"] == 0)
            if th:
                errs.append(abs(cal.predict(th) - d["depth_mm"]))
    assert np.mean(errs) < 0.25


def test_grounding_check_catches_invented_numbers():
    defs = [{"id": 1, "area_mm2": 12.5, "centroid_mm": [3.0, 4.5], "depth_mm": 1.1, "severity": "moderate"}]
    text = report.render(defs, "S-007")
    assert report.grounding_check(text, defs)[0]
    assert not report.grounding_check(text.replace("1.1 mm", "0.7 mm"), defs)[0]
