# thermography-defects: detection, segmentation and depth of subsurface defects in pulsed infrared thermography

Active (pulsed) infrared thermography inspects composite parts by flashing the surface and filming how it cools: material above a delamination stays warmer, and the delay before that contrast appears depends on the defect's depth. This repository is a compact, fully reproducible pipeline that goes from raw thermal sequences to a **grounded inspection report**:

1. **Simulation** of flash thermography on CFRP-like plates (1-D conduction with the method of images, lateral diffusion, uneven heating, drift, camera noise), with ground-truth masks and depths for every defect.
2. **Classical processing:** thermographic signal reconstruction (TSR, log-derivatives) and principal component thermography (PCT).
3. **Learned representation:** a per-pixel **masked sequence autoencoder** that reconstructs each thermal curve from a masked, noised copy, inspired by recent work on masked autoencoding for active thermography, producing denoised latent images.
4. **Segmentation:** a small U-Net trained on each representation, scored by IoU and by detection rate per depth band.
5. **Depth estimation** from the half-rise time of each defect's thermal contrast, with a log–log calibration learned on training specimens.
6. **Grounded report:** defects are measured into a JSON (area, centroid, depth, severity), the text report is generated only from that JSON, and a check rejects any number in the text that was not measured. A vision-language model can phrase the report; the check stays.

> All data is simulated, so every result can be checked against ground truth. Real FLIR sequences would replace `simulate.py`; the rest of the pipeline is unchanged.

![Pipeline on one test specimen](results/pipeline.png)

## Results (`python run_all.py`; 120 training and 40 test specimens, 1–4 delaminations at 0.4–3.2 mm, strong noise and uneven heating)

**Signal quality** (best frame or component, mean SNR over test specimens):

| Raw frames | TSR 1st derivative | TSR 2nd derivative | PCT | Masked autoencoder |
|---|---|---|---|---|
| 13.0 dB | **19.4 dB** | 17.6 dB | 15.6 dB | 16.6 dB |

**Segmentation** (U-Net on each representation):

| Input | IoU | Detected: shallow (<1.2 mm) | mid (1.2–2.2 mm) | deep (>2.2 mm) | False-positive regions |
|---|---|---|---|---|---|
| Raw frames | 0.834 | 1.00 | 0.96 | 0.94 | 1 |
| PCT | 0.841 | 1.00 | 1.00 | 0.94 | 1 |
| TSR | 0.869 | 1.00 | 0.96 | 0.94 | 1 |
| **Masked-autoencoder latents** | **0.880** | 1.00 | 1.00 | **0.97** | **0** |

TSR gives the cleanest single image, but the masked-autoencoder latents give the best segmentation: their few channels summarise the whole curve, which helps most on deep defects whose contrast is weak and late.

**Depth.** The half-rise time of the contrast follows log d = 0.69·log t½ − 0.47 on training data (pure 1-D theory gives a slope of 0.5; lateral diffusion bends it). On the 96 test defects, the mean absolute depth error is **0.13 mm** using the U-Net's own masks (0.15 mm with true masks), over a 0.4–3.2 mm range. Depth is exactly what zero-shot detection from a single pooled image cannot provide, so timing-based estimates are a natural complement.

**Grounded reports.** 40/40 reports pass the number-grounding check, and the tests confirm that a single invented value (for example a wrong depth) is rejected.

```
Specimen S-001: 4 subsurface defect(s) detected.
Defect 3 (major): area 46.8 mm², centred at (20.1, 13.6) mm, at an estimated depth of 1.1 mm.
...
```

## Limitations and next steps

- Simulated data: the physics is simplified (1-D conduction plus blur, ideal adiabatic defects). The first step on real data would be to calibrate on reference specimens with known flat-bottom holes or impact damage.
- Severity thresholds are illustrative, not from a standard.
- Next: zero-shot localisation with a vision-language model on the latent images, then let it write the report under the same grounding check; uncertainty on depth estimates; defect-type classification.

## Run it

```bash
pip install -r requirements.txt
pytest -q            # 6 tests: physics limits, contrast timing, TSR gain, depth calibration, grounding check
python run_all.py    # full study (~7 min on 2 CPU cores); --quick for ~2 min
```

Code: `thermoinspect/simulate.py`, `features.py` (TSR, PCT, SNR), `models.py` (masked autoencoder, U-Net), `depth.py`, `report.py`.

## Author

Imene Guizani · github.com/imene020
