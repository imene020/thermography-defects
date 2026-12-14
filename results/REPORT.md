# Results

120 training and 40 test specimens (64×64 px, 100 frames, 0.05–20 s), 1–4 delaminations at 0.4–3.2 mm, heavy noise and uneven heating.

## Signal quality (best frame or component, mean SNR in dB over test specimens)

| Raw | TSR 1st deriv. | TSR 2nd deriv. | PCT | Masked AE |
|---|---|---|---|---|
| 13.0 | 19.4 | 17.6 | 15.6 | 16.6 |

## Segmentation (U-Net per input representation)

| Input | IoU | Detected: shallow | mid | deep | False-positive regions |
|---|---|---|---|---|---|
| raw frames | 0.834 | 1.00 | 0.96 | 0.94 | 1 |
| PCT | 0.841 | 1.00 | 1.00 | 0.94 | 1 |
| TSR | 0.869 | 1.00 | 0.96 | 0.94 | 1 |
| masked AE latents | 0.880 | 1.00 | 1.00 | 0.97 | 0 |

## Depth estimation (half-rise time, calibrated log d = 0.69·log t½ -0.47)

Mean absolute error: **0.145 mm** with true masks, **0.134 mm** with the U-Net's masks (96 defects).

## Grounded reports

40/40 reports passed the number-grounding check.

Example:

```
Specimen S-001: 4 subsurface defect(s) detected.
Defect 1 (minor): area 10.2 mm², centred at (4.3, 10.0) mm, at an estimated depth of 2.24 mm.
Defect 2 (minor): area 9.0 mm², centred at (14.3, 20.6) mm, at an estimated depth of 1.6 mm.
Defect 3 (major): area 46.8 mm², centred at (20.1, 13.6) mm, at an estimated depth of 1.1 mm.
Defect 4 (minor): area 14.2 mm², centred at (24.3, 5.3) mm, at an estimated depth of 1.97 mm.
```
