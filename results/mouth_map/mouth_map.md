# Mouth map (rules: docs/MOUTH_MAP.md)

Leave-one-phoneme-out r between predicted and true articulatory coordinate; val, 713 trials. p = permutation (2,000); Holm over the 9 primary tests. **Emerges without phoneme labels: True.**

| Representation | Height r (p) | Backness r (p) | Place r (p) |
|---|---|---|---|
| input | +0.77 (0.0005, Holm 0.0045 ✓) | +0.53 (0.0235, Holm 0.0440 ✓) | +0.55 (0.0030, Holm 0.0100 ✓) |
| input:v6v | +0.82 (0.0005) | +0.80 (0.0015) | +0.30 (0.0655) |
| input:a4 | +0.57 (0.0080) | +0.63 (0.0060) | +0.48 (0.0100) |
| input:55b | -0.14 (0.5052) | -0.01 (0.3628) | +0.13 (0.1734) |
| input:d6v | +0.52 (0.0090) | +0.58 (0.0095) | +0.59 (0.0010) |
| B_ssl_s42 | +0.84 (0.0010, Holm 0.0070 ✓) | +0.77 (0.0010, Holm 0.0070 ✓) | +0.61 (0.0020, Holm 0.0100 ✓) |
| B_ssl_aero-1-audio-diffusion_s42 | +0.87 (0.0005, Holm 0.0045 ✓) | +0.53 (0.0220, Holm 0.0440 ✓) | +0.64 (0.0020, Holm 0.0100 ✓) |
| A_ssl_s42 | +0.61 (0.0025) | +0.07 (0.3438) | -0.41 (0.8691) |
| ssl | +0.87 (0.0005) | +0.66 (0.0065) | +0.40 (0.0240) |
| random | +0.70 (0.0020) | +0.38 (0.0620) | +0.20 (0.1284) |

Log-frequency-only baseline r: height -0.49, backness +0.21, place -0.10

Lag sweep, `input` (labels shifted; r): 

| Lag (ms) | Height | Backness | Place |
|---|---|---|---|
| -300 | +0.65 | +0.23 | +0.59 |
| -200 | +0.74 | +0.31 | +0.62 |
| -100 | +0.74 | +0.48 | +0.62 |
| 0 | +0.77 | +0.53 | +0.55 |
| 100 | +0.83 | +0.56 | +0.24 |
| 200 | +0.64 | +0.39 | +0.07 |
| 300 | +0.59 | +0.24 | -0.10 |
