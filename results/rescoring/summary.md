# N-best rescoring side test: all runs

**Side test, never a headline number** (docs/RESCORING.md). BIT-test corpus WER %, weights tuned on BIT-val only; Δ vs greedy in pp with a paired 95% bootstrap CI.

| run | decoder | greedy | OPT only (Δ) | decoder + α·OPT + β·words (Δ) | oracle |
|---|---|---|---|---|---|
| A_ssl_aero-1-audio-diffusion_s42 | aero-1-audio-diffusion | 15.68 | 15.03 (-0.65 [-0.94, -0.38]) | 15.01 (-0.67 [-0.95, -0.41]) | 14.34 |
| A_ssl_s42 | aero-1-audio | 15.64 | 14.84 (-0.80 [-1.56, -0.04]) | 14.51 (-1.13 [-1.71, -0.55]) | 12.24 |
| B_ssl_aero-1-audio-diffusion_s42 | aero-1-audio-diffusion | 21.74 | 21.15 (-0.59 [-0.97, -0.21]) | 21.07 (-0.67 [-1.03, -0.32]) | 19.81 |
| B_ssl_s42 | aero-1-audio | 34.34 | 34.30 (-0.04 [-1.18, +1.09]) | 32.81 (-1.53 [-2.49, -0.62]) | 26.29 |
