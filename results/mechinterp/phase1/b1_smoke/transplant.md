# B1b: per-array word transplant at the raw input

Rules: docs/MECH_INTERP.md §6f.

Transfer (LO_d − LO_w, nats; trial-cluster CI), switch rate, share of the all-arrays transfer.

| Run | Pairs | v6v | a4 | 55b | d6v | all |
|---|---|---|---|---|---|---|
| B_ssl_aero-1-audio-diffusion_s42 | 8 | 1.22 [-3.19, 1.85]; sw 1.00; 0.13 | 0.29 [-1.25, 0.51]; sw 0.75; 0.03 | 3.04 [-10.94, 5.04]; sw 0.75; 0.33 | 0.06 [0.04, 0.19]; sw 0.50; 0.01 | 9.08 [8.89, 10.47]; sw 1.00; 1.00 |
| B_ssl_s42 | 10 | 2.45 [-0.90, 3.29]; sw 0.90; 0.23 | 1.07 [0.87, 1.87]; sw 0.70; 0.10 | 2.38 [1.77, 4.82]; sw 1.00; 0.22 | 0.94 [0.84, 0.97]; sw 0.90; 0.09 | 10.70 [8.62, 11.22]; sw 1.00; 1.00 |

## Verdicts


## Array differences (nats)

- B_ssl_aero-1-audio-diffusion_s42: v6v - a4 0.93 [-1.94, 1.34]; v6v - 55b -1.82 [-3.19, 7.75]; v6v - d6v 1.16 [-3.37, 1.81]; a4 - 55b -2.75 [-4.53, 9.69]; a4 - d6v 0.23 [-1.44, 0.47]; 55b - d6v 2.98 [-11.12, 5.00]
- B_ssl_s42: v6v - a4 1.38 [-2.77, 2.42]; v6v - 55b 0.07 [-5.72, 1.52]; v6v - d6v 1.51 [-1.74, 2.32]; a4 - 55b -1.31 [-2.95, -0.91]; a4 - d6v 0.13 [-0.10, 1.03]; 55b - d6v 1.44 [0.81, 3.98]
