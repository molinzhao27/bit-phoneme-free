# Phase 0 LLM pilot

Verdict: Part II as time-aligned reading **GO**; logit lens (L1) **GO** (rules: docs/MECH_INTERP.md §6a).

| Run | Trials (with affected) | Affected words | Occl. specificity excess (nats) | Peak hit vs null | Lag (ms, median) | Noise p99 (nats) | Occl. pass | Lens longest run | Lens pass |
|---|---|---|---|---|---|---|---|---|---|
| B_ssl_aero-1-audio-diffusion_s42 | 64 (56) | 178 / 432 (>= 0.10) | 0.077 [-0.073, 0.237] | 0.50 vs 0.15 | -1552 | 0.000 | False | 4 | True |
| B_ssl_s42 | 64 (48) | 114 / 432 (>= 0.10) | 0.261 [0.115, 0.453] | 0.83 vs 0.15 | -566 | 0.000 | True | 3 | True |

Occlusion evidence by word offset (affected words; + = the next word's frames), excess over null:

- B_ssl_aero-1-audio-diffusion_s42: -2: 0.166 [0.040, 0.296], -1: 0.042 [-0.113, 0.203], 0: 0.073 [-0.069, 0.234], 1: -0.172 [-0.270, -0.077], 2: -0.085 [-0.188, 0.015]
- B_ssl_s42: -2: -0.079 [-0.136, -0.034], -1: -0.000 [-0.070, 0.061], 0: 0.260 [0.113, 0.448], 1: -0.066 [-0.128, -0.011], 2: -0.030 [-0.076, 0.017]

Logit-lens specificity excess (z units) by layer, Bonferroni CI:

- B_ssl_aero-1-audio-diffusion_s42: L0 1.34*, L1 0.24*, L2 0.08, L3 -0.03, L4 -0.16, L5 -0.11, L6 -0.22, L7 -0.30, L8 -0.40, L9 -0.40, L10 -0.43, L11 -0.49, L12 -0.52, L13 -0.50, L14 -0.48, L15 -0.38, L16 -0.38, L17 -0.43, L18 -0.47, L19 -0.55, L20 -0.36, L21 -0.39, L22 -0.49, L23 -0.55, L24 0.12, L25 0.23*, L26 0.29*, L27 0.40*, L28 0.48*
- B_ssl_s42: L0 1.41*, L1 0.43*, L2 0.21*, L3 0.04, L4 -0.12, L5 -0.22, L6 -0.37, L7 -0.43, L8 -0.45, L9 -0.47, L10 -0.47, L11 -0.48, L12 -0.50, L13 -0.51, L14 -0.50, L15 -0.47, L16 -0.49, L17 -0.51, L18 -0.51, L19 -0.56, L20 -0.45, L21 -0.41, L22 -0.43, L23 -0.42, L24 -0.02, L25 -0.23, L26 -0.28, L27 -0.33, L28 0.06

Logit-lens excess by word offset (z units, means; descriptive), selected layers:

- B_ssl_aero-1-audio-diffusion_s42 L0: -2: -0.29, -1: -0.19, 0: 1.34, 1: -0.19, 2: -0.33
- B_ssl_aero-1-audio-diffusion_s42 L1: -2: 0.14, -1: 0.26, 0: 0.24, 1: -0.15, 2: -0.21
- B_ssl_aero-1-audio-diffusion_s42 L2: -2: 0.12, -1: 0.26, 0: 0.08, 1: -0.13, 2: -0.15
- B_ssl_aero-1-audio-diffusion_s42 L4: -2: 0.12, -1: 0.42, 0: -0.16, 1: -0.12, 2: -0.14
- B_ssl_aero-1-audio-diffusion_s42 L8: -2: 0.19, -1: 0.51, 0: -0.40, 1: -0.12, 2: -0.06
- B_ssl_aero-1-audio-diffusion_s42 L12: -2: 0.29, -1: 0.59, 0: -0.52, 1: -0.17, 2: -0.08
- B_ssl_aero-1-audio-diffusion_s42 L16: -2: 0.45, -1: 0.70, 0: -0.38, 1: -0.29, 2: -0.32
- B_ssl_aero-1-audio-diffusion_s42 L20: -2: 0.31, -1: 0.83, 0: -0.36, 1: 0.10, 2: -0.34
- B_ssl_aero-1-audio-diffusion_s42 L24: -2: -0.12, -1: 0.55, 0: 0.12, 1: 0.74, 2: -0.18
- B_ssl_aero-1-audio-diffusion_s42 L26: -2: -0.21, -1: 0.42, 0: 0.29, 1: 1.00, 2: -0.15
- B_ssl_aero-1-audio-diffusion_s42 L28: -2: -0.41, -1: 0.20, 0: 0.48, 1: 1.38, 2: -0.23
- B_ssl_s42 L0: -2: -0.37, -1: -0.25, 0: 1.41, 1: -0.24, 2: -0.28
- B_ssl_s42 L1: -2: 0.06, -1: 0.11, 0: 0.43, 1: -0.26, 2: -0.16
- B_ssl_s42 L2: -2: 0.09, -1: 0.17, 0: 0.21, 1: -0.16, 2: -0.14
- B_ssl_s42 L4: -2: 0.13, -1: 0.27, 0: -0.12, 1: -0.10, 2: -0.03
- B_ssl_s42 L8: -2: 0.08, -1: 0.39, 0: -0.45, 1: -0.05, 2: -0.01
- B_ssl_s42 L12: -2: 0.15, -1: 0.41, 0: -0.50, 1: -0.10, 2: -0.06
- B_ssl_s42 L16: -2: 0.21, -1: 0.45, 0: -0.49, 1: -0.21, 2: -0.11
- B_ssl_s42 L20: -2: 0.17, -1: 0.55, 0: -0.45, 1: -0.09, 2: -0.12
- B_ssl_s42 L24: -2: 0.05, -1: 0.62, 0: -0.02, 1: 0.11, 2: -0.17
- B_ssl_s42 L26: -2: 0.13, -1: 0.72, 0: -0.28, 1: 0.12, 2: -0.11
- B_ssl_s42 L28: -2: 0.09, -1: 0.55, 0: 0.06, 1: 0.32, 2: -0.39
