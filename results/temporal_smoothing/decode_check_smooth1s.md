# Temporal smoothing smooth-1s (1000 ms): readout (test, greedy; 713 trials, paired bootstrap, 10000 resamples)

Not decoded yet (left out): C_ssl_l14_b1024_smooth1s_s42, C_ssl_aero-1-audio-diffusion_smooth1s_s42.

| run | WER real | null shuffled | prompt only | grounding gap G [95% CI] | derailed |
|---|---|---|---|---|---|
| B_ssl_s42 | 34.2 | 115.6 | 132.9 | 81.3 [77.9, 84.8] | 9.3% |
| B_ssl_smooth1s_s42 | 98.6 | 101.9 | 132.9 | 3.3 [1.8, 4.7] | 77.1% |
| B_ssl_aero-1-audio-diffusion_s42 | 21.8 | 115.0 | 121.9 | 93.2 [90.6, 95.8] | 2.0% |
| B_ssl_aero-1-audio-diffusion_smooth1s_s42 | 98.3 | 99.3 | 121.9 | 1.0 [-0.0, 1.9] | 82.3% |
| C_ssl_l14_b1024_s42 | 29.2 | 115.0 | 132.9 | 85.8 [82.8, 89.0] | 6.5% |
| C_ssl_aero-1-audio-diffusion_s42 | 22.7 | 114.8 | 99.3 | 92.1 [89.5, 94.7] | 1.5% |

| cell | cost (pp) [95% CI] | G change (pp) [95% CI] | grounding kept [95% CI] |
|---|---|---|---|
| B AR | +64.4 [+61.6, +67.2] | -78.1 [-81.8, -74.4] | 0.04 [0.02, 0.06] |
| B diffusion | +76.5 [+74.7, +78.3] | -92.2 [-95.1, -89.4] | 0.01 [-0.00, 0.02] |

Diffusion's gain, WER(AR) - WER(diffusion), pp; change = AR's cost - diffusion's cost (the AR-vs-diffusion difference-in-differences):

| arm | baseline | smoothed | change | grounding kept, diffusion - AR |
|---|---|---|---|---|
| B | +12.5 [+10.5, +14.5] | +0.3 [-1.0, +1.7] | -12.2 [-14.6, -9.8] | -0.03 [-0.05, -0.01] |
| C | +6.5 [+4.8, +8.2] |  |  |  |

Contrastive alignment's gain, WER(B) - WER(C), pp; change = B's cost - C's cost:

| decoder | baseline | smoothed | change |
|---|---|---|---|
| AR | +5.1 [+3.1, +7.1] |  |  |
| diffusion | -0.9 [-2.0, +0.2] |  |  |

Window-level phoneme probe (test; context ±2 windows; seed 42). Dominant class: chance 2.5%, majority class 49.3%. Bag: chance AUC 0.5, 0 bits.

| features | dominant, linear | dominant, MLP | bag AUC, linear | bag AUC, MLP | bag bits, MLP |
|---|---|---|---|---|---|
| unsmoothed | 67.2% (1.72 bits) | 68.4% (1.83 bits) | 0.906 | 0.914 | 4.10 |
| smoothed | 65.0% (1.61 bits) | 66.8% (1.76 bits) | 0.907 | 0.919 | 4.19 |

Probe windows = the runs' windows (phase and length digests): B_ssl_smooth1s_s42 yes, B_ssl_aero-1-audio-diffusion_smooth1s_s42 yes
