# Temporal smoothing smooth-300ms (300 ms): readout (test, greedy; 713 trials, paired bootstrap, 10000 resamples)

Not decoded yet (left out): C_ssl_l14_b1024_smooth300ms_s42, C_ssl_aero-1-audio-diffusion_smooth300ms_s42.

| run | WER real | null shuffled | prompt only | grounding gap G [95% CI] | derailed |
|---|---|---|---|---|---|
| B_ssl_s42 | 34.2 | 115.6 | 132.9 | 81.3 [77.9, 84.8] | 9.3% |
| B_ssl_smooth300ms_s42 | 76.2 | 101.3 | 132.9 | 25.1 [23.3, 27.0] | 27.9% |
| B_ssl_aero-1-audio-diffusion_s42 | 21.8 | 115.0 | 121.9 | 93.2 [90.6, 95.8] | 2.0% |
| B_ssl_aero-1-audio-diffusion_smooth300ms_s42 | 72.9 | 99.9 | 121.9 | 27.0 [25.3, 28.6] | 20.1% |
| C_ssl_l14_b1024_s42 | 29.2 | 115.0 | 132.9 | 85.8 [82.8, 89.0] | 6.5% |
| C_ssl_aero-1-audio-diffusion_s42 | 22.7 | 114.8 | 99.3 | 92.1 [89.5, 94.7] | 1.5% |

| cell | cost (pp) [95% CI] | G change (pp) [95% CI] | grounding kept [95% CI] |
|---|---|---|---|
| B AR | +41.9 [+39.5, +44.4] | -56.2 [-59.3, -53.1] | 0.31 [0.29, 0.33] |
| B diffusion | +51.1 [+49.4, +52.9] | -66.2 [-68.6, -63.8] | 0.29 [0.27, 0.31] |

Diffusion's gain, WER(AR) - WER(diffusion), pp; change = AR's cost - diffusion's cost (the AR-vs-diffusion difference-in-differences):

| arm | baseline | smoothed | change | grounding kept, diffusion - AR |
|---|---|---|---|---|
| B | +12.5 [+10.5, +14.5] | +3.3 [+1.7, +4.9] | -9.2 [-11.7, -6.7] | -0.02 [-0.04, 0.00] |
| C | +6.5 [+4.8, +8.2] |  |  |  |

Contrastive alignment's gain, WER(B) - WER(C), pp; change = B's cost - C's cost:

| decoder | baseline | smoothed | change |
|---|---|---|---|
| AR | +5.1 [+3.1, +7.1] |  |  |
| diffusion | -0.9 [-2.0, +0.2] |  |  |

Window-level phoneme probe (test; context ±2 windows; seed 42). Dominant class: chance 2.5%, majority class 41.6%. Bag: chance AUC 0.5, 0 bits.

| features | dominant, linear | dominant, MLP | bag AUC, linear | bag AUC, MLP | bag bits, MLP |
|---|---|---|---|---|---|
| unsmoothed | 60.8% (1.79 bits) | 62.9% (1.96 bits) | 0.923 | 0.935 | 2.85 |
| smoothed | 60.3% (1.76 bits) | 63.7% (2.00 bits) | 0.923 | 0.937 | 2.91 |

Probe windows = the runs' windows (phase and length digests): B_ssl_smooth300ms_s42 yes, B_ssl_aero-1-audio-diffusion_smooth300ms_s42 yes
