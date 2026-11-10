# Temporal smoothing smooth-2s (2000 ms): readout (test, greedy; 713 trials, paired bootstrap, 10000 resamples)

Not decoded yet (left out): C_ssl_l14_b1024_smooth2s_s42, C_ssl_aero-1-audio-diffusion_smooth2s_s42.

| run | WER real | null shuffled | prompt only | grounding gap G [95% CI] | derailed |
|---|---|---|---|---|---|
| B_ssl_s42 | 34.2 | 115.6 | 132.9 | 81.3 [77.9, 84.8] | 9.3% |
| B_ssl_smooth2s_s42 | 102.2 | 103.9 | 132.9 | 1.7 [0.1, 3.4] | 85.0% |
| B_ssl_aero-1-audio-diffusion_s42 | 21.8 | 115.0 | 121.9 | 93.2 [90.6, 95.8] | 2.0% |
| B_ssl_aero-1-audio-diffusion_smooth2s_s42 | 104.7 | 102.1 | 121.9 | -2.6 [-4.2, -1.1] | 88.5% |
| C_ssl_l14_b1024_s42 | 29.2 | 115.0 | 132.9 | 85.8 [82.8, 89.0] | 6.5% |
| C_ssl_aero-1-audio-diffusion_s42 | 22.7 | 114.8 | 99.3 | 92.1 [89.5, 94.7] | 1.5% |

| cell | cost (pp) [95% CI] | G change (pp) [95% CI] | grounding kept [95% CI] |
|---|---|---|---|
| B AR | +68.0 [+65.1, +70.8] | -79.6 [-83.6, -75.7] | 0.02 [0.00, 0.04] |
| B diffusion | +83.0 [+80.8, +85.1] | -95.8 [-99.2, -92.6] | -0.03 [-0.04, -0.01] |

Diffusion's gain, WER(AR) - WER(diffusion), pp; change = AR's cost - diffusion's cost (the AR-vs-diffusion difference-in-differences):

| arm | baseline | smoothed | change | grounding kept, diffusion - AR |
|---|---|---|---|---|
| B | +12.5 [+10.5, +14.5] | -2.5 [-4.3, -0.8] | -15.0 [-17.7, -12.4] | -0.05 [-0.08, -0.02] |
| C | +6.5 [+4.8, +8.2] |  |  |  |

Contrastive alignment's gain, WER(B) - WER(C), pp; change = B's cost - C's cost:

| decoder | baseline | smoothed | change |
|---|---|---|---|
| AR | +5.1 [+3.1, +7.1] |  |  |
| diffusion | -0.9 [-2.0, +0.2] |  |  |

Window-level phoneme probe (test; context ±2 windows; seed 42). Dominant class: chance 2.5%, majority class 67.2%. Bag: chance AUC 0.5, 0 bits.

| features | dominant, linear | dominant, MLP | bag AUC, linear | bag AUC, MLP | bag bits, MLP |
|---|---|---|---|---|---|
| unsmoothed | 69.8% (0.84 bits) | 71.2% (0.90 bits) | 0.859 | 0.868 | 4.07 |
| smoothed | 68.7% (0.77 bits) | 69.2% (0.78 bits) | 0.870 | 0.865 | 4.09 |

Probe windows = the runs' windows (phase and length digests): B_ssl_smooth2s_s42 yes, B_ssl_aero-1-audio-diffusion_smooth2s_s42 yes
