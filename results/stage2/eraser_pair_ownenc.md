# Ablation pairs (test, 713 trials, greedy; paired trial bootstrap, 2000 resamples)

| run | WER real | null shuffled | prompt only | grounding gap [95% CI] | derailed |
|---|---|---|---|---|---|
| B_ssl_aero-1-audio-diffusion_ownenc-frozen_s42 | 24.3 | 115.4 | 147.9 | 91.1 [88.5, 93.6] | 2.2% |
| B_ssl_aero-1-audio-diffusion_ownenc-phonerased_s42 | 35.7 | 114.3 | 100.0 | 78.6 [75.8, 81.4] | 4.5% |
| B_ssl_frozen_s42 | 27.9 | 115.5 | 100.1 | 87.5 [84.5, 90.4] | 5.3% |
| B_ssl_phonerased_s42 | 44.3 | 114.9 | 100.0 | 70.6 [67.2, 73.8] | 11.2% |

| pair | control | ablated | cost (pp) [95% CI] | WER ratio [95% CI] | grounding kept [95% CI] |
|---|---|---|---|---|---|
| AR | B_ssl_frozen_s42 | B_ssl_phonerased_s42 | 16.4 [14.2, 18.6] | 1.59 [1.49, 1.70] | 0.81 [0.78, 0.83] |
| diffusion | B_ssl_aero-1-audio-diffusion_ownenc-frozen_s42 | B_ssl_aero-1-audio-diffusion_ownenc-phonerased_s42 | 11.4 [10.1, 12.8] | 1.47 [1.40, 1.54] | 0.86 [0.85, 0.88] |

| comparison | cost difference (pp) [95% CI] | grounding kept difference [95% CI] |
|---|---|---|
| diffusion - AR | -5.0 [-7.3, -2.6] | +0.06 [+0.03, +0.08] |

Relative scale (secondary): ratio of the pairs' WER ratios (1 = the second pair's WER grew by the same factor as the first's) and the second pair's relative lead over the first, 1 - WER / WER.

| comparison | ratio of WER ratios [95% CI] | relative lead, controls [95% CI] | relative lead, ablated [95% CI] |
|---|---|---|---|
| diffusion - AR | 0.92 [0.86, 0.99] | 12.8% [6.8, 18.3] | 19.4% [15.3, 23.1] |
