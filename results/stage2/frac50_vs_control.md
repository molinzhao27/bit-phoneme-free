# Ablation pairs (test, 713 trials, greedy; paired trial bootstrap, 2000 resamples)

| run | WER real | null shuffled | prompt only | grounding gap [95% CI] | derailed |
|---|---|---|---|---|---|
| B_ssl_qwen25-1.5b-instruct-diffusion_frac50_s42 | 69.3 | 112.5 | 99.9 | 43.3 [40.5, 45.8] | 20.3% |
| B_ssl_qwen25-1.5b-instruct-diffusion_s42 | 23.6 | 115.0 | 99.3 | 91.4 [88.7, 93.9] | 1.7% |

| pair | control | ablated | cost (pp) [95% CI] | WER ratio [95% CI] | grounding kept [95% CI] |
|---|---|---|---|---|---|
| frac50 | B_ssl_qwen25-1.5b-instruct-diffusion_s42 | B_ssl_qwen25-1.5b-instruct-diffusion_frac50_s42 | 45.6 [43.8, 47.5] | 2.93 [2.75, 3.11] | 0.47 [0.45, 0.49] |
