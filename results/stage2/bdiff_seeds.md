# B diffusion seeds vs B AR seeds (BIT-test, greedy)

Seeds 43 and 44 of B diffusion are `--eval-only` re-decodes of their BEST checkpoints on the second GPU host (`ops/b-diffusion-seeds/recover_eval.sh`); seed 42 and all AR seeds were decoded on the first host. CIs: paired bootstrap over the 713 test trials (10,000 resamples), with seeds averaged inside each resample.

| run | seed | WER % | exact % | derailed % | BERT F1 |
|---|---|---|---|---|---|
| B AR | 42 | 34.23 | 32.54 | 9.26 | 0.633 |
| B AR | 43 | 28.30 | 28.47 | 2.95 | 0.609 |
| B AR | 44 | 32.49 | 35.62 | 7.29 | 0.643 |
| **B AR** | mean ± SD | 31.68 ± 3.05 | 32.21 ± 3.59 | 6.50 ± 3.23 | 0.628 ± 0.017 |
| B diffusion | 42 | 21.76 | 35.06 | 1.96 | 0.682 |
| B diffusion | 43 | 21.36 | 36.89 | 1.82 | 0.678 |
| B diffusion | 44 | 20.96 | 36.47 | 1.54 | 0.691 |
| **B diffusion** | mean ± SD | 21.36 ± 0.40 | 36.14 ± 0.95 | 1.78 ± 0.21 | 0.683 ± 0.007 |

| contrast | value [95% CI] |
|---|---|
| diffusion mean − AR mean, WER pp | -10.31 [-11.59, -9.10] |
| diffusion mean − AR mean, BERT F1 | +0.055 [+0.043, +0.067] |
| largest diffusion seed gap (s42 − s44), WER pp | +0.80 [-0.25, +1.84] |
| interaction with arm A (gain in B − gain in A), pp | +10.36 [+8.83, +11.89] |
| phoneme stage under AR (B mean − A), pp | +16.14 [+14.50, +17.84] |
| phoneme stage under diffusion (B mean − A), pp | +5.79 [+4.73, +6.85] |
| C AR − B AR mean, pp | -2.52 [-3.97, -1.03] |
| C diffusion − B diffusion mean, pp | +1.30 [+0.35, +2.25] |

Welch t-test over seeds (3 vs 3), WER: t = -5.81, df = 2.1, p = 0.026.

Every diffusion seed against every AR seed, WER pp:

- diff s42 - AR s42: -12.47 [-14.52, -10.54]
- diff s42 - AR s43: -6.54 [-7.87, -5.25]
- diff s42 - AR s44: -10.73 [-12.69, -8.85]
- diff s43 - AR s42: -12.87 [-14.93, -10.87]
- diff s43 - AR s43: -6.94 [-8.26, -5.62]
- diff s43 - AR s44: -11.13 [-13.07, -9.19]
- diff s44 - AR s42: -13.27 [-15.36, -11.27]
- diff s44 - AR s43: -7.34 [-8.74, -5.93]
- diff s44 - AR s44: -11.53 [-13.49, -9.61]

Host parity, seed 42: WER 21.76% on the first host, 21.70% on the second; 97.6% of test decodes identical; BERT F1 0.682 vs 0.683.
