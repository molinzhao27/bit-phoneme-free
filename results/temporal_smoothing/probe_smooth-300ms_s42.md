# Window-level phoneme probe: smooth-300ms (300 ms, boxcar, seed 42, context ±2 windows)

Test windows: 36902. Dominant class: chance 2.5%, majority class 41.6%. Bag: chance AUC 0.5, 0 bits; 1.36 classes per window.

| target | features | probe | accuracy % [95% CI] | balanced % | bits/window [95% CI] |
|---|---|---|---|---|---|
| dominant | unsmoothed | linear | 60.8 [60.0, 61.5] | 32.2 | 1.79 [1.74, 1.83] |
| dominant | unsmoothed | mlp | 62.9 [62.1, 63.7] | 37.4 | 1.96 [1.91, 2.00] |
| dominant | smoothed | linear | 60.3 [59.6, 61.0] | 30.2 | 1.76 [1.72, 1.80] |
| dominant | smoothed | mlp | 63.7 [62.9, 64.4] | 38.4 | 2.00 [1.95, 2.04] |

| target | features | probe | macro AUC | bits/window [95% CI] |
|---|---|---|---|---|
| bag | unsmoothed | linear | 0.923 | 2.56 [2.50, 2.62] |
| bag | unsmoothed | mlp | 0.935 | 2.85 [2.77, 2.92] |
| bag | smoothed | linear | 0.923 | 2.54 [2.48, 2.60] |
| bag | smoothed | mlp | 0.937 | 2.91 [2.84, 2.98] |

`unsmoothed` = the same windows with the centre window at 100 ms resolution (it contains `smoothed`).
