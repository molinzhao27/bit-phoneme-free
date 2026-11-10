# Window-level phoneme probe: smooth-1s (1000 ms, boxcar, seed 42, context ±2 windows)

Test windows: 11270. Dominant class: chance 2.5%, majority class 49.3%. Bag: chance AUC 0.5, 0 bits; 2.57 classes per window.

| target | features | probe | accuracy % [95% CI] | balanced % | bits/window [95% CI] |
|---|---|---|---|---|---|
| dominant | unsmoothed | linear | 67.2 [66.3, 68.0] | 34.4 | 1.72 [1.67, 1.77] |
| dominant | unsmoothed | mlp | 68.4 [67.5, 69.4] | 38.3 | 1.83 [1.77, 1.88] |
| dominant | smoothed | linear | 65.0 [64.1, 65.9] | 33.5 | 1.61 [1.56, 1.66] |
| dominant | smoothed | mlp | 66.8 [65.9, 67.8] | 35.0 | 1.76 [1.71, 1.81] |

| target | features | probe | macro AUC | bits/window [95% CI] |
|---|---|---|---|---|
| bag | unsmoothed | linear | 0.906 | 3.75 [3.65, 3.84] |
| bag | unsmoothed | mlp | 0.914 | 4.10 [3.99, 4.19] |
| bag | smoothed | linear | 0.907 | 3.74 [3.63, 3.83] |
| bag | smoothed | mlp | 0.919 | 4.19 [4.09, 4.29] |

`unsmoothed` = the same windows with the centre window at 100 ms resolution (it contains `smoothed`).
