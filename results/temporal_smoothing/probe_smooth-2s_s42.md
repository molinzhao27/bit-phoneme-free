# Window-level phoneme probe: smooth-2s (2000 ms, boxcar, seed 42, context ±2 windows)

Test windows: 5790. Dominant class: chance 2.5%, majority class 67.2%. Bag: chance AUC 0.5, 0 bits; 3.94 classes per window.

| target | features | probe | accuracy % [95% CI] | balanced % | bits/window [95% CI] |
|---|---|---|---|---|---|
| dominant | unsmoothed | linear | 69.8 [68.8, 70.8] | 17.9 | 0.84 [0.79, 0.89] |
| dominant | unsmoothed | mlp | 71.2 [70.2, 72.2] | 21.5 | 0.90 [0.85, 0.95] |
| dominant | smoothed | linear | 68.7 [67.6, 69.8] | 9.6 | 0.77 [0.73, 0.81] |
| dominant | smoothed | mlp | 69.2 [68.1, 70.2] | 13.4 | 0.78 [0.73, 0.82] |

| target | features | probe | macro AUC | bits/window [95% CI] |
|---|---|---|---|---|
| bag | unsmoothed | linear | 0.859 | 3.27 [3.13, 3.42] |
| bag | unsmoothed | mlp | 0.868 | 4.07 [3.95, 4.19] |
| bag | smoothed | linear | 0.870 | 4.10 [4.01, 4.19] |
| bag | smoothed | mlp | 0.865 | 4.09 [3.97, 4.21] |

`unsmoothed` = the same windows with the centre window at 100 ms resolution (it contains `smoothed`).
