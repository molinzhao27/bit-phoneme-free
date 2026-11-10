# Sentence retrieval from frozen encoders

Test, 713 trials, 704 candidate sentences (chance top-1 0.14%). Fixed = Stage 1's own head; refit = a fresh head of the same form fit on train, stopped on val. Top-1 with a trial-bootstrap 95% CI.

| source | representation | head | top-1 | top-5 | unseen top-1 | median rank | val top-1 |
|---|---|---|---|---|---|---|---|
| ssl | encoder | refit | 19.4 [16.4, 22.3] | 42.2 | 20.3 | 9 | 23.3 |
| A_ssl_s42 | encoder | refit | 92.0 [89.9, 94.0] | 98.3 | 92.4 | 1 | 94.2 |
| A_ssl_s42 | projector | fixed | 0.3 [0.0, 0.7] | 1.3 | 0.3 | 373 | 0.1 |
| A_ssl_s42 | projector | refit | 94.2 [92.4, 95.9] | 99.0 | 93.8 | 1 | 94.7 |
| B_ssl_s42 | encoder | refit | 70.5 [67.2, 74.1] | 90.7 | 71.0 | 1 | 74.9 |
| B_ssl_s42 | projector | fixed | 0.1 [0.0, 0.4] | 0.7 | 0.2 | 361 | 0.0 |
| B_ssl_s42 | projector | refit | 79.8 [76.9, 82.7] | 92.6 | 79.7 | 1 | 82.9 |
| B_ssl_aero-1-audio-diffusion_s42 | encoder | refit | 64.8 [61.0, 68.2] | 86.5 | 64.9 | 1 | 70.7 |
| B_ssl_aero-1-audio-diffusion_s42 | projector | fixed | 0.4 [0.0, 1.0] | 0.8 | 0.3 | 356 | 0.4 |
| B_ssl_aero-1-audio-diffusion_s42 | projector | refit | 78.4 [75.2, 81.3] | 93.3 | 78.0 | 1 | 81.8 |
| C_stage1 | encoder | refit | 44.5 [40.8, 47.8] | 69.4 | 45.6 | 2 | 44.9 |
| C_stage1 | projector | fixed | 32.3 [28.8, 35.6] | 61.2 | 32.3 | 3 | 32.3 |
| C_stage1 | projector | refit | 36.0 [32.4, 39.6] | 61.0 | 37.5 | 3 | 36.0 |
| C_ssl_l14_b1024_s42 | encoder | refit | 73.1 [69.7, 76.2] | 91.0 | 74.4 | 1 | 75.6 |
| C_ssl_l14_b1024_s42 | projector | fixed | 17.3 [14.3, 19.9] | 40.8 | 17.1 | 9 | 18.7 |
| C_ssl_l14_b1024_s42 | projector | refit | 77.8 [74.9, 80.8] | 92.8 | 77.1 | 1 | 83.5 |
| C_ssl_l14_b1024_s42 | s1proj | fixed | 11.1 [8.7, 13.5] | 28.9 | 10.9 | 21 | 9.7 |
| C_ssl_aero-1-audio-diffusion_s42 | encoder | refit | 64.8 [61.2, 68.2] | 86.5 | 64.9 | 1 | 68.6 |
| C_ssl_aero-1-audio-diffusion_s42 | projector | fixed | 13.5 [11.1, 16.0] | 32.8 | 13.1 | 14 | 12.8 |
| C_ssl_aero-1-audio-diffusion_s42 | projector | refit | 69.6 [66.2, 72.8] | 88.9 | 68.8 | 1 | 76.7 |
| C_ssl_aero-1-audio-diffusion_s42 | s1proj | fixed | 10.2 [8.1, 12.6] | 24.3 | 10.0 | 29 | 11.4 |
