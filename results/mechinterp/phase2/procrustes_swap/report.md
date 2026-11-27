# Plato's Key (Procrustes) Cross-Seed Swap Test

Disjoint BIT-val split: 613 fit trials, 100 eval trials. Greedy decoding, `fp32` on `mps`.

## Own baselines (eval slice)

| run | WER | cWER | exact | derailed | shuffled cWER | exact vs T1 |
|---|---:|---:|---:|---:|---:|---:|
| B_ssl_s42 | 0.287 | 0.285 | 0.330 | 0.070 | 0.992 | 0.960 |
| B_ssl_s43 | 0.232 | 0.230 | 0.290 | 0.020 | 0.989 | 0.880 |
| B_ssl_s44 | 0.287 | 0.282 | 0.380 | 0.090 | 0.989 | 0.960 |

## Frame-level alignment across layers (held-out eval frames)

| pair | layer | method | frame R² | cos_c | norm_ratio |
|---|---:|---|---:|---:|---:|
| B_ssl_s43 → B_ssl_s42 | L0 | raw | -1.188 | 0.187 | 1.068 |
| B_ssl_s43 → B_ssl_s42 | L0 | mean_scale | -0.560 | 0.187 | 1.004 |
| B_ssl_s43 → B_ssl_s42 | L0 | procrustes | 0.685 | 0.802 | 0.841 |
| B_ssl_s43 → B_ssl_s42 | L0 | ridge | 0.811 | 0.875 | 0.913 |
| B_ssl_s43 → B_ssl_s42 | L4 | raw | -1.351 | 0.267 | 1.245 |
| B_ssl_s43 → B_ssl_s42 | L4 | mean_scale | -0.424 | 0.267 | 0.979 |
| B_ssl_s43 → B_ssl_s42 | L4 | procrustes | 0.486 | 0.691 | 0.709 |
| B_ssl_s43 → B_ssl_s42 | L4 | ridge | 0.718 | 0.835 | 0.838 |
| B_ssl_s43 → B_ssl_s42 | L9 | raw | -0.658 | 0.371 | 1.124 |
| B_ssl_s43 → B_ssl_s42 | L9 | mean_scale | -0.222 | 0.371 | 0.993 |
| B_ssl_s43 → B_ssl_s42 | L9 | procrustes | 0.530 | 0.720 | 0.744 |
| B_ssl_s43 → B_ssl_s42 | L9 | ridge | 0.737 | 0.848 | 0.851 |
| B_ssl_s43 → B_ssl_s42 | L14 | raw | -0.422 | 0.408 | 1.019 |
| B_ssl_s43 → B_ssl_s42 | L14 | mean_scale | -0.154 | 0.408 | 0.996 |
| B_ssl_s43 → B_ssl_s42 | L14 | procrustes | 0.589 | 0.762 | 0.781 |
| B_ssl_s43 → B_ssl_s42 | L14 | ridge | 0.756 | 0.863 | 0.878 |
| B_ssl_s43 → B_ssl_s42 | L20 | raw | -0.741 | 0.356 | 1.129 |
| B_ssl_s43 → B_ssl_s42 | L20 | mean_scale | -0.261 | 0.356 | 0.999 |
| B_ssl_s43 → B_ssl_s42 | L20 | procrustes | 0.598 | 0.768 | 0.788 |
| B_ssl_s43 → B_ssl_s42 | L20 | ridge | 0.758 | 0.864 | 0.860 |
| B_ssl_s42 → B_ssl_s43 | L0 | raw | -0.919 | 0.187 | 0.936 |
| B_ssl_s42 → B_ssl_s43 | L0 | mean_scale | -0.548 | 0.187 | 0.996 |
| B_ssl_s42 → B_ssl_s43 | L0 | procrustes | 0.685 | 0.802 | 0.834 |
| B_ssl_s42 → B_ssl_s43 | L0 | ridge | 0.783 | 0.865 | 0.888 |
| B_ssl_s42 → B_ssl_s43 | L4 | raw | -0.518 | 0.267 | 0.803 |
| B_ssl_s42 → B_ssl_s43 | L4 | mean_scale | -0.485 | 0.267 | 1.021 |
| B_ssl_s42 → B_ssl_s43 | L4 | procrustes | 0.483 | 0.691 | 0.740 |
| B_ssl_s42 → B_ssl_s43 | L4 | ridge | 0.644 | 0.792 | 0.791 |
| B_ssl_s42 → B_ssl_s43 | L9 | raw | -0.312 | 0.371 | 0.889 |
| B_ssl_s42 → B_ssl_s43 | L9 | mean_scale | -0.239 | 0.371 | 1.007 |
| B_ssl_s42 → B_ssl_s43 | L9 | procrustes | 0.529 | 0.720 | 0.754 |
| B_ssl_s42 → B_ssl_s43 | L9 | ridge | 0.664 | 0.808 | 0.825 |
| B_ssl_s42 → B_ssl_s43 | L14 | raw | -0.369 | 0.408 | 0.981 |
| B_ssl_s42 → B_ssl_s43 | L14 | mean_scale | -0.164 | 0.408 | 1.004 |
| B_ssl_s42 → B_ssl_s43 | L14 | procrustes | 0.589 | 0.762 | 0.788 |
| B_ssl_s42 → B_ssl_s43 | L14 | ridge | 0.710 | 0.838 | 0.850 |
| B_ssl_s42 → B_ssl_s43 | L20 | raw | -0.366 | 0.356 | 0.886 |
| B_ssl_s42 → B_ssl_s43 | L20 | mean_scale | -0.263 | 0.356 | 1.001 |
| B_ssl_s42 → B_ssl_s43 | L20 | procrustes | 0.598 | 0.768 | 0.789 |
| B_ssl_s42 → B_ssl_s43 | L20 | ridge | 0.731 | 0.851 | 0.862 |
| B_ssl_s43 → B_ssl_s44 | L0 | raw | -1.097 | 0.192 | 1.053 |
| B_ssl_s43 → B_ssl_s44 | L0 | mean_scale | -0.551 | 0.192 | 1.000 |
| B_ssl_s43 → B_ssl_s44 | L0 | procrustes | 0.672 | 0.795 | 0.830 |
| B_ssl_s43 → B_ssl_s44 | L0 | ridge | 0.798 | 0.866 | 0.901 |
| B_ssl_s43 → B_ssl_s44 | L4 | raw | -1.192 | 0.284 | 1.209 |
| B_ssl_s43 → B_ssl_s44 | L4 | mean_scale | -0.407 | 0.284 | 0.990 |
| B_ssl_s43 → B_ssl_s44 | L4 | procrustes | 0.478 | 0.685 | 0.709 |
| B_ssl_s43 → B_ssl_s44 | L4 | ridge | 0.694 | 0.819 | 0.831 |
| B_ssl_s43 → B_ssl_s44 | L9 | raw | -0.680 | 0.345 | 1.068 |
| B_ssl_s43 → B_ssl_s44 | L9 | mean_scale | -0.280 | 0.345 | 0.994 |
| B_ssl_s43 → B_ssl_s44 | L9 | procrustes | 0.507 | 0.706 | 0.730 |
| B_ssl_s43 → B_ssl_s44 | L9 | ridge | 0.707 | 0.832 | 0.835 |
| B_ssl_s43 → B_ssl_s44 | L14 | raw | -0.511 | 0.367 | 0.975 |
| B_ssl_s43 → B_ssl_s44 | L14 | mean_scale | -0.239 | 0.367 | 0.994 |
| B_ssl_s43 → B_ssl_s44 | L14 | procrustes | 0.566 | 0.748 | 0.765 |
| B_ssl_s43 → B_ssl_s44 | L14 | ridge | 0.717 | 0.843 | 0.835 |
| B_ssl_s43 → B_ssl_s44 | L20 | raw | -0.795 | 0.336 | 1.122 |
| B_ssl_s43 → B_ssl_s44 | L20 | mean_scale | -0.302 | 0.336 | 0.996 |
| B_ssl_s43 → B_ssl_s44 | L20 | procrustes | 0.560 | 0.744 | 0.763 |
| B_ssl_s43 → B_ssl_s44 | L20 | ridge | 0.715 | 0.840 | 0.833 |
| B_ssl_s44 → B_ssl_s43 | L0 | raw | -0.892 | 0.192 | 0.950 |
| B_ssl_s44 → B_ssl_s43 | L0 | mean_scale | -0.552 | 0.192 | 1.000 |
| B_ssl_s44 → B_ssl_s43 | L0 | procrustes | 0.672 | 0.795 | 0.831 |
| B_ssl_s44 → B_ssl_s43 | L0 | ridge | 0.772 | 0.858 | 0.888 |
| B_ssl_s44 → B_ssl_s43 | L4 | raw | -0.500 | 0.284 | 0.827 |
| B_ssl_s44 → B_ssl_s43 | L4 | mean_scale | -0.434 | 0.284 | 1.010 |
| B_ssl_s44 → B_ssl_s43 | L4 | procrustes | 0.477 | 0.685 | 0.723 |
| B_ssl_s44 → B_ssl_s43 | L4 | ridge | 0.636 | 0.786 | 0.791 |
| B_ssl_s44 → B_ssl_s43 | L9 | raw | -0.473 | 0.345 | 0.936 |
| B_ssl_s44 → B_ssl_s43 | L9 | mean_scale | -0.295 | 0.345 | 1.006 |
| B_ssl_s44 → B_ssl_s43 | L9 | procrustes | 0.507 | 0.706 | 0.739 |
| B_ssl_s44 → B_ssl_s43 | L9 | ridge | 0.655 | 0.801 | 0.825 |
| B_ssl_s44 → B_ssl_s43 | L14 | raw | -0.590 | 0.367 | 1.026 |
| B_ssl_s44 → B_ssl_s43 | L14 | mean_scale | -0.254 | 0.367 | 1.006 |
| B_ssl_s44 → B_ssl_s43 | L14 | procrustes | 0.566 | 0.748 | 0.774 |
| B_ssl_s44 → B_ssl_s43 | L14 | ridge | 0.700 | 0.832 | 0.852 |
| B_ssl_s44 → B_ssl_s43 | L20 | raw | -0.426 | 0.336 | 0.891 |
| B_ssl_s44 → B_ssl_s43 | L20 | mean_scale | -0.312 | 0.336 | 1.004 |
| B_ssl_s44 → B_ssl_s43 | L20 | procrustes | 0.560 | 0.744 | 0.769 |
| B_ssl_s44 → B_ssl_s43 | L20 | ridge | 0.720 | 0.844 | 0.860 |
| B_ssl_s42 → B_ssl_s44 | L0 | raw | -0.288 | 0.379 | 0.986 |
| B_ssl_s42 → B_ssl_s44 | L0 | mean_scale | -0.176 | 0.379 | 0.996 |
| B_ssl_s42 → B_ssl_s44 | L0 | procrustes | 0.732 | 0.828 | 0.859 |
| B_ssl_s42 → B_ssl_s44 | L0 | ridge | 0.820 | 0.882 | 0.907 |
| B_ssl_s42 → B_ssl_s44 | L4 | raw | -0.045 | 0.519 | 0.971 |
| B_ssl_s42 → B_ssl_s44 | L4 | mean_scale | 0.060 | 0.519 | 1.011 |
| B_ssl_s42 → B_ssl_s44 | L4 | procrustes | 0.606 | 0.765 | 0.803 |
| B_ssl_s42 → B_ssl_s44 | L4 | ridge | 0.732 | 0.842 | 0.847 |
| B_ssl_s42 → B_ssl_s44 | L9 | raw | 0.128 | 0.588 | 0.950 |
| B_ssl_s42 → B_ssl_s44 | L9 | mean_scale | 0.210 | 0.588 | 1.001 |
| B_ssl_s42 → B_ssl_s44 | L9 | procrustes | 0.636 | 0.786 | 0.807 |
| B_ssl_s42 → B_ssl_s44 | L9 | ridge | 0.754 | 0.859 | 0.872 |
| B_ssl_s42 → B_ssl_s44 | L14 | raw | 0.213 | 0.633 | 0.956 |
| B_ssl_s42 → B_ssl_s44 | L14 | mean_scale | 0.287 | 0.633 | 0.998 |
| B_ssl_s42 → B_ssl_s44 | L14 | procrustes | 0.660 | 0.806 | 0.819 |
| B_ssl_s42 → B_ssl_s44 | L14 | ridge | 0.767 | 0.871 | 0.878 |
| B_ssl_s42 → B_ssl_s44 | L20 | raw | 0.246 | 0.659 | 0.994 |
| B_ssl_s42 → B_ssl_s44 | L20 | mean_scale | 0.341 | 0.659 | 0.997 |
| B_ssl_s42 → B_ssl_s44 | L20 | procrustes | 0.664 | 0.808 | 0.820 |
| B_ssl_s42 → B_ssl_s44 | L20 | ridge | 0.766 | 0.870 | 0.879 |

## Causal cross-seed swaps (donor -> recipient)

| pair | layer | method | frame R² | cos_c | WER | cWER | exact | retained (vs donor) | retained (vs recip) |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| B_ssl_s43 → B_ssl_s42 | L0 | raw | -1.188 | 0.187 | 1.540 | 0.971 | 0.000 | 0.03 [0.01, 0.06] | 0.03 [0.01, 0.06] |
| B_ssl_s43 → B_ssl_s42 | L0 | mean_scale | -0.560 | 0.187 | 0.599 | 0.566 | 0.160 | 0.56 [0.47, 0.64] | 0.60 [0.51, 0.69] |
| B_ssl_s43 → B_ssl_s42 | L0 | procrustes | 0.685 | 0.802 | 0.292 | 0.285 | 0.330 | 0.93 [0.87, 0.98] | 1.00 [0.94, 1.05] |
| B_ssl_s43 → B_ssl_s42 | L0 | ridge | 0.811 | 0.875 | 0.303 | 0.300 | 0.300 | 0.91 [0.84, 0.97] | 0.97 [0.92, 1.03] |
| B_ssl_s42 → B_ssl_s43 | L0 | raw | -0.919 | 0.187 | 1.974 | 0.997 | 0.000 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] |
| B_ssl_s42 → B_ssl_s43 | L0 | mean_scale | -0.548 | 0.187 | 0.587 | 0.574 | 0.060 | 0.60 [0.52, 0.67] | 0.55 [0.48, 0.63] |
| B_ssl_s42 → B_ssl_s43 | L0 | procrustes | 0.685 | 0.802 | 0.292 | 0.292 | 0.260 | 0.98 [0.93, 1.05] | 0.92 [0.87, 0.96] |
| B_ssl_s42 → B_ssl_s43 | L0 | ridge | 0.783 | 0.865 | 0.272 | 0.272 | 0.280 | 1.01 [0.96, 1.07] | 0.94 [0.90, 0.98] |
| B_ssl_s43 → B_ssl_s42 | L9 | raw | -0.658 | 0.371 | 0.591 | 0.551 | 0.130 | 0.58 [0.51, 0.65] | 0.62 [0.55, 0.70] |
| B_ssl_s43 → B_ssl_s42 | L9 | procrustes | 0.530 | 0.720 | 0.331 | 0.328 | 0.310 | 0.87 [0.81, 0.93] | 0.93 [0.87, 1.00] |
| B_ssl_s42 → B_ssl_s43 | L9 | raw | -0.312 | 0.371 | 0.431 | 0.431 | 0.110 | 0.76 [0.70, 0.83] | 0.71 [0.65, 0.76] |
| B_ssl_s42 → B_ssl_s43 | L9 | procrustes | 0.529 | 0.720 | 0.305 | 0.305 | 0.230 | 0.95 [0.90, 1.01] | 0.89 [0.84, 0.93] |
| B_ssl_s43 → B_ssl_s44 | L0 | raw | -1.097 | 0.192 | 1.491 | 0.984 | 0.000 | 0.02 [0.00, 0.04] | 0.02 [0.00, 0.05] |
| B_ssl_s43 → B_ssl_s44 | L0 | procrustes | 0.672 | 0.795 | 0.303 | 0.300 | 0.360 | 0.90 [0.84, 0.96] | 0.97 [0.91, 1.03] |
| B_ssl_s44 → B_ssl_s43 | L0 | raw | -0.892 | 0.192 | 1.883 | 0.993 | 0.000 | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] |
| B_ssl_s44 → B_ssl_s43 | L0 | procrustes | 0.672 | 0.795 | 0.305 | 0.305 | 0.240 | 0.96 [0.90, 1.04] | 0.90 [0.85, 0.94] |
| B_ssl_s42 → B_ssl_s44 | L0 | raw | -0.288 | 0.379 | 0.383 | 0.374 | 0.250 | 0.87 [0.80, 0.94] | 0.87 [0.79, 0.96] |
| B_ssl_s42 → B_ssl_s44 | L0 | procrustes | 0.732 | 0.828 | 0.285 | 0.281 | 0.350 | 1.00 [0.95, 1.06] | 1.00 [0.95, 1.07] |
