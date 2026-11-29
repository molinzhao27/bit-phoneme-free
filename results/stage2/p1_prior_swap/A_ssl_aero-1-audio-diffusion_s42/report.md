# P1 Diffusion Prior-Swap / ILME Report (`A_ssl_aero-1-audio-diffusion_s42`, `BIT-val`)

- **Trials:** `713` (`novel_only=False`), **Train vocab:** `3744` words
- **Settings:** `eos_protect=True`, `renorm_temp=False`, `threshold=0.9`
- **Rule 1 Reproduction:** `{'exact_vs_run': 0.9804, 'run_wer': 0.1444, 'here_wer': 0.145, 'delta_pp': 0.06, 'passed': True}`

| Config | `α` | `β` | Null / Base | **WER** (Δ vs base [95% CI]) | **Novel Recall** (Δ [95% CI]) | Snap→Known | In-Vocab Unseen | Passes |
|---|---:|---:|---|---|---|---|---|---:|
| `baseline_a0_b0` | 0 | 0 | `unigram_b2t` / `base_causal` | **14.50%** (base) | **20.58%** (64/311) | 59.8% | 90.64% | 2.7 |
| `a0_b0.5_seen_b2t_base_causal_ep1_k32` | 0 | 0.5 | `seen_b2t` / `base_causal` | **14.14%** (`-0.36` [-0.72, -0.02]) | **20.90%** (65/311, `+0.32` [-2.37, 3.08]) | 65.8% | 91.03% | 2.7 |
| `a2.5_b0_seen_b2t_base_causal_ep1_k32` | 2.5 | 0 | `seen_b2t` / `base_causal` | **14.52%** (`+0.02` [-0.3, 0.35]) | **26.05%** (81/311, `+5.47` [2.86, 8.36]) | 39.3% | 90.12% | 2.8 |
| `a1.5_b0.4_seen_b2t_base_causal_ep1_k32` | 1.5 | 0.4 | `seen_b2t` / `base_causal` | **13.95%** (`-0.56` [-0.91, -0.21]) | **25.40%** (79/311, `+4.82` [1.92, 8.0]) | 54.7% | 90.88% | 2.7 |
| `a2.5_b0.5_seen_b2t_base_causal_ep1_k32` | 2.5 | 0.5 | `seen_b2t` / `base_causal` | **14.01%** (`-0.49` [-0.89, -0.1]) | **27.65%** (86/311, `+7.07` [3.78, 10.47]) | 46.3% | 90.59% | 2.8 |
| `a3.5_b0.6_seen_b2t_base_causal_ep1_k32` | 3.5 | 0.6 | `seen_b2t` / `base_causal` | **13.97%** (`-0.53` [-1.03, -0.04]) | **31.83%** (99/311, `+11.25` [7.34, 15.31]) | 39.4% | 90.33% | 2.8 |
| `a4.5_b0.7_seen_b2t_base_causal_ep1_k32` | 4.5 | 0.7 | `seen_b2t` / `base_causal` | **14.14%** (`-0.36` [-0.91, 0.17]) | **32.48%** (101/311, `+11.90` [7.92, 15.95]) | 32.3% | 90.12% | 2.9 |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32` | 0.5 | 0.35 | `unigram_b2t` / `base_causal` | **13.99%** (`-0.51` [-0.9, -0.13]) | **24.12%** (75/311, `+3.54` [0.7, 6.54]) | 60.7% | 90.88% | 2.7 |
| `a0.8_b0.5_unigram_b2t_base_causal_ep1_k32` | 0.8 | 0.5 | `unigram_b2t` / `base_causal` | **14.05%** (`-0.45` [-0.89, 0.0]) | **25.40%** (79/311, `+4.82` [1.68, 8.14]) | 54.5% | 90.75% | 2.8 |
