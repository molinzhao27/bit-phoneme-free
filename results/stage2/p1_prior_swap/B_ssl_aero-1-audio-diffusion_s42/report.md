# P1 Diffusion Prior-Swap / ILME Report (`B_ssl_aero-1-audio-diffusion_s42`, `BIT-val`)

- **Trials:** `713` (`novel_only=False`), **Train vocab:** `3744` words
- **Settings:** `eos_protect=True`, `renorm_temp=False`, `threshold=0.9`
- **Rule 1 Reproduction:** `{'exact_vs_run': 0.9719, 'run_wer': 0.2077, 'here_wer': 0.209, 'delta_pp': 0.13, 'passed': True}`

| Config | `α` | `β` | Null / Base | **WER** (Δ vs base [95% CI]) | **Novel Recall** (Δ [95% CI]) | Snap→Known | In-Vocab Unseen | Passes |
|---|---:|---:|---|---|---|---|---|---:|
| `baseline_a0_b0` | 0 | 0 | `unigram_b2t` / `base_causal` | **20.90%** (base) | **4.18%** (13/311) | 80.6% | 84.29% | 3.3 |
| `a0_b0.5_seen_b2t_base_causal_ep1_k32` | 0 | 0.5 | `seen_b2t` / `base_causal` | **20.79%** (`-0.11` [-0.52, 0.3]) | **5.47%** (17/311, `+1.29` [0.0, 2.95]) | 84.5% | 84.29% | 3.3 |
| `a2.5_b0_seen_b2t_base_causal_ep1_k32` | 2.5 | 0 | `seen_b2t` / `base_causal` | **21.13%** (`+0.24` [-0.17, 0.65]) | **9.65%** (30/311, `+5.47` [2.68, 8.52]) | 56.3% | 83.71% | 3.4 |
| `a1.5_b0.4_seen_b2t_base_causal_ep1_k32` | 1.5 | 0.4 | `seen_b2t` / `base_causal` | **20.58%** (`-0.32` [-0.74, 0.11]) | **9.00%** (28/311, `+4.82` [2.64, 7.28]) | 72.3% | 84.21% | 3.4 |
| `a2.5_b0.5_seen_b2t_base_causal_ep1_k32` | 2.5 | 0.5 | `seen_b2t` / `base_causal` | **20.64%** (`-0.26` [-0.79, 0.3]) | **11.90%** (37/311, `+7.72` [4.83, 10.9]) | 61.0% | 83.97% | 3.4 |
| `a3.5_b0.6_seen_b2t_base_causal_ep1_k32` | 3.5 | 0.6 | `seen_b2t` / `base_causal` | **21.33%** (`+0.43` [-0.22, 1.1]) | **14.47%** (45/311, `+10.29` [6.71, 13.97]) | 46.5% | 83.08% | 3.5 |
| `a4.5_b0.7_seen_b2t_base_causal_ep1_k32` | 4.5 | 0.7 | `seen_b2t` / `base_causal` | **21.97%** (`+1.07` [0.34, 1.8]) | **15.43%** (48/311, `+11.25` [7.52, 15.13]) | 41.1% | 82.38% | 3.6 |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32` | 0.5 | 0.35 | `unigram_b2t` / `base_causal` | **20.34%** (`-0.56` [-1.05, -0.06]) | **7.72%** (24/311, `+3.54` [1.46, 5.88]) | 75.3% | 84.39% | 3.4 |
| `a0.8_b0.5_unigram_b2t_base_causal_ep1_k32` | 0.8 | 0.5 | `unigram_b2t` / `base_causal` | **20.21%** (`-0.68` [-1.3, -0.06]) | **10.61%** (33/311, `+6.43` [3.6, 9.64]) | 70.9% | 84.44% | 3.5 |
