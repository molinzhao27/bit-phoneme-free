# P1 Diffusion Prior-Swap Audit & Controls Report (`A_ssl_aero-1-audio-diffusion_s42`, `BIT-val`, `t=1`)

- **Trials:** `713` | **Threshold:** `1` | **Top-K:** `32` | **apply_only_on_base_valid:** `True`
- **Rule 1 Reproduction:** `None`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Snap→Known | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---|---:|---:|
| `baseline_t1_n713` | `none` / `none` | **14.20%** (base) | 9.07% | **21.54%** (66/245 · 1/66) | 28.6% (67/234) | 60.2% | 633/20/11 | 10.6 | 278.7s / 6.73G |
| `placebo_k32_t1_n713` | `placebo` / `none` | **14.20%** (`+0.00` [0.0, 0.0]) | 9.07% | **21.54%** (66/245 · 1/66) | 28.6% (67/234) | 60.2% | 633/20/11 | 10.6 | 282.0s / 6.73G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t1_n713` | `unigram_b2t` / `base_causal` | **13.65%** (`-0.56` [-0.9, -0.23] / pl `-0.56` [-0.9, -0.23]) | 8.74% | **25.08%** (77/245 · 1/66) | 30.2% (78/258) | 59.7% | 608/20/10 | 10.6 | 557.7s / 6.75G |
| `a3.5_b0.6_seen_b2t_base_causal_ep1_k32_bv1_t1_n713` | `seen_b2t` / `base_causal` | **13.73%** (`-0.47` [-0.94, 0.0] / pl `-0.47` [-0.94, 0.0]) | 9.29% | **30.87%** (95/245 · 1/66) | 28.0% (96/343) | 43.3% | 610/21/11 | 10.5 | 553.1s / 6.75G |
