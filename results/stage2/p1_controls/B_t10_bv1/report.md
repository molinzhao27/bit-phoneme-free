# P1 Diffusion Prior-Swap Audit & Controls Report (`B_ssl_aero-1-audio-diffusion_s42`, `BIT-val`, `t=1`)

- **Trials:** `713` | **Threshold:** `1` | **Top-K:** `32` | **apply_only_on_base_valid:** `True`
- **Rule 1 Reproduction:** `None`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Snap→Known | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---|---:|---:|
| `baseline_t1_n713` | `none` / `none` | **20.15%** (base) | 12.95% | **5.14%** (15/245 · 1/66) | 11.8% (16/136) | 80.5% | 896/28/18 | 10.7 | 283.4s / 6.73G |
| `placebo_k32_t1_n713` | `placebo` / `none` | **20.15%** (`+0.00` [0.0, 0.0]) | 12.95% | **5.14%** (15/245 · 1/66) | 12.0% (16/133) | 81.1% | 895/29/18 | 10.7 | 286.5s / 6.73G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t1_n713` | `unigram_b2t` / `base_causal` | **19.70%** (`-0.45` [-0.86, -0.02] / pl `-0.45` [-0.86, -0.02]) | 12.73% | **8.04%** (24/245 · 1/66) | 15.0% (25/167) | 73.2% | 871/31/19 | 10.7 | 566.1s / 6.75G |
| `a0.8_b0.5_unigram_b2t_base_causal_ep1_k32_bv1_t1_n713` | `unigram_b2t` / `base_causal` | **19.57%** (`-0.58` [-1.1, -0.06] / pl `-0.58` [-1.1, -0.06]) | 12.92% | **9.97%** (30/245 · 1/66) | 15.6% (31/199) | 71.5% | 858/37/20 | 10.7 | 565.7s / 6.75G |
