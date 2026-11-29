# P1 Diffusion Prior-Swap Audit & Controls Report (`B_ssl_aero-1-audio-diffusion_s42`, `BIT-val`, `t=0.9`)

- **Trials:** `713` | **Threshold:** `0.9` | **Top-K:** `32` | **apply_only_on_base_valid:** `True`
- **Rule 1 Reproduction:** `{'exact_vs_run': 0.9719, 'run_wer': 0.2077, 'here_wer': 0.209, 'delta_pp': 0.13, 'passed': True}`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Snap→Known | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---|---:|---:|
| `baseline_t0.9_n713` | `none` / `none` | **20.90%** (base) | 13.70% | **4.18%** (12/245 · 1/66) | 9.4% (13/138) | 80.6% | 921/33/23 | 3.3 | 113.9s / 6.73G |
| `placebo_k32_t0.9_n713` | `placebo` / `none` | **20.90%** (`+0.00` [0.0, 0.0]) | 13.70% | **4.18%** (12/245 · 1/66) | 9.5% (13/137) | 81.0% | 921/33/23 | 3.3 | 114.7s / 6.73G |
| `a0.5_b0_unigram_b2t_none_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `none` | **20.88%** (`-0.02` [-0.38, 0.34] / pl `-0.02` [-0.38, 0.34]) | 13.97% | **6.75%** (20/245 · 1/66) | 11.1% (21/189) | 73.1% | 918/37/21 | 3.3 | 115.4s / 6.73G |
| `a0.8_b0_unigram_b2t_none_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `none` | **21.05%** (`+0.15` [-0.31, 0.62] / pl `+0.15` [-0.31, 0.62]) | 14.40% | **9.32%** (28/245 · 1/66) | 11.7% (29/249) | 66.8% | 920/42/22 | 3.3 | 115.4s / 6.73G |
| `a0_b0.35_none_base_causal_ep1_k32_bv1_t0.9_n713` | `none` / `base_causal` | **20.75%** (`-0.15` [-0.5, 0.19] / pl `-0.15` [-0.5, 0.19]) | 13.67% | **5.14%** (15/245 · 1/66) | 15.4% (16/104) | 85.2% | 905/40/25 | 3.3 | 205.3s / 6.75G |
| `a0_b0.5_none_base_causal_ep1_k32_bv1_t0.9_n713` | `none` / `base_causal` | **20.81%** (`-0.09` [-0.51, 0.33] / pl `-0.09` [-0.51, 0.33]) | 13.76% | **5.47%** (16/245 · 1/66) | 16.4% (17/104) | 84.7% | 910/42/21 | 3.3 | 205.5s / 6.75G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `base_causal` | **20.58%** (`-0.32` [-0.7, 0.07] / pl `-0.32` [-0.7, 0.07]) | 13.67% | **6.43%** (19/245 · 1/66) | 12.1% (20/165) | 73.8% | 897/41/24 | 3.3 | 206.6s / 6.75G |
| `a0.8_b0.5_unigram_b2t_base_causal_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `base_causal` | **20.45%** (`-0.45` [-0.93, 0.04] / pl `-0.45` [-0.93, 0.04]) | 13.82% | **8.36%** (25/245 · 1/66) | 13.3% (26/196) | 71.8% | 887/45/24 | 3.3 | 207.0s / 6.75G |

## Matched 4-Way Synergy Interaction CIs (`both - a_only - b_only + zero`)

- `unigram_b2t_a0.5_b0.35_vs_placebo_k32_t0.9_n713`: WER `-0.15 pp` [-0.55, 0.24] (sig=`False`) | Novel `-1.29 pp` [-3.13, 0.35] (sig=`False`)
- `unigram_b2t_a0.8_b0.5_vs_placebo_k32_t0.9_n713`: WER `-0.51 pp` [-1.05, 0.0] (sig=`False`) | Novel `-2.25 pp` [-4.79, 0.0] (sig=`False`)
