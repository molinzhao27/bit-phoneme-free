# P1 Diffusion Prior-Swap Audit & Controls Report (`A_ssl_aero-1-audio-diffusion_s42`, `BIT-val`, `t=0.9`)

- **Trials:** `713` | **Threshold:** `0.9` | **Top-K:** `32` | **apply_only_on_base_valid:** `True`
- **Rule 1 Reproduction:** `{'exact_vs_run': 0.9804, 'run_wer': 0.1444, 'here_wer': 0.145, 'delta_pp': 0.06, 'passed': True}`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Snap→Known | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---|---:|---:|
| `baseline_t0.9_n713` | `none` / `none` | **14.50%** (base) | 9.20% | **20.58%** (63/245 · 1/66) | 27.1% (64/236) | 59.8% | 640/24/14 | 2.7 | 99.8s / 6.73G |
| `placebo_k32_t0.9_n713` | `placebo` / `none` | **14.50%** (`+0.00` [0.0, 0.0]) | 9.20% | **20.58%** (63/245 · 1/66) | 27.1% (64/236) | 59.8% | 640/24/14 | 2.7 | 100.4s / 6.73G |
| `a0.5_b0_unigram_b2t_none_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `none` | **14.50%** (`+0.00` [-0.25, 0.25] / pl `+0.00` [-0.25, 0.25]) | 9.35% | **23.15%** (71/245 · 1/66) | 26.9% (72/268) | 57.3% | 639/23/16 | 2.7 | 100.6s / 6.73G |
| `a0_b0.35_none_base_causal_ep1_k32_bv1_t0.9_n713` | `none` / `base_causal` | **14.14%** (`-0.36` [-0.64, -0.09] / pl `-0.36` [-0.64, -0.09]) | 8.80% | **20.90%** (64/245 · 1/66) | 31.2% (65/208) | 66.8% | 623/24/14 | 2.7 | 175.3s / 6.75G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `base_causal` | **14.01%** (`-0.49` [-0.83, -0.17] / pl `-0.49` [-0.83, -0.17]) | 8.89% | **23.79%** (73/245 · 1/66) | 29.4% (74/252) | 62.3% | 618/23/14 | 2.7 | 175.6s / 6.75G |
| `a3.5_b0.6_seen_b2t_base_causal_ep1_k32_bv1_t0.9_n713` | `seen_b2t` / `base_causal` | **13.90%** (`-0.60` [-1.04, -0.17] / pl `-0.60` [-1.04, -0.17]) | 9.29% | **30.23%** (93/245 · 1/66) | 28.4% (94/331) | 45.7% | 611/24/15 | 2.7 | 175.4s / 6.75G |

## Matched 4-Way Synergy Interaction CIs (`both - a_only - b_only + zero`)

- `unigram_b2t_a0.5_b0.35_vs_placebo_k32_t0.9_n713`: WER `-0.13 pp` [-0.39, 0.13] (sig=`False`) | Novel `+0.32 pp` [-1.3, 2.07] (sig=`False`)
