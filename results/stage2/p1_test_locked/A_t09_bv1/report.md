# P1 Diffusion Prior-Swap Report (`A_ssl_aero-1-audio-diffusion_s42`, `BIT-test`, `t=0.9`)

- **Dataset:** `brandman_2024_text` (`train_n=8072`, `vocab=3744`) | **Split:** `test` (`n=713`)
- **Settings:** `threshold=0.9` | `top_k=32` | `apply_only_on_base_valid=True` | `eos_protect=True`
- **Provenance:** `git_sha=None` (`dirty=None`) | `code_sha256={'prior_swap.py': '9a2d04bf3c6f882d', 'eval_prior_swap.py': 'd18c9c515f4ed30a'}` | **Prespecified:** `P1_PREREGISTRATION.md@04b4f48:T15_ArmA_t0.9_secondary_rule1gate`
- **Rule 1 Reproduction:** `{'exact_vs_run': 0.9748, 'run_wer': 0.1558, 'here_wer': 0.1568, 'delta_pp': 0.1, 'passed': True}`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Rare1–2 | Snap→Known | =Base | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `baseline_t0.9_n713` | `none` / `none` | **15.68%** (base) | 10.51% | **19.37%** (54/232 · 1/52) | 24.7% (55/223) | 56.2% | 64.2% | 100.0% | 707/20/21 | 2.7 | 100.6s / 6.73G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `base_causal` | **15.03%** (`-0.65` [-1.0, -0.3]) | 10.24% | **24.30%** (67/232 · 2/52) | 27.4% (69/252) | 59.2% | 58.5% | 82.9% (Δ122) | 676/20/21 | 2.7 | 176.2s / 6.74G |
