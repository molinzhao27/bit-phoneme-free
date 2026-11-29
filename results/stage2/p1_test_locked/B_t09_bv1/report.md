# P1 Diffusion Prior-Swap Report (`B_ssl_aero-1-audio-diffusion_s42`, `BIT-test`, `t=0.9`)

- **Dataset:** `brandman_2024_text` (`train_n=8072`, `vocab=3744`) | **Split:** `test` (`n=713`)
- **Settings:** `threshold=0.9` | `top_k=32` | `apply_only_on_base_valid=True` | `eos_protect=True`
- **Provenance:** `git_sha=None` (`dirty=None`) | `code_sha256={'prior_swap.py': '9a2d04bf3c6f882d', 'eval_prior_swap.py': 'd18c9c515f4ed30a'}` | **Prespecified:** `P1_PREREGISTRATION.md@04b4f48:T15_ArmB_t0.9_secondary_rule1gate`
- **Rule 1 Reproduction:** `{'exact_vs_run': 0.9593, 'run_wer': 0.2176, 'here_wer': 0.2174, 'delta_pp': -0.02, 'passed': True}`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Rare1–2 | Snap→Known | =Base | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `baseline_t0.9_n713` | `none` / `none` | **21.74%** (base) | 15.81% | **5.28%** (14/232 · 1/52) | 11.5% (15/131) | 28.1% | 82.1% | 100.0% | 941/61/35 | 3.4 | 114.8s / 6.73G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t0.9_n713` | `unigram_b2t` / `base_causal` | **21.53%** (`-0.21` [-0.68, 0.25]) | 15.75% | **7.75%** (22/232 · 0/52) | 11.8% (22/187) | 28.1% | 76.6% | 73.4% (Δ190) | 934/68/25 | 3.4 | 205.8s / 6.74G |
