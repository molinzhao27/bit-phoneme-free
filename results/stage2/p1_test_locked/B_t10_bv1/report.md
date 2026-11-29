# P1 Diffusion Prior-Swap Report (`B_ssl_aero-1-audio-diffusion_s42`, `BIT-test`, `t=1`)

- **Dataset:** `brandman_2024_text` (`train_n=8072`, `vocab=3744`) | **Split:** `test` (`n=713`)
- **Settings:** `threshold=1` | `top_k=32` | `apply_only_on_base_valid=True` | `eos_protect=True`
- **Provenance:** `git_sha=None` (`dirty=None`) | `code_sha256={'prior_swap.py': '9a2d04bf3c6f882d', 'eval_prior_swap.py': 'd18c9c515f4ed30a'}` | **Prespecified:** `P1_PREREGISTRATION.md@04b4f48:T15_ArmB_t1.0_primary`
- **Rule 1 Reproduction:** `None`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Rare1–2 | Snap→Known | =Base | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `baseline_t1_n713` | `none` / `none` | **20.99%** (base) | 14.86% | **5.28%** (14/232 · 1/52) | 11.6% (15/129) | 29.8% | 81.8% | 100.0% | 921/50/30 | 10.8 | 285.2s / 6.73G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t1_n713` | `unigram_b2t` / `base_causal` | **20.55%** (`-0.44` [-0.96, 0.08]) | 14.83% | **9.15%** (26/232 · 0/52) | 13.3% (26/195) | 29.8% | 76.0% | 70.5% (Δ210) | 899/58/23 | 10.8 | 570.5s / 6.74G |
