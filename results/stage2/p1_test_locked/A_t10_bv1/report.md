# P1 Diffusion Prior-Swap Report (`A_ssl_aero-1-audio-diffusion_s42`, `BIT-test`, `t=1`)

- **Dataset:** `brandman_2024_text` (`train_n=8072`, `vocab=3744`) | **Split:** `test` (`n=713`)
- **Settings:** `threshold=1` | `top_k=32` | `apply_only_on_base_valid=True` | `eos_protect=True`
- **Provenance:** `git_sha=None` (`dirty=None`) | `code_sha256={'prior_swap.py': '9a2d04bf3c6f882d', 'eval_prior_swap.py': 'd18c9c515f4ed30a'}` | **Prespecified:** `P1_PREREGISTRATION.md@04b4f48:T15_ArmA_t1.0_primary`
- **Rule 1 Reproduction:** `None`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Rare1–2 | Snap→Known | =Base | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `baseline_t1_n713` | `none` / `none` | **15.37%** (base) | 10.24% | **19.72%** (55/232 · 1/52) | 24.6% (56/228) | 57.0% | 63.7% | 100.0% | 697/16/20 | 10.8 | 283.5s / 6.73G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t1_n713` | `unigram_b2t` / `base_causal` | **14.57%** (`-0.80` [-1.17, -0.44]) | 9.86% | **25.35%** (70/232 · 2/52) | 28.1% (72/256) | 60.9% | 57.8% | 81.3% (Δ133) | 658/16/21 | 10.7 | 565.3s / 6.74G |
