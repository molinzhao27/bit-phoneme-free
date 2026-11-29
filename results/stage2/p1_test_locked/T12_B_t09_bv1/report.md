# P1 Diffusion Prior-Swap Report (`T12_B_ssl_aero-diff_s42`, `willett_2023_text:test`, `t=0.9`)

- **Dataset:** `willett_2023_text` (`train_n=8800`, `vocab=6576`) | **Split:** `test` (`n=440`)
- **Settings:** `threshold=0.9` | `top_k=32` | `apply_only_on_base_valid=True` | `eos_protect=True`
- **Provenance:** `git_sha=None` (`dirty=None`) | `code_sha256={'prior_swap.py': '9a2d04bf3c6f882d', 'eval_prior_swap.py': 'd18c9c515f4ed30a'}` | **Prespecified:** `P1_PREREGISTRATION.md@04b4f48:T12_ArmB_t0.9_rule1gate`
- **Rule 1 Reproduction:** `{'exact_vs_run': 0.9659, 'run_wer': 0.3097, 'here_wer': 0.3093, 'delta_pp': -0.04, 'passed': True}`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Rare1–2 | Snap→Known | =Base | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `baseline_t0.9_n440` | `none` / `none` | **30.93%** (base) | 24.50% | **2.13%** (3/108 · 0/33) | 3.3% (3/91) | 13.7% | 80.7% | 100.0% | 779/44/26 | 3.8 | 72.1s / 6.52G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t0.9_n440` | `unigram_b2t` / `base_causal` | **31.22%** (`+0.29` [-0.25, 0.86]) | 24.90% | **2.13%** (3/108 · 0/33) | 2.5% (3/118) | 15.7% | 72.4% | 66.6% (Δ147) | 781/51/25 | 3.8 | 135.7s / 6.52G |
