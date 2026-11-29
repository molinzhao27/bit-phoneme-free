# P1 Diffusion Prior-Swap Report (`T12_B_ssl_aero-diff_s42`, `willett_2023_text:test`, `t=1`)

- **Dataset:** `willett_2023_text` (`train_n=8800`, `vocab=6576`) | **Split:** `test` (`n=440`)
- **Settings:** `threshold=1` | `top_k=32` | `apply_only_on_base_valid=True` | `eos_protect=True`
- **Provenance:** `git_sha=None` (`dirty=None`) | `code_sha256={'prior_swap.py': '9a2d04bf3c6f882d', 'eval_prior_swap.py': 'd18c9c515f4ed30a'}` | **Prespecified:** `P1_PREREGISTRATION.md@04b4f48:T12_ArmB_t1.0_primary`
- **Rule 1 Reproduction:** `None`

| Config | Prior / Base | **WER** (Δbase / Δplacebo) | Non-Nov WER | **Novel Rec** (1-BPE / m-BPE) | Nov Prec | Rare1–2 | Snap→Known | =Base | S / D / I | Passes | Sec / VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `baseline_t1_n440` | `none` / `none` | **29.91%** (base) | 23.16% | **2.13%** (3/108 · 0/33) | 3.4% (3/88) | 15.7% | 82.8% | 100.0% | 763/36/22 | 10.6 | 167.4s / 6.52G |
| `a0.5_b0.35_unigram_b2t_base_causal_ep1_k32_bv1_t1_n440` | `unigram_b2t` / `base_causal` | **30.02%** (`+0.11` [-0.44, 0.69]) | 23.51% | **2.13%** (3/108 · 0/33) | 2.7% (3/111) | 16.3% | 76.1% | 65.7% (Δ151) | 762/42/20 | 10.6 | 339.5s / 6.52G |
