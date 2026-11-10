# N-best rescoring side test: B_ssl_aero-1-audio-diffusion_s42

**Side test, never a headline number** (docs/DESIGN.md: no LM rescoring in headline results; docs/RESCORING.md). Weights are tuned on BIT-val only and applied unchanged to BIT-test.

Decoder BCI_DiffusionLLM (aero-1-audio-diffusion). Candidates per trial: 12 (greedy + nucleus samples), 2.47 unique on BIT-test (2.32 on BIT-val). Rescorer: facebook/opt-6.7b (float16).

| rule | params (tuned on val) | val WER % | test WER % | Δ vs greedy, pp [95% CI] | p(not better) | changed vs greedy % | seen % | unseen % | BERTScore F1 | ΔBERTScore [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | - | 20.90 | 21.74 | +0.00 [+0.00, +0.00] | 1.0000 | 0.0 | 10.76 | 23.14 | 0.6840 | +0.0000 [+0.0000, +0.0000] |
| opt | - | 20.45 | 21.15 | -0.59 [-0.97, -0.21] | 0.0013 | 27.6 | 10.20 | 22.55 | 0.6913 | +0.0073 [+0.0009, +0.0136] |
| dec_opt | {"alpha": 0.5, "beta": 2} | 20.28 | 21.07 | -0.67 [-1.03, -0.32] | 0.0002 | 22.3 | 10.58 | 22.41 | 0.6942 | +0.0101 [+0.0042, +0.0161] |

Oracle WER (best candidate per trial, the headroom): BIT-test 19.81% (seen 9.28%, unseen 21.15%), BIT-val 19.36%.

Runtime: generation val 21.5 min (0.1504 s/candidate), test 21.5 min (0.1505 s/candidate); OPT 0.9 min for 7766 texts (7.06 ms/text, mps).
