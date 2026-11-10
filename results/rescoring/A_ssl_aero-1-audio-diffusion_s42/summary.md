# N-best rescoring side test: A_ssl_aero-1-audio-diffusion_s42

**Side test, never a headline number** (docs/DESIGN.md: no LM rescoring in headline results; docs/RESCORING.md). Weights are tuned on BIT-val only and applied unchanged to BIT-test.

Decoder BCI_DiffusionLLM (aero-1-audio-diffusion). Candidates per trial: 12 (greedy + nucleus samples), 1.85 unique on BIT-test (1.79 on BIT-val). Rescorer: facebook/opt-6.7b (float16).

| rule | params (tuned on val) | val WER % | test WER % | Δ vs greedy, pp [95% CI] | p(not better) | changed vs greedy % | seen % | unseen % | BERTScore F1 | ΔBERTScore [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | - | 14.50 | 15.68 | +0.00 [+0.00, +0.00] | 1.0000 | 0.0 | 13.73 | 15.93 | 0.7544 | +0.0000 [+0.0000, +0.0000] |
| opt | - | 13.84 | 15.03 | -0.65 [-0.94, -0.38] | 0.0000 | 18.2 | 12.80 | 15.32 | 0.7655 | +0.0112 [+0.0059, +0.0166] |
| dec_opt | {"alpha": 1.5, "beta": -0.5} | 13.88 | 15.01 | -0.67 [-0.95, -0.41] | 0.0000 | 17.3 | 12.80 | 15.29 | 0.7659 | +0.0115 [+0.0065, +0.0169] |

Oracle WER (best candidate per trial, the headroom): BIT-test 14.34% (seen 12.06%, unseen 14.63%), BIT-val 13.37%.

Runtime: generation val 19.3 min (0.1354 s/candidate), test 19.2 min (0.1344 s/candidate); OPT 0.2 min for 1752 texts (7.75 ms/text, mps).
