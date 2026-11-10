# N-best rescoring side test: A_ssl_s42

**Side test, never a headline number** (docs/DESIGN.md: no LM rescoring in headline results; docs/RESCORING.md). Weights are tuned on BIT-val only and applied unchanged to BIT-test.

Decoder BCI_AudioLLM (aero-1-audio). Candidates per trial: 12 (greedy + nucleus samples), 2.28 unique on BIT-test (2.14 on BIT-val). Rescorer: facebook/opt-6.7b (float16).

| rule | params (tuned on val) | val WER % | test WER % | Δ vs greedy, pp [95% CI] | p(not better) | changed vs greedy % | seen % | unseen % | BERTScore F1 | ΔBERTScore [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | - | 13.50 | 15.64 | +0.00 [+0.00, +0.00] | 1.0000 | 0.0 | 14.10 | 15.84 | 0.7785 | +0.0000 [+0.0000, +0.0000] |
| opt | - | 13.33 | 14.84 | -0.80 [-1.56, -0.04] | 0.0215 | 27.3 | 11.69 | 15.24 | 0.7945 | +0.0159 [+0.0068, +0.0251] |
| dec_opt | {"alpha": 0.2, "beta": 1} | 12.71 | 14.51 | -1.13 [-1.71, -0.55] | 0.0000 | 16.8 | 11.50 | 14.89 | 0.7971 | +0.0186 [+0.0116, +0.0260] |

Oracle WER (best candidate per trial, the headroom): BIT-test 12.24% (seen 9.46%, unseen 12.60%), BIT-val 11.02%.

Runtime: generation val 8.9 min (0.0622 s/candidate), test 9.1 min (0.064 s/candidate); OPT 0.3 min for 2494 texts (6.82 ms/text, mps).
