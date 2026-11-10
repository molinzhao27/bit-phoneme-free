# N-best rescoring side test: B_ssl_s42

**Side test, never a headline number** (docs/DESIGN.md: no LM rescoring in headline results; docs/RESCORING.md). Weights are tuned on BIT-val only and applied unchanged to BIT-test.

Decoder BCI_AudioLLM (aero-1-audio). Candidates per trial: 12 (greedy + nucleus samples), 3.42 unique on BIT-test (3.33 on BIT-val). Rescorer: facebook/opt-6.7b (float16).

| rule | params (tuned on val) | val WER % | test WER % | Δ vs greedy, pp [95% CI] | p(not better) | changed vs greedy % | seen % | unseen % | BERTScore F1 | ΔBERTScore [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | - | 31.68 | 34.34 | +0.00 [+0.00, +0.00] | 1.0000 | 0.0 | 19.67 | 36.21 | 0.6346 | +0.0000 [+0.0000, +0.0000] |
| opt | - | 30.91 | 34.30 | -0.04 [-1.18, +1.09] | 0.4862 | 42.9 | 20.59 | 36.04 | 0.6397 | +0.0051 [-0.0039, +0.0139] |
| dec_opt | {"alpha": 0.05, "beta": 0} | 30.16 | 32.81 | -1.53 [-2.49, -0.62] | 0.0004 | 18.5 | 18.18 | 34.67 | 0.6454 | +0.0108 [+0.0045, +0.0175] |

Oracle WER (best candidate per trial, the headroom): BIT-test 26.29% (seen 17.07%, unseen 27.46%), BIT-val 23.70%.

Runtime: generation val 9.0 min (0.0634 s/candidate), test 9.3 min (0.0649 s/candidate); OPT 0.9 min for 7766 texts (7.06 ms/text, mps).
