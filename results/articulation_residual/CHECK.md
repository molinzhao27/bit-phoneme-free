# Articulation residual check

Decision by the rule: **not_erased**. Sensitivity: on the input the readers beat the majority rate by 11.6 pp (linear), 30.7 pp (conv) (each needs 10).

Test sentences absent from train. Readers: accuracy / majority rate, bits per patch [95% CI]; at chance = accuracy ≤ majority + 2 pp and ≤ 0.05 bits for both. Words readable: the random word groups' mean plain AUC [95% CI].

| signal | variance removed (test) | linear reader | conv reader | at chance | words readable | sound, plain (median) | sound, new words (median) | sound share kept (median) |
|---|---|---|---|---|---|---|---|---|
| input | – | 52.6% / 41.0%, 0.901 [0.824, 0.979] | 71.7% / 41.0%, 2.450 [2.402, 2.501] | – | 0.620 [0.604, 0.637] | 0.605 | 0.577 | – |
| round 1 | 0.062 (TX 0.027, SBP 0.096) | 33.9% / 41.0%, -0.375 [-0.413, -0.338] | 48.3% / 41.0%, 0.979 [0.943, 1.019] | False | 0.586 [0.567, 0.606] | 0.536 | 0.506 | 0.34 |
| round 2 | 0.013 (TX 0.006, SBP 0.019) | 30.8% / 41.0%, -0.597 [-0.628, -0.570] | 43.4% / 41.0%, 0.593 [0.565, 0.622] | False | 0.582 [0.565, 0.599] | 0.514 | 0.481 | 0.10 |
| round 3 | 0.006 (TX 0.003, SBP 0.008) | 30.8% / 41.0%, -0.669 [-0.696, -0.643] | 40.3% / 41.0%, 0.067 [0.049, 0.084] | False | 0.566 [0.546, 0.585] | 0.503 | 0.473 | 0.07 |

Grammar labels, plain AUC: input: negation 0.695, question 0.798, past_vs_present 0.681; round 1: negation 0.636, question 0.798, past_vs_present 0.613; round 2: negation 0.654, question 0.669, past_vs_present 0.627; round 3: negation 0.657, question 0.680, past_vs_present 0.647
