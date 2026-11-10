# I5: TopK SAEs on the encoder outputs

Rules: docs/MECH_INTERP.md §6j.

| Run | Seed | FVE | Dead | Live | phonetic | onset | session | time | trial | unlabelled |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 0 | 0.653 | 0.000 | 3072 | 0.018 | 0.000 | 0.000 | 0.000 | 0.000 | 0.982 |
| random | 1 | 0.651 | 0.000 | 3072 | 0.044 | 0.000 | 0.000 | 0.000 | 0.000 | 0.956 |
| ssl | 0 | 0.710 | 0.000 | 3052 | 0.007 | 0.000 | 0.072 | 0.000 | 0.007 | 0.915 |
| ssl | 1 | 0.710 | 0.000 | 3041 | 0.007 | 0.000 | 0.088 | 0.000 | 0.006 | 0.899 |
| A_ssl_s42 | 0 | 0.903 | 0.000 | 3007 | 0.374 | 0.047 | 0.000 | 0.014 | 0.000 | 0.566 |
| A_ssl_s42 | 1 | 0.903 | 0.000 | 3022 | 0.384 | 0.000 | 0.000 | 0.015 | 0.000 | 0.601 |
| A_ssl_aero-1-audio-diffusion_s42 | 0 | 0.908 | 0.000 | 2985 | 0.387 | 0.018 | 0.000 | 0.032 | 0.000 | 0.563 |
| A_ssl_aero-1-audio-diffusion_s42 | 1 | 0.908 | 0.000 | 3005 | 0.427 | 0.000 | 0.000 | 0.036 | 0.000 | 0.538 |
| B_ssl_s42 | 0 | 0.835 | 0.000 | 3068 | 0.241 | 0.000 | 0.000 | 0.008 | 0.008 | 0.742 |
| B_ssl_s42 | 1 | 0.836 | 0.000 | 3068 | 0.365 | 0.000 | 0.000 | 0.005 | 0.000 | 0.629 |
| B_ssl_s43 | 0 | 0.799 | 0.000 | 3069 | 0.124 | 0.000 | 0.000 | 0.007 | 0.000 | 0.869 |

## Verdicts

- gate_failures: ['B_ssl_s43 s0', 'random s0', 'random s1', 'ssl s0', 'ssl s1']
- stopped: True

## Dictionary similarity (mean best-match activation correlation)

- random s0 -> random s1: 0.152
- ssl s0 -> ssl s1: 0.320
- A_ssl_s42 s0 -> A_ssl_s42 s1: 0.399
- A_ssl_aero-1-audio-diffusion_s42 s0 -> A_ssl_aero-1-audio-diffusion_s42 s1: 0.400
- B_ssl_s42 s0 -> B_ssl_s42 s1: 0.209
- B_ssl_s42 s0 -> B_ssl_s43 s0: 0.173
- A_ssl_s42 s0 -> B_ssl_s42 s0: 0.185
- A_ssl_aero-1-audio-diffusion_s42 s0 -> B_ssl_s42 s0: 0.184
- random s0 -> B_ssl_s42 s0: 0.075
- ssl s0 -> B_ssl_s42 s0: 0.131

## Top sentences (first seed)

- B_ssl_s42 unlabelled f1163 (w 5.6983): details of this plot were reported two years ago | it's actually turning out to be even worse than we thought | keeping things concise is usually the way to go
- B_ssl_s42 unlabelled f423 (w 2.7678): we're going to have to do something | did you have to do that | who do they need to trade before the deadline
- B_ssl_s42 unlabelled f1401 (w 2.4017): it is fine | it didn't matter | it is impressive in more than just quantity
- B_ssl_s42 trial f1979 (w 0.8706): first of all remember to be nice | there seems to be some confusion about this | we're going to have to do something
- B_ssl_s42 trial f1812 (w 0.0060): but you have friends that have children | what do you think | he's an indoor cat
- B_ssl_s43 unlabelled f422 (w 3.1356): we're going to have to do something | what do you like to do this time of year | did you have to do that
- B_ssl_s43 unlabelled f1490 (w 1.4535): not that she will remember them | not all men pay their employees less | he won't do that yet
- B_ssl_s43 unlabelled f1769 (w 1.3939): it didn't matter | it comes down to measuring | it is fine
