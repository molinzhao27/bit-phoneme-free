# Part-of-speech check (25926 tokens, 8785 trials; rules in docs/POS_CHECK.md)

Classes {'NOUN': 8828, 'VERB': 8438, 'ADJ': 3815, 'ADV': 4254, 'PROPN': 591}; out-of-vocabulary 10.2% of tokens.

## Accuracy (%)

| model | all | in-vocabulary | out-of-vocabulary |
|---|---|---|---|
| majority | 34.1 | 32.3 | 49.3 |
| word_majority | 89.1 | 93.6 | 49.3 |
| ctx | 66.5 | 67.0 | 62.6 |
| ctx_lr | 67.7 | 68.3 | 62.5 |
| phon | 65.8 | 67.1 | 54.2 |
| neural | 57.9 | 59.0 | 48.4 |
| neural_pre | 53.2 | 53.8 | 47.7 |
| ctx+neural_pre | 67.1 | 67.9 | 60.2 |
| phon+neural | 68.0 | 69.6 | 54.3 |
| resid | 55.5 | 56.4 | 47.3 |

## Readings (difference in points, 95% interval)

| comparison | all | out-of-vocabulary |
|---|---|---|
| R1 neural - majority | +23.8 [+23.0, +24.6] holds | -1.0 [-2.9, +1.2] |
| R2 phon+neural - phon | +2.3 [+1.7, +2.8] holds | +0.1 [-1.8, +2.0] |
| neural - phon | -7.9 [-8.6, -7.1] holds | -5.9 [-8.1, -3.7] holds |
| R3 ctx+neural_pre - ctx | +0.6 [+0.1, +1.1] holds | -2.4 [-4.1, -0.7] holds |
| neural_pre - context | -14.6 [-15.3, -13.9] holds | -14.8 [-17.0, -12.5] holds |
| neural - context | -9.8 [-10.5, -9.1] holds | -14.1 [-16.5, -11.8] holds |
| resid - neural | -2.4 [-3.0, -1.8] holds | -1.0 [-2.8, +0.7] |
| resid - majority | +21.5 [+20.7, +22.2] holds | -2.0 [-4.1, +0.1] |

## Regress-out leak (fold 0; bits about the frame's phoneme, 39 classes)

| probe | before | after | kept |
|---|---|---|---|
| linear | 1.99 (46.1%) | 0.49 (21.9%) | 24.8% |
| network | 3.08 (61.8%) | 3.01 (59.5%) | 97.7% |

## Time course (500 ms windows; correlation of the two curves 0.13)

| window start (ms) | -2500 | -2200 | -1900 | -1600 | -1300 | -1000 | -700 | -400 | -100 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| neural | 44.8 | 46.1 | 47.0 | 47.3 | 47.1 | 47.1 | 47.8 | 48.8 | 51.7 | 51.0 |
| phon | 42.6 | 46.9 | 50.3 | 52.4 | 50.4 | 42.4 | 36.3 | 47.9 | 47.6 | 46.7 |

## Ambiguous word forms (22 words, 1744 tokens)

accuracy: word_majority 63.3, ctx 56.7, neural 42.9, ctx+neural_pre 55.4

neural - word majority: -20.4 [-23.5, -17.1] holds; ctx+neural_pre - ctx: -1.3 [-3.5, +0.9]
