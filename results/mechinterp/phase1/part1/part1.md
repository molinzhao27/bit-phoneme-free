# Phase 1 Part I: encoder representations (I0, I1, I3)

BIT-val, 713 trials, 100 ms frames; labels from arm A's CTC alignment (they favour arm A). 2000 trial-bootstrap replicates, 10000 label permutations. Speech frames 63,147; interior frames for I3 33,371.

## Answer

- **I1 rule (articulatory organisation):** 119 of 121 source × layer representations pass (r > 0, Holm-corrected Mantel p < 0.05).
  Not passing: B AR LEACE/ablated, B diff LEACE/ablated.
  - vs input at the output layer, **sharpens**: A CTC/final, A CTC/posterior.
  - vs input at the output layer, **discards**: random/final, SSL/final, C Stage 1/final, A AR/final, A diff/final, B AR s42/final, B AR s43/final, B AR s44/final, B diff s42/final, B diff s43/final, C AR/final, C diff/final, B AR LEACE/ablated, B diff LEACE/ablated.
  - vs input at the output layer, **keeps (n.s.)**: none.
  - Verdicts vs input use bias-corrected bootstrap intervals; with plain percentile intervals they differ for 4 of 120 representations: B AR s42/layer_1 (keeps (n.s.)), B AR s43/layer_1 (keeps (n.s.)), B diff s42/layer_2 (sharpens), C AR/layer_0 (sharpens).
- **I3 rule, previous phoneme, output layer:** present in 17 of 17.
- **I3 rule, next phoneme, output layer:** present in 17 of 17.
- **I3 rule, next+1 phoneme, output layer:** present in 17 of 17.

### Reading (hand-written from the tables below)

- **Articulatory geometry is everywhere except after LEACE**, but training reshapes it. The Stage 2 encoders' read-in (`layer_0`) sharpens the input's layout (+0.02 to +0.07 in A, B and C diff; C AR n.s.; SSL and C Stage 1 don't), then r mostly falls with depth; at the output only A's CTC encoder and its posterior stay above the input. The fall in B and C is the vowel/consonant split collapsing (C/V-split r 0.47 → 0.12–0.19), while articulatory order *within* consonants rises (0.22 → 0.37–0.39, CIs exclude 0) and within vowels mostly rises (+0.09 to +0.15; B diff s42 n.s.). Arm A keeps more of the split (0.37–0.57) and sharpens consonants (+0.09 to +0.20), while its vowel order falls (A diff and A CTC CIs exclude 0; A AR n.s.).
- **Objectives, not decoders, set the geometry.** B AR, B diff, C AR and C diff have nearly the same output RDM (Spearman 0.95–0.97, seeds included); arm A's differs (0.42–0.52 against B AR / B diff s42). AR vs diffusion within an arm: I0 bits equal in A, −0.04 in B, −0.19 in C; I1 r equal in B s42 and C, −0.026 in A, +0.055 in B s43; I3 next −0.03 to +0.01 in B, −0.055 in C. B AR seeds differ by ≤ 0.044 bits (I0) and ≤ 0.035 (I1 r).
- **Neighbour phonemes are readable beyond the bigram in every representation**, including the raw input (next 0.54, previous 0.13, next+1 0.33 bits), so I3's rule passes everywhere; anticipation beats carry-over everywhere except C Stage 1 (output −0.12 bits, deep layers). In encoder layers ≥ 1 this is contextual mixing by full-trial attention, not articulatory coarticulation; only `input` and `layer_0` are local, and even there label timing can contribute.
- **LEACE removes the frame's own phoneme but not its neighbours.** Erased B AR / B diff: I0 0.03 / 0.04 bits (9.2 / 9.4% vs majority 8.4%), I1 r 0.08 / 0.04 (not organised), RDM agreement with the frozen encoder ~0.25; yet the next phoneme keeps 0.74 / 0.70 bits beyond the bigram (55 / 52% of the frozen encoder's), next+1 73 / 66%, previous 55 / 61%.
- **C Stage 1** holds the least phoneme information of any trained encoder at its output (0.90 bits, below the input's 1.55 and SSL's 1.40) and the lowest r (0.24); its I0 and I3-next fall with depth from layer 4 on.

## Rules (fixed before the run)

1. **I0, layer-wise phoneme probe** (context for the rest): per source and layer (layer_0…7, final; `input`; A_ctc `posterior`; the `ablated` reps), a linear multinomial probe on labelled non-SIL speech frames (39 classes), 5-fold cross-validation grouped by trial, L2 chosen inside training folds. Report accuracy, majority baseline, and information in bits (log-loss improvement over the class prior), with a trial-bootstrap CI.
2. **I1, articulatory geometry.** Per source and layer: the 39 phoneme centroids (speech frames), their correlation-distance RDM, and its Spearman correlation with an articulatory-feature RDM (build a standard ARPAbet table: consonants by place, manner, voicing; vowels by height, backness, rounding, plus diphthong/rhotic flags; Hamming or a weighted feature distance — document the table in code). Mantel permutation p (permute phoneme labels, 10,000) and a trial-bootstrap CI (resample trials, recompute centroids). Also partial Spearman controlling for a phoneme-frequency RDM (|log freq difference|). **Rule:** an encoder/layer "is articulatorily organised" if r > 0 with Mantel p < 0.05 (Holm-corrected across sources × layers); the comparative claim "training keeps / sharpens / discards the input's articulatory layout" is made only from the bootstrap CI of r(source, layer) − r(input).
3. **I3, coarticulation.** From frames inside phoneme j (exclude SIL frames and the first and last frame of each phoneme segment, so labels don't leak from boundary frames), decode the identity of the previous phoneme and the next phoneme (ignoring SIL; also next+1). Baseline: the same target predicted from the current phoneme label alone (bigram, fit on training folds). **Rule:** coarticulatory information is present for a source/layer if the features add information beyond the current-label baseline: bits(features + current one-hot) − bits(current only) > 0 with trial-bootstrap 95% CI above 0. Report per source at `final` and the best layer, and the anticipation (next) vs carry-over (previous) asymmetry.

## I0: phoneme probe, bits (accuracy %)

Majority baseline 8.4% [7.7, 9.1] (0 bits by construction). Rows: layers; `out` = final / input / posterior / ablated.

| source | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | out |
|---|---|---|---|---|---|---|---|---|---|
| input |  |  |  |  |  |  |  |  | 1.55 (34) |
| random | 1.34 (31) | 1.34 (31) | 1.34 (31) | 1.34 (31) | 1.34 (31) | 1.34 (31) | 1.34 (31) | 1.33 (31) | 1.33 (31) |
| SSL | 1.11 (26) | 1.20 (28) | 1.30 (30) | 1.39 (31) | 1.44 (32) | 1.42 (32) | 1.38 (32) | 1.40 (32) | 1.40 (32) |
| A CTC | 1.70 (37) | 2.03 (43) | 2.57 (52) | 2.94 (59) | 3.31 (66) | 3.57 (72) | 3.77 (77) | 3.88 (80) | 3.83 (79) |
| A CTC posterior |  |  |  |  |  |  |  |  | 3.64 (77) |
| C Stage 1 | 1.47 (32) | 1.44 (32) | 1.45 (32) | 1.42 (32) | 1.34 (31) | 1.19 (28) | 1.08 (27) | 0.90 (24) | 0.90 (24) |
| A AR | 1.70 (37) | 2.04 (43) | 2.58 (52) | 2.95 (59) | 3.30 (66) | 3.52 (71) | 3.68 (75) | 3.74 (77) | 3.75 (77) |
| A diff | 1.70 (37) | 2.03 (43) | 2.57 (52) | 2.94 (59) | 3.30 (66) | 3.52 (71) | 3.69 (75) | 3.75 (77) | 3.75 (77) |
| B AR s42 | 1.62 (35) | 1.79 (38) | 2.06 (43) | 2.18 (45) | 2.26 (47) | 2.35 (48) | 2.36 (48) | 2.38 (48) | 2.40 (49) |
| B AR s43 | 1.65 (36) | 1.78 (38) | 2.10 (43) | 2.23 (46) | 2.33 (47) | 2.35 (48) | 2.37 (48) | 2.37 (48) | 2.37 (48) |
| B AR s44 | 1.63 (35) | 1.77 (38) | 2.01 (42) | 2.15 (44) | 2.26 (46) | 2.32 (47) | 2.34 (48) | 2.34 (48) | 2.35 (48) |
| B diff s42 | 1.64 (36) | 1.78 (38) | 2.05 (43) | 2.17 (45) | 2.26 (46) | 2.30 (47) | 2.33 (47) | 2.34 (47) | 2.35 (48) |
| B diff s43 | 1.63 (35) | 1.76 (38) | 2.03 (42) | 2.13 (44) | 2.24 (46) | 2.29 (47) | 2.31 (47) | 2.34 (47) | 2.34 (48) |
| C AR | 1.63 (35) | 1.82 (39) | 2.06 (43) | 2.16 (45) | 2.27 (46) | 2.32 (47) | 2.35 (47) | 2.40 (49) | 2.41 (49) |
| C diff | 1.63 (35) | 1.75 (38) | 1.99 (42) | 2.08 (43) | 2.15 (44) | 2.18 (45) | 2.20 (45) | 2.22 (45) | 2.22 (45) |
| B AR LEACE |  |  |  |  |  |  |  |  | 0.03 (9) |
| B diff LEACE |  |  |  |  |  |  |  |  | 0.04 (9) |

Output layer with trial-bootstrap 95% CIs:

| source/rep | bits | CI | acc % | CI |
|---|---|---|---|---|
| input/input | 1.549 | [1.497, 1.601] | 34.4 | [33.6, 35.3] |
| random/final | 1.330 | [1.282, 1.377] | 30.8 | [30.0, 31.6] |
| SSL/final | 1.399 | [1.352, 1.447] | 32.0 | [31.1, 32.9] |
| A CTC/final | 3.829 | [3.769, 3.890] | 79.3 | [78.2, 80.5] |
| A CTC/posterior | 3.637 | [3.579, 3.696] | 76.7 | [75.5, 77.8] |
| C Stage 1/final | 0.900 | [0.864, 0.935] | 24.2 | [23.4, 25.0] |
| A AR/final | 3.747 | [3.685, 3.808] | 76.5 | [75.4, 77.6] |
| A diff/final | 3.747 | [3.686, 3.809] | 76.6 | [75.5, 77.7] |
| B AR s42/final | 2.396 | [2.330, 2.460] | 48.8 | [47.7, 49.9] |
| B AR s43/final | 2.373 | [2.316, 2.429] | 47.9 | [46.8, 49.0] |
| B AR s44/final | 2.352 | [2.300, 2.403] | 48.0 | [46.9, 49.0] |
| B diff s42/final | 2.350 | [2.295, 2.402] | 47.5 | [46.4, 48.6] |
| B diff s43/final | 2.337 | [2.283, 2.388] | 47.5 | [46.5, 48.6] |
| C AR/final | 2.408 | [2.350, 2.466] | 48.6 | [47.5, 49.7] |
| C diff/final | 2.218 | [2.166, 2.269] | 45.3 | [44.3, 46.4] |
| B AR LEACE/ablated | 0.033 | [0.023, 0.044] | 9.2 | [8.5, 9.8] |
| B diff LEACE/ablated | 0.038 | [0.029, 0.047] | 9.4 | [8.7, 10.1] |

## I1: articulatory RSA, Spearman r by layer

`*` = organised by the rule; ↑ / ↓ = r above / below the input's (bias-corrected bootstrap CI of the difference excludes 0), no arrow = not different.

| source | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | out |
|---|---|---|---|---|---|---|---|---|---|
| input |  |  |  |  |  |  |  |  | 0.50* |
| random | 0.47*↓ | 0.47*↓ | 0.47*↓ | 0.47*↓ | 0.47*↓ | 0.47*↓ | 0.47*↓ | 0.47*↓ | 0.47*↓ |
| SSL | 0.45*↓ | 0.41*↓ | 0.40*↓ | 0.40*↓ | 0.40*↓ | 0.39*↓ | 0.38*↓ | 0.36*↓ | 0.39*↓ |
| A CTC | 0.56*↑ | 0.50* | 0.42*↓ | 0.37*↓ | 0.38*↓ | 0.46*↓ | 0.42*↓ | 0.41*↓ | 0.56*↑ |
| A CTC posterior |  |  |  |  |  |  |  |  | 0.81*↑ |
| C Stage 1 | 0.49* | 0.43*↓ | 0.43*↓ | 0.41*↓ | 0.38*↓ | 0.35*↓ | 0.32*↓ | 0.23*↓ | 0.24*↓ |
| A AR | 0.56*↑ | 0.51* | 0.42*↓ | 0.34*↓ | 0.35*↓ | 0.42*↓ | 0.41*↓ | 0.36*↓ | 0.43*↓ |
| A diff | 0.56*↑ | 0.49* | 0.39*↓ | 0.33*↓ | 0.36*↓ | 0.41*↓ | 0.41*↓ | 0.34*↓ | 0.41*↓ |
| B AR s42 | 0.52*↑ | 0.47*↓ | 0.40*↓ | 0.37*↓ | 0.32*↓ | 0.30*↓ | 0.30*↓ | 0.27*↓ | 0.28*↓ |
| B AR s43 | 0.53*↑ | 0.49*↓ | 0.42*↓ | 0.39*↓ | 0.35*↓ | 0.29*↓ | 0.29*↓ | 0.25*↓ | 0.25*↓ |
| B AR s44 | 0.53*↑ | 0.42*↓ | 0.37*↓ | 0.35*↓ | 0.32*↓ | 0.30*↓ | 0.29*↓ | 0.26*↓ | 0.28*↓ |
| B diff s42 | 0.53*↑ | 0.54*↑ | 0.53* | 0.50* | 0.41*↓ | 0.35*↓ | 0.33*↓ | 0.29*↓ | 0.28*↓ |
| B diff s43 | 0.53*↑ | 0.49* | 0.45*↓ | 0.43*↓ | 0.39*↓ | 0.35*↓ | 0.34*↓ | 0.33*↓ | 0.30*↓ |
| C AR | 0.51* | 0.51* | 0.44*↓ | 0.40*↓ | 0.35*↓ | 0.32*↓ | 0.31*↓ | 0.28*↓ | 0.27*↓ |
| C diff | 0.52*↑ | 0.49* | 0.45*↓ | 0.42*↓ | 0.36*↓ | 0.32*↓ | 0.32*↓ | 0.28*↓ | 0.28*↓ |
| B AR LEACE |  |  |  |  |  |  |  |  | 0.08↓ |
| B diff LEACE |  |  |  |  |  |  |  |  | 0.04↓ |

Output layer: r with CI, Holm p, partial r (frequency RDM controlled), r − r(input) with CI, and the within-class r (descriptive; permutations within class). I1 CIs are bias-corrected percentile intervals (resampled centroids are noisier, so replicate r's are biased down; `r_ci_pct` in part1.json has the plain ones).

| source/rep | r | CI | p Holm | partial r | CI | r − r(input) | CI | verdict |
|---|---|---|---|---|---|---|---|---|
| input/input | 0.499 | [0.483, 0.543] | 0.0121 | 0.499 | [0.484, 0.543] | – | – | – |
| random/final | 0.468 | [0.448, 0.527] | 0.0121 | 0.469 | [0.448, 0.528] | -0.031 | [-0.043, -0.016] | discards |
| SSL/final | 0.386 | [0.368, 0.425] | 0.0121 | 0.388 | [0.369, 0.430] | -0.113 | [-0.133, -0.091] | discards |
| A CTC/final | 0.565 | [0.551, 0.593] | 0.0121 | 0.567 | [0.553, 0.594] | +0.066 | [0.027, 0.090] | sharpens |
| A CTC/posterior | 0.805 | [0.801, 0.811] | 0.0121 | 0.806 | [0.803, 0.813] | +0.306 | [0.260, 0.325] | sharpens |
| C Stage 1/final | 0.242 | [0.238, 0.276] | 0.0121 | 0.243 | [0.237, 0.279] | -0.257 | [-0.280, -0.187] | discards |
| A AR/final | 0.434 | [0.422, 0.458] | 0.0121 | 0.440 | [0.428, 0.464] | -0.065 | [-0.109, -0.044] | discards |
| A diff/final | 0.409 | [0.395, 0.433] | 0.0121 | 0.414 | [0.400, 0.437] | -0.090 | [-0.127, -0.070] | discards |
| B AR s42/final | 0.283 | [0.268, 0.312] | 0.0121 | 0.283 | [0.268, 0.313] | -0.216 | [-0.254, -0.198] | discards |
| B AR s43/final | 0.247 | [0.234, 0.272] | 0.0121 | 0.249 | [0.236, 0.273] | -0.252 | [-0.293, -0.232] | discards |
| B AR s44/final | 0.279 | [0.265, 0.305] | 0.0121 | 0.279 | [0.265, 0.305] | -0.220 | [-0.258, -0.205] | discards |
| B diff s42/final | 0.283 | [0.269, 0.315] | 0.0121 | 0.284 | [0.270, 0.316] | -0.216 | [-0.258, -0.200] | discards |
| B diff s43/final | 0.302 | [0.289, 0.333] | 0.0121 | 0.303 | [0.289, 0.334] | -0.197 | [-0.234, -0.180] | discards |
| C AR/final | 0.275 | [0.263, 0.300] | 0.0121 | 0.276 | [0.264, 0.300] | -0.224 | [-0.263, -0.205] | discards |
| C diff/final | 0.278 | [0.265, 0.306] | 0.0121 | 0.279 | [0.266, 0.307] | -0.221 | [-0.256, -0.205] | discards |
| B AR LEACE/ablated | 0.081 | [0.069, 0.189] | 0.0526 | 0.083 | [0.070, 0.189] | -0.418 | [-0.448, -0.321] | discards |
| B diff LEACE/ablated | 0.040 | [0.018, 0.170] | 0.1338 | 0.044 | [0.021, 0.172] | -0.459 | [-0.503, -0.390] | discards |

What drives r (descriptive): `C/V split` = Spearman of the RDM with a binary vowel-vs-consonant model (the articulatory RDM puts every C–V pair at its maximum, 360 of 741 pairs); within-class r over vowel pairs (105) and consonant pairs (276), permutations within class, with the difference from the input's (bias-corrected CI).

| source/rep | C/V split | r vowels (p) | Δ vs input | r consonants (p) | Δ vs input |
|---|---|---|---|---|---|
| input/input | 0.47 | 0.32 (0.0027) | – | 0.22 (0.0016) | – |
| random/final | 0.44 | 0.32 (0.0042) | -0.00 [-0.03, 0.03] | 0.23 (0.0010) | +0.00 [-0.01, 0.02] |
| SSL/final | 0.34 | 0.36 (0.0020) | +0.04 [0.00, 0.10] | 0.24 (0.0013) | +0.02 [0.00, 0.04] |
| A CTC/final | 0.57 | 0.20 (0.0254) | -0.12 [-0.18, -0.05] | 0.31 (0.0001) | +0.09 [0.06, 0.12] |
| A CTC/posterior | 0.86 | 0.29 (0.0041) | -0.03 [-0.09, 0.05] | 0.42 (0.0001) | +0.20 [0.16, 0.24] |
| C Stage 1/final | 0.17 | 0.32 (0.0045) | -0.00 [-0.05, 0.12] | 0.25 (0.0006) | +0.03 [-0.01, 0.10] |
| A AR/final | 0.38 | 0.26 (0.0087) | -0.06 [-0.12, 0.01] | 0.38 (0.0001) | +0.16 [0.12, 0.20] |
| A diff/final | 0.37 | 0.22 (0.0158) | -0.10 [-0.16, -0.03] | 0.31 (0.0001) | +0.09 [0.05, 0.12] |
| B AR s42/final | 0.17 | 0.40 (0.0001) | +0.09 [0.03, 0.17] | 0.38 (0.0001) | +0.15 [0.12, 0.18] |
| B AR s43/final | 0.12 | 0.46 (0.0001) | +0.14 [0.09, 0.21] | 0.37 (0.0001) | +0.15 [0.11, 0.18] |
| B AR s44/final | 0.15 | 0.42 (0.0002) | +0.10 [0.04, 0.16] | 0.39 (0.0001) | +0.17 [0.13, 0.20] |
| B diff s42/final | 0.18 | 0.36 (0.0011) | +0.04 [-0.02, 0.11] | 0.38 (0.0001) | +0.15 [0.12, 0.18] |
| B diff s43/final | 0.19 | 0.41 (0.0001) | +0.10 [0.04, 0.16] | 0.37 (0.0001) | +0.14 [0.11, 0.17] |
| C AR/final | 0.16 | 0.41 (0.0002) | +0.10 [0.04, 0.16] | 0.37 (0.0001) | +0.14 [0.11, 0.18] |
| C diff/final | 0.16 | 0.47 (0.0001) | +0.15 [0.10, 0.22] | 0.37 (0.0001) | +0.15 [0.11, 0.18] |
| B AR LEACE/ablated | 0.06 | 0.18 (0.0367) | -0.13 [-0.24, 0.15] | 0.08 (0.0953) | -0.14 [-0.20, -0.05] |
| B diff LEACE/ablated | 0.02 | 0.08 (0.1992) | -0.24 [-0.38, -0.07] | 0.05 (0.1783) | -0.17 [-0.25, -0.08] |

## I3: coarticulation, gain in bits beyond the current-label (bigram) baseline

Interior frames with a target: previous 31,682, next 23,330, next+1 22,763. Bigram baseline over the class prior: previous 0.41, next 1.26, next+1 0.51 bits. Best layer is chosen per source and target on the same data (descriptive). Asymmetry = next − previous gain on frames that have both.

| source | prev (out) | next (out) | next+1 (out) | prev best | next best | next+1 best | next − prev (out) |
|---|---|---|---|---|---|---|---|
| input | 0.127 [0.105, 0.149] | 0.541 [0.514, 0.568] | 0.326 [0.300, 0.352] | 0.127 (input) | 0.541 (input) | 0.326 (input) | +0.403 [0.373, 0.433] |
| random | 0.130 [0.111, 0.147] | 0.508 [0.478, 0.538] | 0.240 [0.222, 0.257] | 0.130 (L0) | 0.509 (L0) | 0.240 (L5) | +0.372 [0.341, 0.403] |
| SSL | 0.192 [0.164, 0.221] | 0.575 [0.537, 0.613] | 0.278 [0.261, 0.296] | 0.235 (L4) | 0.579 (L7) | 0.279 (L5) | +0.327 [0.286, 0.368] |
| A CTC | 1.174 [1.106, 1.241] | 1.890 [1.844, 1.936] | 1.435 [1.387, 1.485] | 1.207 (L7) | 1.918 (L7) | 1.463 (L7) | +0.471 [0.403, 0.538] |
| A CTC posterior | 0.358 [0.327, 0.386] | 1.195 [1.160, 1.231] | 0.361 [0.334, 0.388] | 1.207 (L7) | 1.918 (L7) | 1.463 (L7) | +0.766 [0.726, 0.809] |
| C Stage 1 | 0.249 [0.220, 0.280] | 0.277 [0.247, 0.310] | 0.142 [0.126, 0.157] | 0.318 (L4) | 0.599 (L3) | 0.347 (L3) | -0.119 [-0.163, -0.077] |
| A AR | 1.177 [1.096, 1.259] | 1.903 [1.855, 1.953] | 1.410 [1.358, 1.466] | 1.177 (final) | 1.910 (L6) | 1.420 (L7) | +0.428 [0.355, 0.502] |
| A diff | 1.205 [1.129, 1.283] | 1.906 [1.858, 1.954] | 1.405 [1.351, 1.459] | 1.210 (L7) | 1.906 (final) | 1.416 (L7) | +0.396 [0.322, 0.470] |
| B AR s42 | 0.609 [0.563, 0.656] | 1.330 [1.287, 1.369] | 0.989 [0.946, 1.032] | 0.625 (L6) | 1.330 (final) | 0.994 (L7) | +0.591 [0.537, 0.646] |
| B AR s43 | 0.717 [0.665, 0.768] | 1.354 [1.315, 1.394] | 1.070 [1.025, 1.114] | 0.739 (L6) | 1.357 (L7) | 1.070 (L7) | +0.472 [0.413, 0.528] |
| B AR s44 | 0.674 [0.630, 0.719] | 1.288 [1.247, 1.329] | 0.930 [0.888, 0.972] | 0.680 (L6) | 1.290 (L7) | 0.931 (L7) | +0.486 [0.433, 0.541] |
| B diff s42 | 0.606 [0.562, 0.647] | 1.338 [1.295, 1.380] | 1.035 [0.990, 1.082] | 0.606 (final) | 1.339 (L7) | 1.036 (L7) | +0.612 [0.560, 0.667] |
| B diff s43 | 0.595 [0.550, 0.638] | 1.324 [1.282, 1.367] | 1.005 [0.959, 1.047] | 0.609 (L6) | 1.330 (L7) | 1.012 (L7) | +0.615 [0.559, 0.672] |
| C AR | 0.627 [0.582, 0.671] | 1.301 [1.261, 1.343] | 0.916 [0.872, 0.960] | 0.627 (final) | 1.304 (L7) | 0.924 (L6) | +0.574 [0.520, 0.632] |
| C diff | 0.633 [0.587, 0.680] | 1.246 [1.205, 1.288] | 0.912 [0.869, 0.954] | 0.645 (L7) | 1.251 (L7) | 0.914 (L7) | +0.443 [0.387, 0.500] |
| B AR LEACE | 0.336 [0.294, 0.378] | 0.735 [0.699, 0.773] | 0.725 [0.683, 0.769] | 0.336 (ablated) | 0.735 (ablated) | 0.725 (ablated) | +0.265 [0.210, 0.318] |
| B diff LEACE | 0.369 [0.328, 0.409] | 0.696 [0.656, 0.737] | 0.685 [0.641, 0.732] | 0.369 (ablated) | 0.696 (ablated) | 0.685 (ablated) | +0.193 [0.141, 0.246] |

I3 next-phoneme gain by layer (bits):

| source | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | out |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 |
| SSL | 0.39 | 0.42 | 0.47 | 0.53 | 0.57 | 0.57 | 0.54 | 0.58 | 0.58 |
| A CTC | 0.74 | 0.96 | 1.30 | 1.46 | 1.64 | 1.80 | 1.91 | 1.92 | 1.89 |
| C Stage 1 | 0.60 | 0.58 | 0.60 | 0.60 | 0.54 | 0.45 | 0.39 | 0.28 | 0.28 |
| A AR | 0.74 | 0.96 | 1.30 | 1.46 | 1.65 | 1.84 | 1.91 | 1.89 | 1.90 |
| A diff | 0.74 | 0.96 | 1.29 | 1.45 | 1.63 | 1.81 | 1.91 | 1.90 | 1.91 |
| B AR s42 | 0.71 | 0.88 | 1.07 | 1.17 | 1.24 | 1.29 | 1.30 | 1.33 | 1.33 |
| B AR s43 | 0.73 | 0.85 | 1.09 | 1.20 | 1.28 | 1.32 | 1.33 | 1.36 | 1.35 |
| B AR s44 | 0.71 | 0.85 | 1.01 | 1.11 | 1.19 | 1.25 | 1.25 | 1.29 | 1.29 |
| B diff s42 | 0.73 | 0.86 | 1.10 | 1.17 | 1.26 | 1.31 | 1.31 | 1.34 | 1.34 |
| B diff s43 | 0.72 | 0.86 | 1.10 | 1.18 | 1.26 | 1.30 | 1.31 | 1.33 | 1.32 |
| C AR | 0.72 | 0.90 | 1.10 | 1.17 | 1.24 | 1.28 | 1.29 | 1.30 | 1.30 |
| C diff | 0.72 | 0.85 | 1.05 | 1.13 | 1.20 | 1.23 | 1.24 | 1.25 | 1.25 |

## Paired contrasts (output layer; trial-bootstrap 95% CI of the difference)

| contrast | I0 bits | I1 r | I3 next | I3 prev |
|---|---|---|---|---|
| SSL vs random | +0.069 [0.045, 0.095] | -0.082 [-0.107, -0.059] | +0.067 [0.043, 0.091] | +0.063 [0.041, 0.083] |
| SSL vs input | -0.150 [-0.174, -0.125] | -0.113 [-0.133, -0.091] | +0.034 [0.012, 0.056] | +0.065 [0.046, 0.083] |
| A AR vs B AR s42 | +1.351 [1.310, 1.393] | +0.152 [0.131, 0.168] | +0.574 [0.535, 0.611] | +0.568 [0.504, 0.629] |
| C AR vs B AR s42 | +0.012 [-0.016, 0.039] | -0.008 [-0.020, 0.003] | -0.028 [-0.049, -0.008] | +0.018 [-0.012, 0.047] |
| C Stage 1 vs SSL | -0.499 [-0.531, -0.468] | -0.144 [-0.170, -0.080] | -0.299 [-0.335, -0.259] | +0.057 [0.026, 0.090] |
| B AR s43 vs s42 | -0.023 [-0.049, 0.003] | -0.035 [-0.047, -0.025] | +0.025 [0.003, 0.047] | +0.108 [0.073, 0.142] |
| B AR s44 vs s42 | -0.044 [-0.069, -0.019] | -0.004 [-0.013, 0.002] | -0.042 [-0.061, -0.022] | +0.065 [0.034, 0.094] |
| B AR s44 vs s43 | -0.021 [-0.040, -0.002] | +0.031 [0.021, 0.042] | -0.066 [-0.088, -0.043] | -0.043 [-0.079, -0.008] |
| B diff s43 vs s42 | -0.013 [-0.029, 0.004] | +0.019 [0.011, 0.030] | -0.014 [-0.036, 0.009] | -0.011 [-0.040, 0.018] |
| A diff vs A AR | +0.001 [-0.012, 0.014] | -0.026 [-0.033, -0.017] | +0.003 [-0.012, 0.018] | +0.028 [0.005, 0.052] |
| B diff vs B AR (s42) | -0.046 [-0.072, -0.019] | +0.001 [-0.010, 0.010] | +0.009 [-0.016, 0.031] | -0.003 [-0.034, 0.030] |
| B diff vs B AR (s43) | -0.036 [-0.057, -0.016] | +0.055 [0.046, 0.068] | -0.030 [-0.052, -0.008] | -0.122 [-0.159, -0.086] |
| C diff vs C AR | -0.190 [-0.212, -0.170] | +0.003 [-0.008, 0.012] | -0.055 [-0.077, -0.033] | +0.006 [-0.025, 0.038] |
| B AR LEACE vs frozen | -2.363 [-2.428, -2.296] | -0.202 [-0.217, -0.120] | -0.594 [-0.624, -0.566] | -0.273 [-0.303, -0.245] |
| B diff LEACE vs frozen | -2.311 [-2.366, -2.255] | -0.243 [-0.270, -0.150] | -0.642 [-0.672, -0.612] | -0.237 [-0.264, -0.209] |

## RDM agreement (descriptive): Spearman between output-layer RDMs

| RDM | input | SSL | A CTC | B AR s42 | B diff s42 |
|---|---|---|---|---|---|
| input | 1.00 | 0.91 | 0.63 | 0.64 | 0.67 |
| random | 0.98 | 0.92 | 0.62 | 0.64 | 0.67 |
| SSL | 0.91 | 1.00 | 0.59 | 0.69 | 0.74 |
| A CTC | 0.63 | 0.59 | 1.00 | 0.42 | 0.44 |
| A CTC posterior | 0.61 | 0.48 | 0.82 | 0.35 | 0.35 |
| C Stage 1 | 0.55 | 0.57 | 0.34 | 0.67 | 0.66 |
| A AR | 0.53 | 0.52 | 0.88 | 0.48 | 0.50 |
| A diff | 0.58 | 0.58 | 0.91 | 0.49 | 0.52 |
| B AR s42 | 0.64 | 0.69 | 0.42 | 1.00 | 0.97 |
| B AR s43 | 0.59 | 0.65 | 0.39 | 0.96 | 0.95 |
| B AR s44 | 0.63 | 0.69 | 0.42 | 0.97 | 0.96 |
| B diff s42 | 0.67 | 0.74 | 0.44 | 0.97 | 1.00 |
| B diff s43 | 0.68 | 0.74 | 0.46 | 0.96 | 0.97 |
| C AR | 0.60 | 0.64 | 0.38 | 0.96 | 0.95 |
| C diff | 0.63 | 0.68 | 0.40 | 0.97 | 0.96 |
| B AR LEACE | 0.25 | 0.30 | 0.17 | 0.26 | 0.28 |
| B diff LEACE | 0.24 | 0.28 | 0.20 | 0.23 | 0.24 |

Not recomputed: B_ssl_frozen_s42/ablated (bit-identical to B_ssl_s42/final (no eraser)); B_ssl_aero-1-audio-diffusion_ownenc-frozen_s42/ablated (bit-identical to B_ssl_aero-1-audio-diffusion_s42/final (no eraser)).

## Caveats

- Labels come from arm A's CTC alignment, which favours arm A by an unknown amount.
- The encoders attend over the whole trial (no context limit), so at layers ≥ 1 a frame can carry its neighbours' phonemes by attention; only `input` and `layer_0` (read-in of the 100 ms patch, ±40 ms smoothing) are local. I3 at layers ≥ 1 measures neighbour information at the frame, not articulatory coarticulation.
- I1 uses labels only, so it can't separate articulation from phoneme identity.
- The last phoneme of a sentence carries long CTC-aligned stretches (~14 interior frames per trial); they enter `prev` but not `next`/`next+1`, so the asymmetry is computed on frames that have both.
- Anticipation vs label timing: the alignment's labels may lag the neural activity (the earlier LDA lag scan peaked at lags 0–1 frames), and only one boundary frame is excluded, so part of the `next` information in local representations (`input`, `layer_0`) can be timing, not anticipatory coarticulation.
- The bigram baselines differ by direction because frames weight phonemes by duration (over the class prior: previous 0.41, next 1.26, next+1 0.51 bits), so gains for different targets start from different remaining entropy.
- A random projection of the input (the `random` encoder) already lowers I1 r by ~0.03; differences from the input of that size need not reflect training.
- Probe fitting: L2 on a strong-to-weak path (100 … 1e-5) chosen on 20% of the training fold's trials, stopped after two steps worse than the best by > 1e-4 nats; the bigram baseline searches the whole grid. The full model is warm-started from the baseline fit on the inner-train trials only. Best layers are chosen on the same data (descriptive).
