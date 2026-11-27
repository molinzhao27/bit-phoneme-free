# Mouth map: is phoneme geometry laid out like the vocal tract?

Side check (user, 2026-11-15), Mac CPU, BIT-val features already on disk. Not a design tier of its own; it extends
`docs/MECH_INTERP.md` Part I (I1), which already found that phoneme RDMs correlate with an articulatory-feature RDM
(input r 0.50; B / C 0.25–0.30 with consonant order sharpening).

## 1. Question

I1 used one pooled distance. The question here is the "body map" one: do phoneme centroids sit along *named
articulatory axes*, so that a phoneme left out of the fit lands where the mouth says it should?

- Vowels: tongue height (0 close .. 6 open) and backness (0 front .. 4 back), from `mechinterp_part1.VOWELS`
  (diphthongs by their onset, as there). 15 vowels.
- Consonants: place of constriction along the tract, lips to glottis: bilabial 0, labiodental 1, dental 2,
  alveolar 3, postalveolar 4, palatal 5, velar 6, glottal 7. W (labial-velar, two places) is left out. 23 consonants.

## 2. Rules (fixed before any result was read)

- **Data:** val frames with a phoneme label (SIL and unlabelled out), labels from arm A's alignment
  (`labels_val.npz`). Features z-scored per column.
- **Representations:** `input` (all arrays), the four arrays of `input` on their own (v6v, d6v, 55b, a4; both
  feature types), `final` of B_ssl_s42, B_ssl_aero-1-audio-diffusion_s42, A_ssl_s42, ssl, random.
- **Statistic, per class set (vowels, consonants) and axis:** trials are split in two halves (seed 0). Phoneme
  centroids are computed in each half and centred within the class set. The top 4 principal axes of one half's
  centroids are applied to the other half's centroids. On those 4 coordinates, leave-one-phoneme-out least squares
  (with intercept) predicts the articulatory coordinate; r = Pearson correlation of held-out predictions with the
  truth, averaged over the two directions (A→B, B→A).
- **Null:** the coordinate values are permuted among the phonemes of the class set (2,000 permutations, seed 1), the
  whole leave-one-out procedure repeated; one-sided p = (1 + #null ≥ r) / 2,001.
- **Primary tests:** 3 axes (height, backness, place) × 3 representations (`input`, B AR, B diffusion) = 9,
  Holm-corrected.
- **Reading:** an axis is "laid out in" a representation if Holm p < 0.05 and r ≥ 0.5. "A mouth map emerges without
  phoneme labels" needs at least two of the three axes in both B encoders. Everything else (per-array rows, arm A,
  ssl, random, the lag sweep, a log-frequency-only baseline) is descriptive.
- **Lag sweep (descriptive, `input` only):** labels shifted by −300 .. +300 ms in 100 ms steps, since arm A's
  onsets lead the microphone on day 25.

## 3. What this can't show

- Labels only: it tests whether *phoneme* geometry is mouth-shaped, not whether continuous articulator position is
  coded (no kinematics or audio for T15).
- Articulatory and acoustic (formant) vowel spaces are nearly the same space, so a pass doesn't say motor rather
  than auditory.
- It is geometry in activity space, not a map across the cortex.
- English back vowels are the rounded ones, so the backness axis may be lip rounding.
- Willett et al. 2023 showed the same kind of structure for T12 (neural phoneme similarity vs articulator
  similarity; a vowel plane). What's new here is T15 and the encoders trained without phoneme labels.

## 4. Results

Run 2026-11-15, Mac CPU, 6 s: `scripts/mouth_map.py` → `results/mouth_map/{mouth_map.json,mouth_map.md,mouth_map.png}`.

**By the rule: a mouth map emerges without phoneme labels.** All 9 primary tests pass (Holm p ≤ 0.044, r ≥ 0.53).
The rule never required beating the input, and the input passes too, so read it as: the layout is real, is
already in the cortex's activity, and label-free training keeps it.

| Representation | Height r | Backness r | Place r |
|---|---|---|---|
| input (all arrays) | +0.77 | +0.53 | +0.55 |
| B AR s42 | +0.84 | +0.77 | +0.61 |
| B diffusion s42 | +0.87 | +0.53 | +0.64 |
| *descriptive:* input, v6v only | +0.82 | +0.80 | +0.30 |
| input, a4 only | +0.57 | +0.63 | +0.48 |
| input, 55b only | −0.14 | −0.01 | +0.13 |
| input, d6v only | +0.52 | +0.58 | +0.59 |
| A AR s42 (phoneme-trained) | +0.61 | +0.07 | −0.41 |
| ssl | +0.87 | +0.66 | +0.40 |
| random encoder | +0.70 | +0.38 | +0.20 |

- **Weakest passes:** backness in `input` and in B diffusion (both Holm p 0.044, r 0.53). Height is the solid axis.
- **Frequency doesn't explain it:** log-frequency-only r is −0.49 / +0.21 / −0.10.
- **Mostly already in the input.** The raw arrays pass all three axes, and a random encoder keeps height (0.70),
  so "emergent" here means the label-free encoders *keep and modestly sharpen* a layout the cortex already has; the
  B − input differences have no CI and aren't claimed.
- **Per array (descriptive):** v6v holds the vowel plane best, d6v the consonant place axis (0.59), a4 some of both; 55b alone
  shows none, although it carries phoneme bits and moves word choice as much as v6v (B1a / B1b).
- **Arm A's top axes don't hold the map** (place −0.41). Post hoc: with 8 axes its vowel plane returns (0.76 / 0.78)
  but place stays low (0.19), so CTC training spends its leading directions on something other than place.
- **Lag sweep (`input`):** height and backness peak at 0 to +100 ms (0.83 / 0.56); place is best at −200 to −100 ms
  (0.62) and gone by +200 ms (lag l pairs a frame with the label l ms later, so positive = activity before the
  labelled time). Not interpreted (label timing is uncertain).

**Post hoc, not under the rule** (number of principal axes k = 2, 3, 4, 6, 8; more runs):

- With only 2 axes, vowel height is already there in every label-free encoder (B AR s42 / s43 0.89 / 0.92, B diff
  0.89 / 0.90, C AR 0.89) but not in the input (−0.11; it needs 4), the random encoder (0.16) or the SSL start (0.47). So Stage 2 training
  without phoneme labels moves tongue height into the top two directions of the vowel space. This is the nearest thing to the "PCA looks
  like the body" picture, and the one claim worth a pre-registered repeat.
- Seeds: B AR s43 fails place at k = 4 (0.30; 0.63 at k = 6); B diff s43 passes all three (0.87 / 0.73 / 0.51). So
  the place axis at k = 4 is seed-sensitive.

- Place without the lip sounds (bilabial and labiodental out, 18 consonants, k = 4): input 0.42 (p 0.037), ssl 0.36,
  random 0.45, B AR 0.69 / 0.55 (s42 / s43), B diffusion 0.65 / 0.58, C AR 0.60 (all p ≤ 0.015). So the place axis
  isn't only "lips vs tongue": the tongue places are ordered too, more clearly after label-free training. In the
  figure the velars still sit level with the alveolars, so it's an ordering, not an even ruler.
- An earlier version of the per-array rows had a4 and d6v swapped (fixed from `configs/eval_ablations.yaml`; the
  input's 2,560 columns are 5 bins × 512, checked by correlation).

## 5. Next, if wanted (not started)

- The real articulator test needs movements, not labels: T12's orofacial tuning task (Willett 2023 `tuningTasks`;
  the archive is on the Mac at `data/raw/willett_2023_text/tuningTasks.tar.gz`), fit axes on jaw / lip /
  tongue / larynx movements and test them on phonemes. T12 only; nothing equivalent is public for T15.
- A target geometry from an articulatory synthesiser (CHIMERA or Pink Trombone tract shapes per phoneme) instead of
  the hand-coded table.

