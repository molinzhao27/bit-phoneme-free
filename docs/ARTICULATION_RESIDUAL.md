# Articulation residual

**Tier 2: the phoneme-erasure arm, as practice for decoding a signal without an articulation code (DESIGN.md §0).**
Code: `src/bit_experiments/articulation_residual.py`, `scripts/articulation_residual.py`,
`configs/articulation_residual.yaml`, tests in `tests/test_articulation_residual.py`.

The rule in §3 was fixed before the check ran.

## 1. The question

Phonemes spell the sentence: apart from homophones (to / two / too), the phoneme sequence fixes the words. So a signal
with no phoneme information has no sentence information, and any decoder above chance on "erased" data still reads
phonemes somewhere. That's why sentence-level sound survived LEACE (LINGUISTIC_CLASSIFIERS.md §6) along with most of
the BERT score.

What can be removed is the time-locked articulation code: what the phonemes being produced in the last or next second
predict about the signal right now. The check asks two things:

1. After removing it from the input, can fresh phoneme readers still read the phoneme of each 100 ms patch?
2. Is anything sentence-level left to decode?

This works on the input, not on an encoder's features. LEACE (RETRAINING_ABLATIONS.md) was applied after a frozen
encoder that had learned from the full signal. Here the whole pipeline would train on the residual, like a patient
whose signal never had the code.

## 2. Method

- **Labels:** the phoneme_frames cache (`prepare_ablations.py labels`): one label per 5-bin patch (100 ms), from CTC
  forced alignment of the true transcript with arm A's model. 40 classes (39 phonemes + SIL), plus unlabelled before
  the first and after the last label.
- **Encoding model:** for every 20 ms bin and each of the 512 features, a Gaussian mean and variance predicted from
  the labels of the patches within ±10 (±1 s), plus the trial's session. Dilated convolutions over the patches, so the
  window is exact; a test checks that a label 11 patches away changes nothing and one 10 away does.
- **Residual:** (x − mean) / sd. If the model is right, each feature's mean and variance no longer depend on the
  phonemes within ±1 s, whatever reads them. The variance step matters for spike data, whose noise grows with the
  firing rate. On a planted signal, a nonlinear reader still reads the phonemes from a mean-only residual.
- **Cross-fitting:** train trials are split into 3 folds by sentence. A train trial's residual comes from the model fit
  without its fold; val and test use the mean of the three models. Without this, train residuals would be cleaner than
  test ones, readers trained on them would learn nothing, and the check would pass falsely.
- **Readers:** a linear reader and a conv reader (5 dilated layers), each seeing the bins within ±500 ms of a patch's
  centre. Both are inside the model's ±1 s window. They are fit on train, stopped early on val, and scored on test
  sentences absent from train: accuracy against the majority-class rate, and bits per patch, with trial-bootstrap CIs.
- **Rounds:** if the readers still beat chance, the next round's model also gets cross-fitted conv-reader posteriors
  (±1 s) as predictors, so it removes what a reader finds in the residual. At most 3 rounds.
- **Sentence level:** LINGUISTIC_CLASSIFIERS.md's pooled classifiers on 10-segment means of the bins: matched AUC, same
  block and ±1 word, length and duration regressed out. "Words readable" is the mean plain AUC over the 30 random word
  groups, with a block-bootstrap CI. Sound labels (holds phoneme X) and grammar labels are reported as context.

## 3. Rule, fixed before any result

- **Sensitivity:** on the input, each reader must beat the majority rate by at least 10 pp. Otherwise it's too weak
  for "at chance" to mean anything: a reader that never learned passes for free. (The first version asked this of the
  conv reader only. The smoke run, 1,500 trials and 2 epochs, showed an untrained linear reader below chance on the
  input, so the check now covers both. The change was made before any full-data result, and it makes the rule
  stricter.)
- **At chance:** on a round's residual, both readers have accuracy ≤ majority + 2 pp and information ≤ 0.05 bits per
  patch. These are the adversarial eraser's gate values (RETRAINING_ABLATIONS.md §10). The rounds stop at the first
  residual that passes.
- **Words readable:** on that residual, the random word groups' mean plain AUC has a CI lower bound above 0.5.

| Outcome | Decision |
|---|---|
| Readers too weak on the input | The check failed; not a result |
| No round at chance after 3 | Time-locked phoneme information can't be removed this way: report it as a finding, like the adversarial eraser. No training |
| At chance, words readable | Train: build the input hook, then the AR pipeline on the residual on the GPU host after the B seeds (~9 h; B_ssl_s42 is its control), diffusion (~31 h) only if AR is informative |
| At chance, words not readable, but readable on the input | Nothing sentence-level survives outside the articulation code, at this classifier's sensitivity. No training |
| At chance, words not readable on the input either | This classifier can't decide; bring it to the user, with the AR run (~9 h) as the test |

Thresholds aren't loosened after the fact.

## 4. Limits

- **Label timing** comes from arm A's alignment at 100 ms resolution. Timing errors leave phoneme information in the
  residual; the readers measure how much.
- **Only per-feature mean and variance are modelled.** Correlations between features can still depend on the phonemes.
  The readers would find that, since they see all features at once.
- **Word-locked signal goes too.** Phonemes within ±1 s identify the word being said, so anything time-locked to
  producing a word is predictable from them, including any meaning signal locked to the word. What's left is slower or
  longer-range signal.
- **Frame by frame, not sentence by sentence.** Readers are judged per patch on new sentences. A reader of whole
  sentences would always find phonemes while any words are readable (§1).
- **Copy task:** movement and sentence are locked together. One seed for every model.

## 5. Commands

```bash
python -m pytest tests/test_articulation_residual.py                     # CPU, ~10 s
<bit env>/python scripts/articulation_residual.py --limit 1500 --max-epochs 2 --out results/articulation_residual_smoke
<bit env>/python scripts/articulation_residual.py                        # GPU, the full check
```

Outputs: `results/articulation_residual/{check.json, CHECK.md, round_<k>.json, classifiers.json}`, the fold models in
`models/`, and on a `train` decision the residual in `data/processed/articulation_residual/<config sha12>/`.

## 6. Result

**By the rule: not erased, so no training.** One GPU job, 11 min. Scored on the 632 test sentences absent from train;
every val and test trial is in a session that train covers. Reports: `results/articulation_residual/`.

| signal | variance removed (test) | linear reader: accuracy / majority, bits | conv reader | words readable | sound labels, plain (median) | sound share kept (median) |
|---|---|---|---|---|---|---|
| input | – | 52.6% / 41.0%, 0.90 | 71.7%, 2.45 | 0.620 [0.604, 0.637] | 0.605 | – |
| round 1 | 6.2% (TX 2.7, SBP 9.6) | 33.9%, −0.38 | 48.3%, 0.98 | 0.586 [0.567, 0.606] | 0.536 | 0.34 |
| round 2 | +1.3% | 30.8%, −0.60 | 43.4%, 0.59 | 0.582 [0.565, 0.599] | 0.514 | 0.10 |
| round 3 | +0.6% | 30.8%, −0.67 | 40.3%, 0.067 [0.049, 0.084] | 0.566 [0.546, 0.585] | 0.503 | 0.07 |

- **Sensitivity passed:** on the input, the readers beat the majority rate by 11.6 pp (linear) and 30.7 pp (conv).
- **A narrow miss, like the adversarial eraser's.** After round 3 the conv reader's accuracy is below the majority rate,
  but it still gets 0.067 bits per patch [0.049, 0.084], against the 0.05 allowed. That's 97% of the conv reader's
  2.45 bits gone, not all. The linear reader had no information from round 1 on: its negative bits mean it does worse
  than the class prior. The threshold isn't loosened.
- **Words outlast sentence-level sound.** Sound labels fell almost to chance (median share kept 0.07, against
  0.91–1.00 after LEACE), while the random word groups stayed readable (0.566, CI above 0.5). The grammar labels stayed
  readable too (plain: question 0.680, negation 0.657, past vs present 0.647). No eraser so far had separated the two.
  But these readouts are plain, not "beyond words", and the phonemes aren't fully gone, so this isn't a result.
- **Rounds 2–3 weren't cleanly cross-fitted.** Variance removed on train trials was negative there (−0.3%, −1.1%),
  against +1.3% and +0.6% on val and test, so train residuals came out slightly noisier than test ones. The likely
  cause: a train trial's reader posteriors come from one fold reader, val and test from the mean of three, so the
  encoding models see differently distributed inputs. A reader trained on train residuals then transfers less well to
  test, so 0.067 bits is more likely an underestimate. Round 1 (labels only) is clean: 6.0% on train, 6.2% on test.
- **Most of the input isn't predicted by the phonemes:** 6.2% of the variance in round 1 (SBP 9.6%, threshold crossings
  2.7%), about 8% over the three rounds. The rest is noise and slower signal.

The fold models are kept with the run's outputs on the GPU host (74 MB). The residual itself wasn't saved, since the
decision isn't `train`.

**Decision (2026-11-02): the phoneme-eraser line stops here.** Three approaches shrank phoneme information without
removing it: LEACE on the encoder's features, the adversarial eraser, and this residual on the input. No decoder is
trained on the residual.
