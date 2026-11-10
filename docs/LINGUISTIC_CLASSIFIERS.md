# Small classifiers for linguistic levels

**Tier 2: probes, phonetic vs semantic content (DESIGN.md §0).** The foils found no level above word form: the
synonym vs antonym contrast is never above zero, before or after phoneme erasure. But foils show what a decoder uses,
not everything in the signal. These classifiers ask the signal directly, without an LLM's prior, and pick the target of
the linguistic arm.

The rule in §3 was fixed before any classifier saw neural data.

## 1. The question

Which linguistic levels can be read from frozen encoders, beyond word identity and sound, and do they survive
phoneme erasure?

The trap is that every label here is a function of the words, and in a copy task the words are spoken. A classifier for
"past tense" can pass by reading the words "was" and "were". So each label gets two readouts.

- **Plain:** fit on train trials, score test trials. Says the level can be read, by any route.
- **Leave-words-out:** split the label's marker words into two folds, fit on one and score the other. A classifier
  that knows only word identity, or a word's sounds, has nothing to carry to words it never saw. If the classifier
  generalises to new words of the same category, the level has a code of its own.

## 2. Design

**Labels** (`configs/linguistic_classifiers.yaml`, rules on the transcript; T15's text has no punctuation or capitals):

| Level | Labels | Note |
|---|---|---|
| Grammar | negation; question vs statement; past vs present | Ambiguous openings ("when i was young") are left out |
| Meaning | kin, time, place, media, money and work, motion, speech acts, cognition, body state, praise | A sentence holding a listed word vs one holding none |
| Sentiment | positive vs negative words | Left out if both appear or a negator does |
| Sound (positive control) | holds phoneme X, for the 6 phonemes nearest a 25% sentence rate | Should generalise to new words, and fall after erasure |
| Pseudo-category (the null) | 30 random groups of 15 content words | Readable as words, with nothing to generalise |

**Representations:** `ssl` (never saw a word), arm A's encoder (phoneme-trained), `C_stage1` (trained only on the
sentence embedding), C AR, and both B encoders with their LEACE-erased features.

**Classifier:** BIT's 10-segment pooling, block-centred, length and duration regressed out, 256 whitened train PCs, a
class-balanced ridge in closed form. L2 by matched AUC on val.

**Score:** matched AUC on test sentences absent from training. A positive and a negative trial are compared only inside
one recording block and within one word of each other. T15's blocks each hold one corpus, so a corpus difference can't
pass for a linguistic one. CIs are a block bootstrap (67 blocks), with the same resamples for every representation.

A label needs at least 25 test trials per class and 50 matched pairs; below that it's reported as too small.

## 3. Rule, fixed before any neural result

Sensitivity first. The median sound-level plain AUC on arm A's encoder must be at least 0.70, or the classifier is too
weak to read as a null: add a temporal head before reading anything else.

Leave-words-out is read against the pseudo-categories, not against 0.5. A held-out word is new to the classifier while
the negatives' words aren't, so even a pure word code scores above 0.5, and with few words one group can land far from
another by chance (0.47–0.82 on a synthetic word code). Both were found on synthetic data, before any neural data, and
are why the null is a distribution of 30 groups.

Per label, on both B encoders:

- **Present:** the plain AUC's CI lower bound is above 0.5 on the control encoder.
- **Beyond words:** the leave-words-out CI lower bound is above the pseudo-categories' 95th percentile for that
  representation.
- **Survives:** beyond words on the erased encoder.

Requiring both encoders is the correction for testing many labels.

| Outcome | Decision |
|---|---|
| A meaning or sentiment label survives | Meaning target (per-word or sentence vectors, as scoped) |
| Only grammar labels survive | Grammar target |
| Nothing survives | No linguistic level beyond words in these encoders. Run a ~1 h end-to-end check before dropping the arm, training the SSL encoder on the best label directly, because these encoders were shaped by word loss and may have discarded it |

Share kept after erasure is reported against the sound labels' share, as context rather than a gate: a level that falls
as much as sound does may ride on the same code.

## 4. Limits

- Copy task: movement and sentence are locked together, so a pass means a code that generalises across words, not one
  that is proven non-motor. A question's prosody, for example, is motor.
- A category's words may share sounds by chance. The pseudo-categories give the size of that effect.
- Power is limited: 25–60 positive test trials for most categories, and within-block matching spends more. A null is
  "not found at this size".
- LEACE removes 42–46% of the features' variance, not only phonemes (see the eraser caveat in RETRAINING_ABLATIONS.md).

## 5. Commands

```bash
python -m pytest tests/test_linguistic.py                                 # CPU, seconds
<bit env>/python scripts/linguistic_classifiers.py --limit 16 --out results/linguistic_smoke
<bit env>/python scripts/linguistic_classifiers.py                        # all sources
python scripts/linguistic_classifiers.py --report                         # SUMMARY.md, summary.json
```

Outputs: `results/linguistic/<source>__<rep>.json`, `labels.json`, `summary.json`, `SUMMARY.md`. Pooled features stay in
`data/processed/linguistic_features/`, so a rerun skips the encoder.

## 6. Result

**By the rule: grammar, on `question` alone. That pass doesn't hold up: read it as "no level shown beyond words".**

Test sentences unseen in training, matched AUC, one seed per encoder. The classifier passed its sensitivity check (median
sound-level AUC on arm A's encoder 0.89).

| Label | Plain, control (AR / diffusion) | Plain, erased | Leave-words-out, erased | Null (95th pct) | Transcript-only, leave-words-out |
|---|---|---|---|---|---|
| question | 0.893 / 0.910 | 0.848 / 0.876 | 0.747 [0.638, 0.843] / 0.815 [0.722, 0.884] | 0.600 / 0.594 | 0.775 |
| negation | 0.727 / 0.730 | 0.672 / 0.721 | 0.639 [0.537, 0.735] / 0.636 [0.531, 0.740] | 0.600 / 0.594 | 0.785 |
| past vs present | 0.784 / 0.828 | 0.794 / 0.814 | 0.561 [0.442, 0.667] / 0.622 [0.500, 0.750] | 0.600 / 0.594 | 0.390 |

- **Control added after the rule's readout.** Leave-words-out holds out a label's markers, not the words that travel
  with them ("you" in questions, "do" in second position). A ridge on the transcript's words alone, no neural data, on the
  same folds, scores 0.775 on `question`, inside both erased encoders' CIs. It also matches or beats the neural score on
  most meaning categories (`results/linguistic/text_only_control.json`). The random groups don't have this context
  (median 0.46), so they understate the null for real labels.
- **Meaning:** nothing passes. Plain AUCs on the B encoders are 0.43–0.73 and no better than random word groups.
  Cognition and speech acts pass on the AR encoder only, and the transcript-only model explains both (0.847, 0.707).
- **Past vs present** is the one label the transcript can't explain (words 0.39, phonemes 0.50), against 0.63 on both
  control encoders. Its CIs reach the null and it has only 82 pairs, so it's a lead, not a pass.
- **Erasure doesn't remove sentence-level sound.** Sound labels were expected to fall and didn't: the median share of
  AUC above chance kept is 0.91 (AR) and 1.00 (diffusion), and on new words the mean leave-words-out AUC goes 0.63 → 0.61
  and 0.61 → 0.59. The eraser takes the frame-level linear probe to chance, but a sentence's sounds stay about as
  readable, so a label surviving erasure can't count as evidence it's beyond phonemes.
- **Too small to test:** sentiment (12 matched pairs) and body state (8 positive trials).
- **Unexplained, single-encoder:** cognition rises after erasure on the AR encoder (0.700 → 0.831, change [+0.048,
  +0.216]), and media on the diffusion encoder (0.429 → 0.553). Both control values are low or noisy, and neither repeats
  on the other encoder.

These encoders were shaped by word loss, so a null here is about them, not the signal. Both the rule's literal outcome and
its "nothing survives" branch lead to the same next test: an encoder trained from SSL on grammar labels alone.

## 7. Grammar-trained encoder

**Why:** §6's encoders were shaped by word loss, so a null there is about them. This trains an encoder from the same SSL
start as arm B on grammar labels alone (question, past vs present, negation), with no word or phoneme loss. Code:
`scripts/train_grammar_encoder.py`, `src/bit_experiments/grammar_encoder.py`, `configs/grammar_encoder.yaml`.

**Runs:** three, one seed each. `all` sees every label. `fold0` and `fold1` use §2's folds: a trial gives no supervision
for a label if its markers are in the held-out fold, and are scored on that fold's test trials. The head is an attention
pool per label over the encoder's tokens, and its score goes through the same matched AUC, with length and duration
regressed out (fitted on val).

**Rule, fixed before training:**

- **Training check:** the `all` run's val AUC for `question` must reach 0.75. Below that the run failed, and it isn't a
  null.
- **Pass, per label:** the leave-words-out CI lower bound on test, folds pooled, must beat the largest of 0.60 (§6's
  random-group null) and both transcript-only scores on that label's folds. So question needs > 0.775, negation > 0.785,
  past vs present > 0.60.

| Outcome | Decision |
|---|---|
| A label passes | Grammar target: bring a plan and cost for the arm, starting with this label and its eraser test |
| None passes | No grammar code shown beyond words on T15's copy task. Stop the linguistic target here |

Reported as context, not gates: the difference from the frozen B encoders on the same pairs, and how much sound and
meaning the grammar encoder holds (§6's classifiers on the `all` run).

**Limits:** this is a small head and one seed per run, and `question` and negation have to clear a high bar, because
perfect word reading already gets 0.78 on them. The loss isn't block-matched, so training can lean on corpus differences
between blocks that the matched test then ignores, which can only hurt the score.

**Result: stop the linguistic target.** The training check passed (`question` val AUC 0.958, plain), and no label cleared
its bar. Test, unseen sentences, one seed per run, 6–10 min per run:

| Label | Plain, test | New words [95% CI] | Pairs | Bar | Frozen B encoders, new words | Passed |
|---|---|---|---|---|---|---|
| question | 0.888 | 0.792 [0.691, 0.871] | 178 | 0.775 | 0.80 / 0.82 | No |
| negation | 0.868 | 0.797 [0.718, 0.868] | 330 | 0.785 | 0.66 / 0.63 | No |
| past vs present | 0.819 | 0.451 [0.341, 0.563] | 82 | 0.600 | 0.63 / 0.63 | No |

- **Question and negation tie the transcript-only model.** Both sit on their bars, so the test can't separate a grammar
  code from word context. That's not shown, rather than shown absent. Negation does generalise better than on the
  word-trained encoders (+0.05 to +0.26 across the four frozen representations).
- **§6's lead doesn't repeat.** Trained on tense directly, the encoder reads it well on verbs it saw (0.82) and at chance
  on new verbs, below the frozen encoders' 0.63 (CIs exclude 0 on three of the four).
- **Context:** this encoder holds less sound than the word-trained ones (median sound label 0.59 vs 0.67 / 0.66; SSL
  0.62) and less word-group information (0.61 vs 0.67 / 0.68), while reading the trained labels as well as arm A's
  encoder does (0.88). So a phoneme-free, word-free target can be learned, but on this data it behaves like reading the
  words it was trained on.
