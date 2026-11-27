# Part-of-speech check on the cued sentences

Rules fixed 2026-11-12, before any decoder in this check was trained. Descriptive scripts only ran before this: the
frame dump and the tagger.

## 1. Why

A conference abstract from the lab that recorded T15 reports that part of speech (noun, verb, adjective, adverb,
proper noun) can be decoded from T15's speech motor cortex: 54.8% on conversational speech and 36.2% on cued sentences
(chance 20%), with an RNN on spike-band power from 2 s before to 0.5 s after word onset, after "estimated
phoneme-related neural encoding was regressed out", peaking about 1.5 s before the word. We have only the cued
sentences. The question here is what a part-of-speech decoder on that data can be explained by, using the controls this
project already built: what the preceding words predict, what the window's phoneme content predicts, and what a linear
phoneme regress-out leaves behind. This is not a replication: the conversational data, their word timing, their
tagger and their regress-out are not available to us.

## 2. Data

- Trials: train (8,072) and BIT-val (713) of Brain-to-Text '25. BIT-test is not used.
- Input: the raw 512 features (threshold crossings and spike-band power, as released: z-scored), averaged to 100 ms
  frames (`scripts/pos_check_frames.py`; order and frame counts checked against the frame-label cache).
- Word timing: arm A's forced alignment (frame-label cache f4c4b15b8510). A word's onset is its first aligned frame.
  This alignment is defined on the neural data and leads the microphone by about 0.5 s on the one day we could check.
- Tags: spaCy `en_core_web_sm` on the raw sentence (case and punctuation kept); a word's tag is the tag of its first
  non-punctuation token (`scripts/pos_check_tag.py`). Tokens: words tagged NOUN, VERB, ADJ, ADV or PROPN that have
  at least one aligned frame. Everything else (pronouns, auxiliaries, particles, contractions that start with one) is
  left out, as in the abstract's five classes.
- Folds: 5, grouped by normalized sentence text, so a repeated sentence is never in both train and test. A token is
  out-of-vocabulary in a fold if its word does not occur among that fold's training tokens (any tag).

## 3. Models

One network family, so that differences come from the inputs. Sequence inputs go through Linear(64), dropout 0.3 and
a GRU(128); context inputs through embeddings; the parts are concatenated and classified by a 128-unit layer.
Adam, learning rate 1e-3, weight decay 1e-4, batch 256, at most 15 epochs, the epoch chosen on 10% of the training
sentences held out inside the fold. One seed.

| name | input |
|---|---|
| `neural` | the 25 frames from 2 s before to 0.5 s after onset (zero-padded outside the trial) |
| `phon` | the same 25 frames as phoneme labels only (one-hot aligned phoneme, silence, unlabelled, outside) |
| `ctx` | the three preceding words and the word's position in the sentence; nothing about the word itself |
| `neural_pre` | frames from 2 s to 0.2 s before onset |
| `ctx+neural_pre` | both |
| `phon+neural` | both, full window |
| `resid` | the 25 frames after the linear regress-out of §4 |

Also reported: the majority class, and a logistic regression on the `ctx` features (to check the network isn't a weak
context model; the better of the two is "context").

## 4. Regress-out and leak check

In each fold, a ridge regression (training trials only) predicts every frame's 512 features from the one-hot phoneme
label at lags −200 to +200 ms; the residual replaces the input. Leak check on fold 0: the frame's phoneme (39 classes,
speech frames) is read from an 11-frame window of the input before and after the regress-out, by a linear probe and by
a small network, as bits gained over the training prior on held-out trials. To fit in memory the probes use a random
100,000 training frames and 40,000 held-out frames, the same frames before and after (set after a 150-trial plumbing
smoke, whose numbers are not results, and before any full run).

## 5. Time course

`neural` and `phon` retrained on 500 ms windows starting every 300 ms from 2.5 s before onset to 0.2 s after it.

## 6. Readings (fixed)

Accuracy over tokens; intervals from 2,000 bootstrap draws over sentences; a difference "holds" when its 95% interval
excludes 0. Each reading is given for all tokens and for out-of-vocabulary tokens.

- **R1, decodable:** `neural` − majority holds.
- **R2, beyond the window's phoneme content:** `phon+neural` − `phon` holds. If not: not shown. `neural` − `phon` is
  reported next to it.
- **R3, beyond the preceding words (planning):** `ctx+neural_pre` − `ctx` holds. If not: not shown.
- **R4, regress-out:** the share of phoneme bits the small network still reads after the regress-out. At 25% or more we
  say a linear regress-out leaves substantial phoneme information. `resid` − `neural` is reported.
- **R5, time course:** the `neural` and `phon` curves and their correlation across windows. Descriptive.
- **Ambiguous words** (word forms seen with two or more of the five tags, at least 10 tokens of each): `neural`,
  `ctx`, `ctx+neural_pre` and the per-word majority, on those tokens. Descriptive.

## 7. What each outcome would mean

- R2 or R3 failing means "not shown on cued sentences with these models", not "absent": a neural decoder is noisier
  than label-based ones, and the abstract's strong result is on conversational speech.
- R3 holding would be a real lead for information about an upcoming word beyond what the spoken context gives, and
  would support the abstract's reading.
- `neural` ≤ `phon` with R2 failing means a part-of-speech decoder on this window can be accounted for by which
  sounds were being produced in it.

## 8. Result (2026-11-12; Mac CPU, 15 min; `results/pos_check/report.{md,json}`, `token_predictions.npz`)

25,926 tokens in 8,785 trials (noun 8,828, verb 8,438, adverb 4,254, adjective 3,815, proper noun 591); 10.2% of
tokens are out-of-vocabulary in their fold. Accuracy, all tokens / out-of-vocabulary tokens:

| | all | out-of-vocabulary |
|---|---|---|
| majority class | 34.1 | 49.3 |
| `ctx` (three preceding words), network / logistic regression | 66.5 / 67.7 | 62.6 / 62.5 |
| `phon` (phoneme labels in the window) | 65.8 | 54.2 |
| `neural` | 57.9 | 48.4 |
| `neural_pre` | 53.2 | 47.7 |
| `ctx+neural_pre` | 67.1 | 60.2 |
| `phon+neural` | 68.0 | 54.3 |
| `resid` | 55.5 | 47.3 |

By the readings of §6:

- **R1 holds on all tokens** (+23.8 points [+23.0, +24.6]) **and not on out-of-vocabulary tokens** (−1.0 [−2.9, +1.2]):
  for words the decoder has not seen, it is at the majority rate.
- **R2 holds on all tokens, by +2.3 points [+1.7, +2.8], and not on out-of-vocabulary tokens** (+0.1 [−1.8, +2.0]).
  `neural` alone is 7.9 points below `phon`.
- **R3 holds on all tokens by the letter, +0.6 points [+0.1, +1.1], and reverses on out-of-vocabulary tokens**
  (−2.4 [−4.1, −0.7]). The gain is smaller than the gap between the two context models (1.2 points), and the logistic
  context model alone (67.7) is above `ctx+neural_pre` (67.1), so we do not treat it as a lead.
- **R4: a linear regress-out leaves substantial phoneme information.** The small network reads 3.08 bits before and
  3.01 after (97.7% kept; accuracy 61.8% → 59.5%); the linear probe 1.99 → 0.49 (24.8% kept). Part-of-speech accuracy
  falls by 2.4 points (57.9 → 55.5).
- **R5:** the neural curve rises steadily towards onset (44.8% at −2.5 s to 51.7% at −0.1 s), with no early peak. The
  phoneme-label curve peaks at −1.6 s (52.4%) and dips at −0.7 s (36.3%); correlation of the two 0.13.
- **Ambiguous word forms** (22 words, 1,744 tokens): per-word majority 63.3, `ctx` 56.7, `neural` 42.9;
  `ctx+neural_pre` − `ctx` −1.3 [−3.5, +0.9].

Reading. On cued sentences a part-of-speech decoder reaches 58% (chance 20%, majority 34%), the size of effect the
abstract reports, and here that is accounted for by which words and sounds are in the window: the three preceding
words alone give 67%, the window's phoneme labels 66%, and on words the decoder has not seen it does no better than
guessing the commonest class. What neural data adds to either is 2 points or less, only on words seen in training.
Removing phonemes by linear regression changes little because almost all of the phoneme information is still there for
a nonlinear decoder. None of this tests conversational speech, where the abstract's main result is, and the limits of
§7 apply: one seed, our alignment and tagger, and a neural decoder that is noisier than the label-based ones.
