# Check 0a: Wairagkar T15 trials vs Brain-to-Text '25 (2026-11-04)

Scope: docs/MECH_INTERP.md §3 and §6, check 0a. Data checks only, no rule. Script: `ops/mechinterp/wairagkar_overlap.py`.
Machine-readable results: `wairagkar_overlap.json` (counts, sessions, target format, time base) and
`wairagkar_overlap_trials.csv` (one row per overlapping trial). Metadata dumps, the match file and the full-trial
check are in `_wairagkar_work/`; they're scratch, can be regenerated, and shouldn't be committed.

## Answer

**Yes. 5,617 of Wairagkar's 8,489 trials are the same recordings as B2T '25 trials.** They span 25 shared sessions,
2023-08-11 to 2023-12-29, and 25.3 h of go period.

| B2T split (BIT's) | Overlapping | Of | Share |
|---|---|---|---|
| train | 4,100 | 8,072 | 51% |
| BIT-val | 378 | 713 | 53% |
| BIT-test | 379 | 713 | 53% |
| official test (holdout, unused) | 760 | 1,450 | 52% |

- **Every overlapping trial is confirmed by neural data, not by text alone.** For 4,857 pairs, the date and the
  sentence agree and the neural data match. The other 760 were found from the neural data alone; all of them are
  official-test trials, which have no labels.
- **The targets fit B2T's time base exactly.** They come at 10 ms, one frame per Wairagkar neural bin, so each B2T
  20-ms bin holds 2 frames and each BIT 100-ms patch holds 10. Neither side needs resampling.
- **Each trial needs its own offset.** A B2T trial usually starts about 1.01 s before the Wairagkar trial: the go
  cue, which is where Wairagkar's trials begin. The first trial of a block starts at the go cue instead. The offset
  for each trial is in the CSV.

## 1. Where the data are

- **Wairagkar:** on GPU host 1, in another project's container, at
  `<wairagkar>/data/raw/wairagkar/t15_neural_data/`. It holds 37 session folders
  (`t15_day025` … `t15_day195`), the readme and `test_idx.mat`. Everything was read only.
- **B2T '25:** on GPU host 1, in BIT's container, at
  `/workspace/KunzDecoder/data/raw/brandman_2024_text/hdf5_data_final/`. That's 45 sessions with
  `data_{train,val,test}.hdf5`, and the same tree is in the Mac zip. Also read only.
- **What ran where:** the host steps were metadata and fingerprint dumps, piped through `docker exec … python -I -`
  to stdout, so nothing was written on the host. Matching ran on the Mac. The PC wasn't needed.

## 2. Wairagkar data structure

- **Sessions and trials:** 37 sessions, 8,489 trials. Days 25–195 after implant. No calendar dates appear anywhere
  in the release.
- **Per-trial text:** the cue sentence (`cues`, with case and punctuation) and `trial_description`.
  - The overlapping trials are "Training data" (5,228), "Training data (50-word vocab)" (279, all on day025) and
    "Evaluation trial (preliminary)" (110, day110).
  - The later evaluation types (free response, mimed, spelling) are all in January 2024 sessions, which B2T doesn't
    contain.
- **Neural features:** `spikepow_trials` and `threshcross_trials`, each (T, 256) float32 per trial.
  - Bins are 10 ms.
  - The arrays are ordered v6v, M1, 55b, d6v, the same array order as B2T (`configs/eval_ablations.yaml`).
  - Processing: log, then a rolling 10-s z-score, then causal sigmoid smoothing. The data show 150 ms of smoothing
    (the readme says 1.5 s; this was established in the Wairagkar project, D-023).
  - Each trial is the go period only.
- **Speech timings** (`*_speech_indices.mat`):
  - `word_indices` / `syl_indices`: per trial, (n, 2) [onset, offset) pairs at 100 Hz, 0-based from the trial's
    first bin.
  - For all 5,617 overlapping trials, the word count equals the number of words in the cue.
  - First word onset after go: median 1.61 s (p5 0.83, p95 4.59).
  - How the timings were made: from the microphone on day025 only. In later sessions they were inferred from the
    brain-to-voice decoder's synthesized output (readme).
- **Targets** (`*_target_speech_feats.mat`):
  - `target_speech_feats_word` and `_syl`: per trial, (T, 20) float32, with T equal to the neural length. So there's
    one frame per 10-ms neural bin.
  - The features are raw LPCNet features, not min-max scaled: 18 Bark cepstral coefficients, pitch period and pitch
    correlation. Silence has c0 ≈ −12.5; pitch holds its last value through pauses.
  - The speech is synthetic: TTS of the cue (macOS, per the paper as recorded in the Wairagkar project's notes),
    time-warped to the word or syllable timings.
  - They are not T15's acoustics and not a measurement of his articulation.

## 3. B2T '25 and BIT's splits

- **Totals:** 45 sessions (2023-08-11 to 2025-04-13), 10,948 trials. That's train 8,072, official val 1,426 and
  official test 1,450; the official test has no labels.
- **Features:** 512 per bin at 20 ms: 256 threshold crossings, then 256 spike-band power. They are z-scored using
  the preceding 20 trials.
- **How BIT assigns val and test** (`external/bit/data/brandman_2024_text/prepare_data.py`):
  - The official val trials are loaded with sessions sorted by date and trials in `h5py` key order.
  - They are permuted with `np.random.RandomState(42).permutation(1426)`.
  - The first 713 become BIT-val and the rest BIT-test.
- **Check:** this reproduction gives the 713 BIT-test references in exactly the order of
  `results/per_trial/B_ssl__B__real__brandman_2024_text_test__greedy__seed42.csv` (713 / 713).

## 4. Overlap

**Session dates.** Wairagkar's `dayNNN` = 2023-07-17 + NNN days.

- This came out of the text match: for each of the 25 days that has a B2T session on that date, that session is
  also the best text match, and the neural check confirms every pair.
- Days 67, 102, 104 and 137, and all of January 2024 (days 172–195), have no B2T session. That's 12 sessions and
  2,691 trials. B2T's 2023-10-08, 2023-11-19 and all of its 2024–2025 sessions have no Wairagkar session.
- The 50-word sentences repeat across days, so text alone can mislead. Text alone pairs day195 with B2T 2024-03-03
  (146 of 146 cues). Neurally, none of those pairs is the same trial: the best agreement for any unmatched
  Wairagkar trial is 0.685.

**How a pair was confirmed as the same trial.** The test compares which bins have threshold crossings.

- *Wairagkar side:* their causal kernel was inverted on the TX feature. That leaves two well separated levels per
  channel, count 0 and count ≥ 1, so each channel and 10-ms bin reads as zero or non-zero.
- *B2T side:* the z-scored counts sit on a lattice, and the lowest value is count 0, so each 20-ms bin reads as zero
  or non-zero too.
- *Score:* the share of (channel, 20-ms bin) cells where the two agree on zero vs non-zero. It's computed on the
  first 4.6 s, with the offset searched from −0.6 to +3 s.

| | Agreement |
|---|---|
| Matched pairs (5,617) | min 0.9887, 1st percentile 0.9988, median 1.0000 |
| Null: a different trial from the same day (827 pairs) | median 0.617, max 0.690 |
| Unmatched Wairagkar trials vs every unused same-day B2T trial | max 0.685 |
| Full-trial check, 49 pairs (2 per session; 25 train, 7 val, 6 test, 11 holdout) | ≥ 0.9996 at the matched offset; the next-best offset ≤ 0.706; the full scan finds the same offset in 49 / 49 |
| Same 49 pairs, spike-band power | median per-channel r 0.91–0.94 (log vs linear scale, so not 1) |

- No B2T trial is matched twice.
- Every labelled pair has the same normalised sentence (4,857 / 4,857).

**Per session** (Wairagkar day, inferred date, trials in each release, overlap by BIT split, and trials found only
in one release):

| Day | Date | W | B2T | Overlap | train | BIT-val | BIT-test | holdout | W only | B2T only |
|---|---|---|---|---|---|---|---|---|---|---|
| 025 | 2023-08-11 | 312 | 288 | 279 | 279 | 0 | 0 | 0 | 33 | 9 |
| 027 | 2023-08-13 | 406 | 418 | 405 | 335 | 14 | 21 | 35 | 1 | 13 |
| 032 | 2023-08-18 | 275 | 296 | 273 | 174 | 29 | 20 | 50 | 2 | 23 |
| 034 | 2023-08-20 | 224 | 375 | 223 | 175 | 12 | 12 | 24 | 1 | 152 |
| 039 | 2023-08-25 | 131 | 138 | 131 | 81 | 10 | 15 | 25 | 0 | 7 |
| 041 | 2023-08-27 | 194 | 200 | 194 | 146 | 9 | 15 | 24 | 0 | 6 |
| 046 | 2023-09-01 | 288 | 396 | 285 | 188 | 22 | 26 | 49 | 3 | 111 |
| 048 | 2023-09-03 | 293 | 391 | 291 | 272 | 4 | 5 | 10 | 2 | 100 |
| 069 | 2023-09-24 | 216 | 315 | 216 | 169 | 14 | 9 | 24 | 0 | 99 |
| 074 | 2023-09-29 | 210 | 250 | 209 | 120 | 29 | 16 | 44 | 1 | 41 |
| 076 | 2023-10-01 | 248 | 307 | 247 | 201 | 16 | 6 | 24 | 1 | 60 |
| 081 | 2023-10-06 | 185 | 247 | 184 | 113 | 14 | 21 | 36 | 1 | 63 |
| 088 | 2023-10-13 | 200 | 244 | 200 | 153 | 12 | 11 | 24 | 0 | 44 |
| 090 | 2023-10-15 | 221 | 328 | 220 | 141 | 15 | 25 | 39 | 1 | 108 |
| 095 | 2023-10-20 | 115 | 116 | 113 | 95 | 6 | 3 | 9 | 2 | 3 |
| 097 | 2023-10-22 | 215 | 202 | 184 | 117 | 18 | 15 | 34 | 31 | 18 |
| 109 | 2023-11-03 | 248 | 249 | 247 | 148 | 31 | 19 | 49 | 1 | 2 |
| 110 | 2023-11-04 | 110 | 110 | 110 | 80 | 8 | 7 | 15 | 0 | 0 |
| 123 | 2023-11-17 | 149 | 150 | 149 | 100 | 8 | 17 | 24 | 0 | 1 |
| 132 | 2023-11-26 | 285 | 287 | 282 | 194 | 21 | 22 | 45 | 3 | 5 |
| 139 | 2023-12-03 | 292 | 296 | 290 | 225 | 14 | 20 | 31 | 2 | 6 |
| 144 | 2023-12-08 | 243 | 298 | 243 | 146 | 28 | 21 | 48 | 0 | 55 |
| 146 | 2023-12-10 | 233 | 181 | 171 | 122 | 11 | 13 | 25 | 62 | 10 |
| 153 | 2023-12-17 | 176 | 195 | 176 | 129 | 12 | 13 | 22 | 0 | 19 |
| 165 | 2023-12-29 | 329 | 298 | 295 | 197 | 21 | 27 | 50 | 34 | 3 |
| **25 sessions** | | 5,798 | 6,575 | **5,617** | 4,100 | 378 | 379 | 760 | 181 | 958 |

- **B2T-only trials** are mostly whole blocks that Wairagkar didn't release. Examples: 2023-08-20 blocks 5–7, and
  2023-09-01 blocks 5–6.
- **Wairagkar-only trials** (181 in shared sessions) have no same-recording partner in B2T.
- **Wairagkar's own benchmarks:** none of the 90 listener-benchmark trials (`random_test_idx`, all in January 2024)
  is in B2T. 15 of the 38 video-example trials are: they're on day110, all in B2T train.

## 5. Putting the targets on B2T's and BIT's time base

Let `off` = `b2t_start_before_w_10ms` in the CSV: the number of 10-ms bins by which the B2T trial starts before the
Wairagkar trial.

- **The mapping:**
  - B2T 20-ms bin *j* holds Wairagkar frames `2j − off` and `2j − off + 1`.
  - BIT patch *p* (5 B2T bins, starting at bin 0; a trial has ceil(T/5) patches) holds frames
    `10p − off … 10p − off + 9`.
  - This is exact, because the 10-ms grid nests in the 20-ms grid.
  - Because `off mod 10` varies, a patch's phase relative to the go cue differs by up to 20 ms between trials.
- **`off` in practice:**
  - It's 99–102 (0.99–1.02 s) for 98.6% of trials that aren't the first in their block, with median 101.
  - The first trial of a block has `off` 0–3 for 126 of 129 trials.
  - One block (2023-08-18, block 7) sits at 1.19–1.21 s for 49 of its 50 trials.
  - 33 trials lie elsewhere, from 0.07 to 2.02 s; 20 of them fall within 0.94–1.09 s.
  - Use the per-trial value; don't assume a constant.
- **What B2T adds:**
  - It usually includes about 1 s before go. That's the end of the delay period (cue on screen), which has no
    target.
  - It runs on for a median 0.1 s after Wairagkar's trial end.
- **Trimming:**
  - 197 B2T trials end before the Wairagkar trial does, by up to 1.66 s.
  - In none of them does a word's offset fall past the B2T end. So every target frame inside a word lands inside
    the B2T trial; only trailing silence frames can fall past the end.

## Caveats for I2 (articulation)

- **The targets don't measure T15.** They are TTS speech warped to timings, so within-word acoustic detail comes
  from the TTS voice, not from him.
- **On every day after day025, the timings come from a brain-to-voice decoder run on these same neural data.**
  That makes the target timing partly neural-derived, which is circular for any probe of neural features against
  targets.
  - Day025's 279 trials (50-word vocabulary, all BIT train) are the only ones with microphone timings.
- **No overlap trial is a held-out test for Wairagkar's own decoders.** That only matters if their decoders are used
  to make anything.
- **One thing isn't covered:** Wairagkar trials from days without a B2T session were not compared neurally with
  B2T's unlabelled official-test trials of other days. The dates rule those out unless B2T mislabels sessions.
