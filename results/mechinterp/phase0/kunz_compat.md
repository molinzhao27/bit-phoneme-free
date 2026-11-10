# Check 0d: Kunz T15 behaviour files as input to our NDT encoders

**Answer: compatible after conversion, and the conversion is exact.** The converter is `ops/mechinterp/kunz_to_b2t.py`.
It does four things:

- rebins 10 ms to 20 ms on each block's own grid (TX summed; SBP averaged, raw µV², no log);
- keeps the channel order as is;
- applies B2T '25's own z-scoring: each trial against the pooled bins of itself and the previous 9 trials, sd with
  ddof 0, clipped at ±10;
- cuts the window [go − 1 s, go end + 80 ms).

Some Kunz sentence trials are also B2T '25 trials (200 trials, 2024.03.03). On those, the converter rebuilds the
released B2T features to within 6.4e-4 z (TX) and 2.2e-5 z (SBP).

On the 2024.04.07 behaviour files:

- the converted features match the distributions of nearby B2T sessions;
- the channel order is confirmed against five neighbouring B2T sessions and one same-day session;
- the seven words are linearly separable from converted attempted speech (96%, chance 14%).

Two points for B2 are design choices, not format problems (§7): how to normalise when comparing behaviours, and
trials that are short (4 s, single words) compared with B2T's 15–22 s sentences.

Numbers: `kunz_compat.json`. Script: `ops/mechinterp/kunz_compat_check.py`, CPU, 3.6 min. No model was loaded.

## 1. The Kunz files (T15, 2024.04.07 isolated; 2024.06.14 interleaved)

**Variables** (every file):

| Variable | Shape, type | Content |
|---|---|---|
| `binnedTX` | T × 256, uint8 | threshold crossings per 10 ms bin (LRR-denoised) |
| `spikePow` | T × 256, float64 | spike-band power, µV² (mean squared voltage, > 250 Hz) |
| `blockNum` | T × 1, uint8 | block number per bin |
| `delayTrialEpochs`, `goTrialEpochs` | N × 2 | 1-based inclusive bin indices; int32 (uint16 in listening and reading) |
| `trialCues` | N × 1, uint8 | cue id, 1-based into `cueList` |
| `cueList` | 1 × 8 | `DO_NOTHING, ban, choice, day, feel, kite, though, were` |
| `chanSets`, `chanSetNames` | 1 × 4 | `i6v` 1–64, `M1` 65–128, `55b` 129–192, `s6v` 193–256 |
| `binSize` | int64 | 10 ms |

- **Other cue lists:** `allBehaviors` uses 56 cues ("ban-attempted"). The interleaved file uses 22 ("ban (attempted)",
  "(imaginedlistening)", "(passivelistening)").
- **Clean data:** no NaNs and no zero-variance channels. Max SBP is at most 49,748 µV², so the 50,000 clip is never
  reached.

| File | Blocks (trials) | Trials per cue | Hours | Delay / go / ITI | TX per 10 ms |
|---|---|---|---|---|---|
| attempted | 12, 19 (80 each) | 20 | 0.22 | 1.5 / 3.0 / 0.49 s | 0.186 |
| mouthed | 9, 17 | 20 | 0.22 | 1.5 / 3.0 / 0.49 s | 0.202 |
| imagined1stMotor | 10, 11, 18 | 30 | 0.33 | 1.5 / 3.0 / 0.49 s | 0.178 |
| imagined1stAuditory | 4, 5, 14 | 30 | 0.33 | 1.5 / 3.0 / 0.49 s | 0.192 |
| imaginedListening | 7, 8, 16 | 30 | 0.33 | 1.5 / 3.0 / 0.49 s | 0.177 |
| listening | 6, 15 | 20 | 0.11 | 1.5 / 0.5 / 0.49 s | 0.166 |
| reading | 3, 13 | 20 | 0.11 | 1.5 / 0.5 / 0.49 s | 0.158 |
| allBehaviors | 3–19 | union of the 7 files (1,360 trials) | 1.67 | | |
| interleaved 2024.06.14 | 3 (58), 4/5/7/8 (145) | attempted 22, imaginedListening 44, listening 22 per word; DO_NOTHING 22 | 0.89 | 0.79–1.66 (jittered) / 3.0 / 0.49 s | 0.146 |

- **Trial timing:** each trial is a delay (red square with the text cue) followed directly by go. The first delay starts
  at the block's first bin.
- **Passive behaviours:** in listening and reading, the stimulus plays during the delay, and go (0.5 s) is the
  inter-trial interval. Use `--window delay_go` for them.
- **Threshold:** the readme says −3.5 or −4.5 × RMS, depending on the participant.
  - For T15, the 2024.03.03 Kunz TX equal B2T's (−4.5 × RMS) count for count (§3).
  - Attempted TX in the converted windows is 0.381 per 20 ms, against 0.348–0.378 in the five nearest B2T sessions
    (median channel ratio 0.94–1.03).

## 2. What the encoders expect (identified on the B2T '25 release)

**BIT's loader.** `external/bit/data/brandman_2024_text/prepare_data.py` uses `input_features` as released:
[:, 0:256] are TX and [:, 256:512] are SBP. It refuses any extra z-scoring ("Neural features are already z-scored").
`ReadIn` has one embedder per dataset, not per day, so Kunz trials go through the same read-in as every B2T session.

**Normalisation.** Identified on 2024.04.25 (364 trials) and 2024.04.28 (150 trials). Both sessions are train-only,
so no trial is withheld. Within a trial, TX z-values sit on a count lattice (89–90% of channel-trials are clean), which
recovers integer counts. Exact match of each trial's mean and sd, per window rule:

| Window | 04.25 | 04.28 |
|---|---|---|
| **this trial + previous 9** | **100%** of 17,225 | **100%** of 6,847 |
| previous 10, without this trial | 2.1% | 2.1% |
| last 20 with / without this trial | 0.5% / 0.5% | 0.6% / 0.6% |
| last 9 / last 11, with this trial | 3.5% / 4.3% | 3.5% / 4.0% |

- **Session start:** the window grows (trials 0–9: 100%).
- **Blocks:** the window crosses blocks.
- **Clipping:** values are clipped at +10 (1.3e-4 of values). The minimum is −3.3, so the lower clip never applies.
- **The README's "preceding 20 trials"** doesn't fit. DESIGN.md, EVAL_ABLATIONS.md and PRETRAIN_DATA.md quote that
  phrase.

**SBP is raw power, not log.** On the shared trials (§3), the R² of B2T's z-SBP against Kunz's raw 20 ms mean is
1.000000 (p01 0.999999). Against the log of the mean it is 0.93; against the mean of logs, 0.90. Skewness tells the same
story: B2T SBP 1.49, Kunz raw 1.54, Kunz log 0.34.

**Trial window.** B2T trials start 1.0 s before Kunz's go cue, in 20 ms bins:

| Start relative to go | Trials |
|---|---|
| −50 bins (−1.0 s) | 140 / 200 |
| −49 bins | 55 |
| −48 bins | 1 |
| at go (first trial of each block; 0 or +1) | 4 |

They end 80–100 ms after Kunz's go end (+4 bins: 49 trials, +5 bins: 143). SSL_PLAN.md says the go lengths are
"exactly 2×"; that holds only for the first trial of each block.

## 3. Golden test: B2T trials rebuilt from Kunz raw data (2024.03.03)

The Kunz file is `sentenceData/t15.2024.03.03_attempted_50words.mat`, read from `data/raw/sentenceData.zip`. Its blocks
3/6/11/13 are B2T 2024.03.03 blocks 3/6/11/13: 200 of 200 trials, with identical sentences.

| Check | Result |
|---|---|
| TX counts on the block's 20 ms grid vs B2T counts (lattice) | identical in 100% of clean channel-bins |
| Channel identity: per channel, argmax of the TX correlation | 256 / 256 on the same index (mean r 0.98, off-diagonal \|r\| 0.016) |
| Full rebuild with the converter (191 trials) | max \|error\| 6.4e-4 z (TX), 2.2e-5 (SBP); median trial max 2.8e-4 |
| Same with a 20-trial window | max \|error\| 8.5 z: wrong |

- **Excluded trials:** 9, whose normalisation window reaches B2T block 1, which isn't in the Kunz file.
- **Window between blocks:** between two attempted blocks, B2T's window spans only B2T trials. The Kunz imagined blocks
  recorded in between don't enter it.

## 4. Channel order on the 2024.04.07 behaviour files

B2T has no session on 2024.04.07. The nearest are 03.15 (−23 days), 03.17 (−21), 04.25 (+18), 04.28 (+21) and 05.10
(+33). 2024.06.14 is a B2T session: blocks 1/9/11/12, while Kunz used blocks 3/4/5/7/8 that day.

**Method.** The similarity is the Pearson r between the upper triangles of the two channel-correlation matrices (whole
256 × 256, on 100 ms sums). Kunz attempted is converted with the B2T rule. The orders compared are:

- **identity:** Kunz's columns as they are;
- **null:** 200 random shuffles within each array;
- **other array orders:** the other 23 orders of the four arrays;
- **Wairagkar reorder:** Wairagkar's `reorder_channels` mapping (m∘m), which their old models need.

| Kunz vs B2T session | TX identity | TX null p99 | TX best other array order | TX Wairagkar reorder | SBP identity | SBP null p99 | SBP best other array order | SBP Wairagkar reorder | TX-rate Spearman (null p99) |
|---|---|---|---|---|---|---|---|---|---|
| 03.15 | 0.40 | 0.10 | 0.22 | 0.01 | 0.68 | 0.28 | 0.50 | 0.03 | 0.54 (0.18) |
| 03.17 | 0.45 | 0.10 | 0.25 | 0.01 | 0.71 | 0.27 | 0.51 | 0.02 | 0.54 (0.21) |
| 04.25 | 0.49 | 0.12 | 0.26 | 0.02 | 0.74 | 0.31 | 0.52 | −0.01 | 0.58 (0.22) |
| 04.28 | 0.45 | 0.10 | 0.27 | 0.03 | 0.69 | 0.28 | 0.52 | 0.05 | 0.53 (0.20) |
| 05.10 | 0.46 | 0.12 | 0.30 | 0.03 | 0.72 | 0.32 | 0.52 | −0.00 | 0.57 (0.23) |
| interleaved 06.14 vs B2T 06.14 (same day) | 0.55 | 0.09 | 0.35 | 0.05 | 0.77 | 0.28 | 0.49 | 0.09 | 0.90 (0.20) |

**Reading.**

- **Identity wins everywhere.** It is far above the shuffle null and above every other array order. Wairagkar's
  mapping and its variants (m, m∘m, inverse) give about 0, so don't apply it here.
- **Per array:** area 4 is the most stable (TX 0.56–0.70, SBP 0.77–0.84) and 55b TX the least (0.17–0.23 across days,
  0.44 on the same day).

**Drift.** Kunz 04.07 against its five neighbours (18–33 days away) is TX 0.40–0.49 / SBP 0.68–0.74. B2T-to-B2T pairs
give:

| B2T pair gap | TX | SBP |
|---|---|---|
| 2–3 days | 0.62–0.66 | 0.81–0.87 |
| 12–39 days | 0.44–0.58 | 0.72–0.79 |
| 41–56 days | 0.37–0.50 | 0.70–0.74 |

So 04.07 looks like a B2T session one to two months from its neighbours. That is a bit less similar than its 18–21-day
gap alone would predict. The different task (single words, 4 s windows) is a likely part of the gap. It sits inside the
training date range, in B2T's 03.17–04.25 gap.

**Same-day TX rate.** Rates on the interleaved day are 0.76× B2T's on the same day, counting attempted trials only
(Spearman 0.95). A lower threshold would raise the rate, not lower it, so this is probably content: single words and
idle go time against continuous sentences. It is not resolved.

## 5. Feature statistics after conversion (attempted, B2T rule) vs the B2T neighbours

| | Kunz attempted | B2T 03.15 / 03.17 / 04.25 / 04.28 / 05.10 |
|---|---|---|
| Per-feature mean, p05–p95 (TX; SBP) | −0.01 to +0.01; −0.03 to 0.00 | −0.02 to +0.01; −0.04 to +0.03 |
| Per-feature SD, median (p05–p95), TX | 0.999 (0.93–1.01) | 0.996–0.999 (0.96–1.01) |
| Per-feature SD, median (p05–p95), SBP | 0.997 (0.99–1.01) | 0.998–0.999 (0.97–1.02) |
| TX p50 / p99 / p99.9 | −0.34 / 3.79 / 7.17 | −0.37 to −0.34 / 3.77–3.88 / 6.51–7.21 |
| SBP p01 / p50 / p99 | −1.48 / −0.24 / 3.28 | −1.52 to −1.48 / −0.23 / 3.22–3.31 |
| Skew, TX / SBP (median over features) | 2.09 / 1.38 | 2.19–2.33 / 1.31–1.49 |
| Same-channel TX–SBP r | 0.692 | 0.670–0.694 |
| Share at the ±10 clip, TX / SBP | 2.6e-4 / 2.4e-5 | 0.9–2.1e-4 / 3.4–8.9e-5 |
| Lag-1 autocorrelation, TX / SBP | −0.005 / 0.079 | 0.016–0.028 / 0.15–0.19 |

- **Means and SDs** are near 0 and 1 by construction. The quantiles, skew and TX–SBP coupling are the informative rows,
  and they match.
- **The lag-1 gap** is due to trial length. B2T 04.25 cut into 205-bin pieces gives −0.009 / 0.092.
- **The other six behaviours and the interleaved file** fall in the same ranges (JSON `feature_stats`).

## 6. Are the seven words separable in the converted features?

**Method.** Standardise → PCA(50) → LDA, fitted inside the folds. Inputs are means of 500 ms windows: 6 windows from go
for active behaviours, 3 from delay onset (the stimulus) for listening and reading. Accuracy is from 10-fold CV
repeated 5 times. The null is 200 label permutations. Chance is 14.3%.

| Behaviour | Trials | 10-fold acc | Block held out | Null p99 |
|---|---|---|---|---|
| **attempted** | 140 | **95.9%** | 78.6 / 80.0% | 21.5% |
| mouthed | 140 | 88.7% | 88.6 / 68.6% | 23.6% |
| imagined1stMotor | 210 | 30.1% | 28.6 / 25.7 / 35.7% | 20.5% |
| imagined1stAuditory | 210 | 22.1% | 25.7 / 14.3 / 21.4% | 20.5% |
| imaginedListening | 210 | 43.1% | 41.4 / 35.7 / 30.0% | 22.4% |
| listening (stimulus period) | 140 | 76.9% | 71.4 / 54.3% | 22.9% |
| reading (stimulus period) | 140 | 28.1% | 24.3 / 18.6% | 21.4% |

- **Two cross-checks on attempted:** shrinkage LDA without PCA gives 97.9%, and the same pipeline on raw, unnormalised
  20 ms features gives 97.1%. So the B2T normalisation keeps the word information.
- **Significance:** every behaviour is above its null (permutation p ≤ 0.01). This is a format sanity check, not B2.

## 7. Open choices for B2 (format is fine)

1. **Normalisation across behaviours.** B2T's rule z-scores each trial against its last 10 trials. Each isolated block
   holds one behaviour, so each behaviour gets normalised against itself, and its level relative to the others is
   removed.
   - **How big the removed levels are:** on one common scale (attempted trials' statistics), array means differ from
     attempted by up to ±0.28 z. Examples: imagined1stMotor v6v SBP −0.24, 55b SBP −0.25, d6v TX +0.25;
     imagined1stAuditory d6v TX +0.28; reading v6v TX −0.18; mouthed +0.02 to +0.10.
   - **Option 1, `--norm b2t` per file:** the encoders' own input distribution. It compares patterns, not levels.
   - **Option 2, `--norm ref --ref-file <attempted>`:** one scale. Low-activity behaviours then sit off the training
     distribution in level.
   - **Option 3, the interleaved 2024.06.14 file:** B2T's rule mixes attempted, imagined listening and listening in
     one window. It is closest to both goals, and it is the same day as a B2T session.
2. **Short single-word trials.** The windows are 4.1 s (41 NDT patches; passive with `delay_go`, 2.1 s), against B2T's
   median of 15–22 s. The format handles this. Whether encoder features behave sensibly on such inputs is untested.
3. **No pretraining exposure.** The SSL corpus excluded the isolated and interleaved collections
   (`configs/ssl_human.yaml`: `isolated: null`, `interleaved: null`). The T15 sentence files were in it (TX only).

## Not verified

- **The 2024.04.07 session itself:** the pipeline identity (LRR denoising, −4.5 × RMS threshold) is proven only for
  2024.03.03. Every statistic for 04.07 is consistent with it.
- **Window edges:** B2T's exact edges vary by ±1 bin (20 ms). B2T's first-trial-of-block exception (start at go) is not
  copied: the converter always starts 1 s before go.
- **TX sd convention:** ddof 0 vs 1 can't be told apart on TX. SBP fits ddof 0 (max error 2.2e-5, against 1.3e-3 with
  ddof 1).
- **Same-day TX rate:** the 0.76× ratio on 2024.06.14 (§4) is unexplained.
- **The encoders:** no encoder was run on converted Kunz trials.

## Files

- `ops/mechinterp/kunz_to_b2t.py`: the converter, as a library and CLI. Output `.npz`:
  - `features` (ΣT × 512, float32) and `offsets`;
  - labels `behaviour`, `word` ("" = DO_NOTHING), `cue`, `block`, `trial`, `delay_on` / `go_on` / `go_off` (20 ms
    bins from the window start);
  - `info`.
- `ops/mechinterp/kunz_compat_check.py`: every number above. It needs the B2T sessions 2024.03.03, 03.15, 03.17, 04.25,
  04.28, 05.10 and 06.14 extracted from `data/t15_copyTask_neuralData.zip`, plus the Kunz sentence file. Those were
  extracted to `_scratch/kunz_compat/` and deleted after the run.
- `results/mechinterp/phase0/kunz_compat.json`: the full results.
