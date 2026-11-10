# Arm A's word timing vs microphone timing, day025 (2026-11-04)

Phase 1 check in docs/MECH_INTERP.md.

- **Question:** does arm A's CTC alignment (the label cache) put words where T15 actually said them?
- **Data:** the 279 trials that B2T '25 session t15.2023.08.11 shares with Wairagkar et al.'s first session
  (day025). That is the only session whose word timing comes from a microphone. All 279 trials are BIT train;
  together they hold 1,186 words.
- **Files:**
  - script `ops/mechinterp/alignment_day025.py`;
  - numbers and per-word records in `alignment_day025.json`;
  - mic timings dumped read-only from GPU host 1 into `_alignment_work/` (scratch, don't commit).

## Verdict: FAIL

The rule was fixed before running: median |onset error| ≤ 150 ms **and** ≥ 80% of word centres inside the mic
interval dilated by ±100 ms.

- **Median |onset error| is 520 ms** (trial-bootstrap 95% CI 510–530), so this condition fails.
- **85.0% of centres fall inside the dilated interval** (CI 82.7–87.1%), so this condition passes.

**What fails is a lead, not segmentation.** Arm A places every word about 0.5 s *earlier* than the microphone does:

- The words, their order and their spacing are right.
  - The median gap between words is 900 ms in arm A and 920 ms by the mic.
  - The median word length is 1,100 vs 1,010 ms.
  - No word is missing.
  - Only 0.17% of word centres fall inside a *different* word's mic interval.
- Descriptively, shifting arm A 500 ms later would give a median |onset error| of 120 ms and 98.3% of centres in
  the dilated interval. That shift was chosen on these same data and isn't part of the rule.

## Numbers (arm A − mic, ms; negative = arm A earlier)

| | n words | Onset median [IQR] | Onset mean | \|Onset\| median | Onset within ±100 / 200 / 300 | Offset median [IQR] | Offset mean | Centre in mic | Centre in mic ±100 |
|---|---|---|---|---|---|---|---|---|---|
| All | 1,186 | −520 [−620, −380] | −494 | 520 | 3.5 / 7.5 / 14.7% | −430 [−600, −160] | −340 | 64.2% | 85.0% |
| Function words | 748 | −460 | −433 | 470 | 5.6 / 11.6 / 21.4% | −540 | −460 | 57.2% | 81.1% |
| Content words | 438 | −590 | −598 | 590 | 0.0 / 0.5 / 3.2% | −190 | −135 | 76.3% | 91.6% |
| First word | 279 | −280 | −264 | 280 | 14.3 / 29.7 / 54.5% | −560 | −532 | 79.6% | 97.1% |
| Middle words | 630 | −560 | −556 | 565 | 0.3 / 0.8 / 2.7% | −490 | −460 | 45.7% | 74.1% |
| Last word | 277 | −580 | −585 | 580 | 0.0 / 0.4 / 1.8% | +140 | +127 | 91.0% | 97.5% |

- **By position** (word 1 / 2 / 3 / 4 / 5+): |onset| medians are 280 / 570 / 560 / 560 / 580 ms. Centre in the
  dilated interval: 97.1 / 70.0 / 85.6 / 84.0 / 89.2%.
- **Function vs content** is a short stop list (in the JSON). In these 50-word-vocabulary sentences it is
  confounded with position.
- **Absolute offset error:** median 450 ms; within ±100 / 200 / 300 ms: 9.2 / 17.6 / 28.7%.

**The pattern:**

- *Gaps:* the onset lead grows with the pause before the word (slope −0.34 ms/ms, r −0.45), and the median pause
  is 920 ms. So arm A's word boundaries sit partway into the mic's pauses, on the early side.
- *First word:* it leads least (−280 ms).
- *Last word:* it starts early but ends 140 ms late. It absorbs the trailing frames.

## Resolution and reference limits

- **Frame size:**
  - Arm A's frames are 100 ms; the mic indices are 10 ms.
  - A labeller exact at 100-ms resolution would score a median |onset error| of 50 ms here, with mean bias −45 ms on
    onsets and +44 ms on offsets.
  - The observed errors are 10× that floor, so frame size doesn't explain them.
- **The mic timing has its own uncertainty.**
  - The release's syllable indices differ from its word indices by a median of 60 ms (p75 100 ms), on trials where
    the counts match.
  - The mic gives acoustic onset of T15's residual, dysarthric vocalisation, which he produced slowly, a word at a
    time.
- **The physiology can't be separated out.**
  - Motor-cortex activity precedes sound, so some lead is expected for any neurally derived timing.
  - Whether 0.5 s is mostly physiology or mostly where CTC put its emissions can't be told apart here.
  - For LLM-side analyses that ask "when does the neural input carry word k", a neural lead may be the right
    reference. The rule judges against acoustic timing.
- **These are arm A's own training trials.** Its phoneme error rate on train is 0.03%, against 9.1% on BIT-val, so
  this is its alignment of trials it fit.
- **One early session.** Day025 is the first session, with the 50-word vocabulary and long pauses. It may not
  represent the 125k-vocabulary sessions, or the BIT-val trials that check 0c uses.

## Checks

- All 279 trials have the label cache's sentence equal to the cue.
- All 279 have a frame count of ceil(B2T steps / 5).
- In all 279, the word counts agree between arm A and the mic.
- Label cache f4c4b15b8510: the content hash was verified on load, and its md5 equals GPU host 1's copy.
- Offsets come from the per-trial overlap mapping (phase 0). The trials whose B2T start equals the go cue (offset
  ≤ 30 ms, 17 words) show the same lead (median −490 ms) as the ~1-s-offset trials (−520 ms). So the lead isn't an
  artefact of the time-base mapping.
