# Temporal smoothing: does phoneme-free decoding survive without phoneme timing? (prepared, not launched)

**Status (2026-10-28).** Code, configs, dry run and CPU tests are ready. The window probe has run at all three windows
(§2; `results/temporal_smoothing/probe_<entry>_s42.md`), T15's phoneme durations are measured (§2a), and the two
arm-B baselines have been decoded on smoothed input without retraining (§2b). No smoothing run has trained; the runs
need the user's OK, after the phoneme-eraser results (`docs/RETRAINING_ABLATIONS.md`). Without `--temporal-smoothing`, `train_stage2.py` runs exactly as before.

**Tier 2** (DESIGN.md §0): it explains the result and never enters the headline table.

**Question.** T15 is attempted speech, so "no phoneme labels" is not "no phoneme information": the input carries
articulatory timing at the phoneme scale. Do block diffusion (arm B: 21.8% vs AR 34.2%) and contrastive alignment
(arm C: AR 29.2% vs 34.2%) still help when that timing is removed from the input? The control low-passes and
decimates the neural input at 300 ms (later 1 s and 2 s), retrains arms B and C with both decoders, and probes how
much phoneme identity the smoothed input still holds.

## 1. The transform (`src/bit_experiments/temporal_smoothing.py`, `configs/temporal_smoothing.yaml`)

- **Where:** on the binned T15 features (20 ms bins, 512 = TX + SBP), for every split, before the encoder. The
  smoothed features are what BIT's data pipeline gets. Smoothing the encoder's output would remove nothing: a trainable
  encoder could pack the timing inside a window into its channels. On the input, every later value is a function of
  the window samples alone.
- **Low-pass + decimation:** window W = window_ms / 20 bins (15 at 300 ms); window j covers bins [jW − o, (j+1)W − o),
  so a trial of T bins has J = ⌈(T + o) / W⌉ windows (the first and last may be partial).
  - `boxcar` (proposed): each sample is the mean of its window, i.e. a boxcar low-pass of width W read once per
    window. It is blind to any reordering of bins inside a window (tested bit for bit): timing and order below W are
    gone exactly.
  - `gaussian` (configured, not proposed): FWHM = W, read at the window centres. Smoother spectrum, but it leaks
    across windows.
- **Shapes for BIT's NDT embedder (patch_size 5):** each sample is repeated `hold` = 5 times, so one window fills one
  patch token exactly (the five bins are identical) and the sequence is always a multiple of 5 (no patch padding). The
  encoder's tokens become windows instead of 100 ms patches; RoPE positions still step by 5 per token. (hold = 1 would
  pack five windows into one 1.5 s token instead; shape-valid but not proposed: it adds a 5-window compression at the
  read-in that the baseline does not have.)
- **Phase o (seeded):** per trial, from sha256(--seed, the trial's day, block, length and sentence). It is fixed
  across epochs and evaluation (no augmentation) and independent of the dataset's order.
- **Sequence length** (train split, 8072 trials; encoder tokens = the LLM's neural tokens):

  | window | tokens per trial, mean (max) | vs baseline |
  |---|---|---|
  | none (baseline: 100 ms patches) | 175.4 (495) | 1× |
  | 300 ms | 59.3 (166) | 3× fewer |
  | 1 s | 18.5 (50) | ~10× fewer |
  | 2 s | 9.7 (26) | ~20× fewer |

  Text tokens (~35–40 per row) are unchanged, so the LLM sequences shrink less than the neural part (§4).
- **Everything downstream is BIT's, unchanged:** its SmoothAndNoise (2-bin Gaussian, training noise) on the held
  sequence, the pad-masked smoothing, patching, projector, LLM, contrastive term, batch 8, bf16, LR schedule, 150
  epochs, selection by greedy val WER. The null controls see the smoothed input too (another trial's smoothed input;
  noise of its shape).
- **Caveats.** The inits were trained on unsmoothed input: arm B's SSL core, and arm C's whole Stage 1 encoder and
  projector (the contrastive alignment was learned on unsmoothed features). As in the baselines, the encoder is
  fine-tuned in Stage 2, now on smoothed input. A fully smoothed arm C would re-run Stage 1 on smoothed input; not
  planned. `null_noise` stays unit-variance while smoothed inputs have a smaller variance (window means); the grounding
  gap uses `null_shuffled`, which has the right statistics.

## 2. The window-level phoneme probe (`src/bit_experiments/window_probe.py`, `scripts/temporal_smoothing_probe.py`)

Smoothing removes timing and order inside a window, but not necessarily the bag of phonemes the window holds. The
probe measures what is left, on exactly the training windows (same entry, seed and phases; each split's digest of
phases and lengths is checked against the run's run.json by the readout).

- **Labels:** the phoneme_frames cache from `prepare_ablations.py labels` (CTC forced alignment with arm A's model,
  100 ms frames, 40 classes = 39 phonemes + SIL), spread to bins. They train and score probes only (DESIGN.md §5).
- **Targets per window** (≥ 50% of its bins labelled): `dominant`, the class covering most bins (40-way); `bag`, every
  class covering ≥ 3 bins (40 binary labels).
- **Features,** context ±2 windows (5 tokens; zeros beyond the trial):
  - `smoothed`: the 5 window samples (5 × 512), what the encoder gets;
  - `unsmoothed` (the baseline): the same plus the centre window at 100 ms resolution (its 5-bin means; the labels'
    and BIT's token resolution). It contains `smoothed`, so the difference is what the timing inside the window carried.
- **Probes:** linear (multinomial logistic, L2 by val log-loss) and MLP (256 hidden) from `probes.py` for `dominant`;
  the same shapes with independent sigmoids for `bag` (the linear one also by L-BFGS with L2 by val log-loss; the
  first run's Adam fit had not converged, so its linear `bag` bits were below the prior). Fit on train (seeded subsample ≤ 100k windows), early stopping /
  L2 on val, scored on test with trial-cluster bootstrap CIs.
- **Reported:** chance (2.5%; AUC 0.5, 0 bits), the majority-class rate, accuracy, balanced accuracy and bits/window
  (`dominant`), macro AUC and bits/window (`bag`), for `unsmoothed` and `smoothed`.
- **Run:** CPU (tens of minutes) or GPU (minutes); no encoder is involved.

  ```bash
  <bit env>/python scripts/temporal_smoothing_probe.py --entries smooth-300ms [smooth-1s smooth-2s] --seed 42
  # -> results/temporal_smoothing/probe_<entry>_s42.{json,md}
  ```

- **Synthetic check (tests):** a code carried only by the order inside a window stays at chance after smoothing but is
  read perfectly from `unsmoothed`; a bag code survives smoothing.

### 2a. First results (2026-10-28, seed 42, BIT-test)

T15's attempted speech is slow (`scripts/phoneme_durations.py`, from the same label cache; 100 ms frames, so
approximate): a phoneme lasts 300 ms at the median (10–90%: 100–800 ms), words are separated by ~0.9 s of silence, and
a trial has ~1.2 phonemes per second overall (~2.5 while speaking). What a window holds:

| window | windows with ≥ 2 phonemes | distinct phonemes per window (mean) |
|---|---|---|
| 300 ms | 16% | 0.7 |
| 1 s | 42% | 1.5 |
| 2 s | 66% | 2.7 |

The probe (MLP rows; majority = SIL-dominated windows):

| window | dominant, majority | dominant, unsmoothed → smoothed | balanced | bag AUC, unsmoothed → smoothed |
|---|---|---|---|---|
| 300 ms | 41.6% | 62.9 → 63.7% | 37.4 → 38.4% | 0.935 → 0.937 |
| 1 s | 49.3% | 68.4 → 66.8% | 38.3 → 35.0% | 0.914 → 0.919 |
| 2 s | 67.2% | 71.2 → 69.2% | 21.5 → 13.4% | 0.868 → 0.865 |

The linear bag probe, re-run after its fit was fixed (the MLP and dominant rows reproduced exactly), agrees: AUC
0.923 → 0.923 (300 ms), 0.906 → 0.907 (1 s), 0.859 → 0.870 (2 s).

Reading:
- **The bag survives at every window.** Which phonemes a window holds is as readable after smoothing as before, so
  smoothing removes order and timing, not phoneme identity.
- **300 ms removes almost nothing here.** A window is about one phoneme (84% hold at most one), and the probe loses
  nothing. A 300 ms run would test sub-phoneme timing only.
- **1 s and 2 s remove order inside the window.** That applies to 42% and 66% of windows; at 2 s a window is about the
  spoken part of a word.

### 2b. Decode-only checks (2026-10-28, seed 42, BIT-test)

The trained arm-B decoders, decoded on smoothed input with no retraining (`train_stage2.py --eval-only <BEST>
--temporal-smoothing <entry>`; outputs in `results/temporal_smoothing/decode_checks/`, readout
`scripts/smoothing_report.py --run-dir ...` → `results/temporal_smoothing/decode_check_<tag>.{json,md}`). Unsmoothed,
the same code reproduces the saved test decodes (34.2% and 21.8%).

| window | B AR WER (cost [95% CI]) | B diffusion WER (cost [95% CI]) | diffusion's gain [95% CI] | grounding kept, AR / diffusion |
|---|---|---|---|---|
| none | 34.2 | 21.8 | +12.5 [+10.5, +14.5] | 1 / 1 |
| 300 ms | 76.2 (+41.9 [+39.5, +44.4]) | 72.9 (+51.1 [+49.4, +52.9]) | +3.3 [+1.7, +4.9] | 0.31 / 0.29 |
| 1 s | 98.6 (+64.4 [+61.6, +67.2]) | 98.3 (+76.5 [+74.7, +78.3]) | +0.3 [−1.0, +1.7] | 0.04 / 0.01 |
| 2 s | 102.2 (+68.0 [+65.1, +70.8]) | 104.7 (+83.0 [+80.8, +85.1]) | −2.5 [−4.3, −0.8] | 0.02 / −0.03 |

Grounding kept = G(smoothed) / G(baseline), with G = WER(shuffled input) − WER(real input).

Reading:
- **Decoders trained on unsmoothed input don't survive smoothed input.** At 1 s and 2 s both decode at the
  shuffled-input level. Even 300 ms, where the probe loses nothing, costs 42–51 pp. So these numbers measure the shift
  in the input statistics, not lost phoneme information, and they don't separate the windows. Only retraining tests
  the question.
- **Diffusion loses more than AR** (at 300 ms its gain falls from 12.5 to 3.3 pp). That fits diffusion following the
  signal more closely (`results/stage2/phonetic_errors.md`), but without adaptation it says little about a retrained
  model.

**Recommendation for the runs:** 1 s as the main point and 2 s as the strong one; drop 300 ms, where a window holds
about one phoneme and the probe loses nothing. About 30 GPU h per window for the four runs (§4), on the baselines'
machine.

## 3. The runs (`ops/temporal-smoothing/launch.py`)

All seed 42, init and arguments exactly as their baselines (read from the baselines' run.json; C diffusion's reference
from `ops/c-diffusion/launch.py`'s plain entry, from before it finished), plus `--temporal-smoothing smooth-300ms`.

| run | baseline | train_stage2.py arguments besides the name |
|---|---|---|
| `B_ssl_smooth300ms_s42` | `B_ssl_s42` | `--arm B --init checkpoints/ssl_human/BEST_core --seed 42` |
| `B_ssl_aero-1-audio-diffusion_smooth300ms_s42` | `B_ssl_aero-1-audio-diffusion_s42` | same + `--llm aero-1-audio-diffusion` (plain step) |
| `C_ssl_l14_b1024_smooth300ms_s42` | `C_ssl_l14_b1024_s42` | `--arm C --init checkpoints/stage1/C_l14_b1024_s42/best --seed 42` |
| `C_ssl_aero-1-audio-diffusion_smooth300ms_s42` | `C_ssl_aero-1-audio-diffusion_s42` | same + `--llm aero-1-audio-diffusion` (plain step) |

```bash
python ops/temporal-smoothing/launch.py plan                  # names, commands, estimates
<bit env>/python ops/temporal-smoothing/launch.py dry-run     # resolve + diff every config (CPU, ~25 s)
<bit env>/python -u ops/temporal-smoothing/launch.py run NAME [--baseline-dir NAME=PATH]   # inside its GPU job
```

**Dry run (2026-10-27, Mac, BIT's pinned env; `results/temporal_smoothing/dryrun_smooth-300ms.json`).**
train_stage2.py's own `main()` builds args and config and stops at the data loader, each in a fresh process, with
BIT's configs patched by `configs/bit_baseline.yaml` as on the GPU host. Paths compare from `checkpoints/`, `data/`,
`logs/` on.
- **Self-checks:** each baseline's own arguments, resolved now, reproduce its run.json exactly. The only extra keys
  are the three flags newer than the runs, at their defaults (`ablation` None, `runtime` reference,
  `selective_ar_head` false). C diffusion's resolved reference equals B diffusion's run.json except name, arm and
  init.
- **Smoothed vs baseline, all four:** the only differences are `args.name`, `config.savestring` (the name) and
  `args.temporal_smoothing`. Every config value is identical.

**Guard (`run`).** As soon as run.json is written: the same diff against the baseline; the smoothing report present
and for this entry; split sizes equal the baseline's; the init loaded (arm C: read-in and projector). Any failure
stops training (rc 1). `results/stage2/<name>/launcher.json` records the command, guard, rc and the sha256 of the
training-path files.

**Code copy.** Install into a fresh copy, never a running job's. The diffusion runs should use the 2 × 2's plain-step
code (as the baselines did) plus the additive files below; compare launcher.json's hashes with the baseline copy's.
Same machine as the baselines: early training is basin-sensitive, and the same code and seed can land differently on two GPUs.

**Decode time only (~10 min each; done, §2b):** `train_stage2.py --name B_ssl_s42_evalonly-smooth300ms --arm B --seed
42 --eval-only <absolute path>/checkpoints/stage2/B_ssl_s42/BEST --temporal-smoothing smooth-300ms`. The checkpoint
path must be absolute: `train_stage2.py` changes directory before loading it.

## 4. Time and memory (`launch.py estimate`; `results/temporal_smoothing/estimate_<entry>.json`)

Model: per-step time ∝ the batch's LLM length (AR: neural tokens of its longest trial + ~37 text tokens; diffusion:
that length padded to 32-token blocks and 128-token buckets, + a loader overhead of 0.06 s/step), from Monte Carlo over
the 8072 train lengths in batches of 8. Each baseline's train time per epoch comes from its own log; evaluation time
is kept as it was. Peak memory is linear in that length:
- AR: fit through the RTX 5090 reference-runtime probe (4 steps) and the full-run peak, 35.9 GiB at 535 positions;
- diffusion: through the runtime gate's real batches (51.5 GiB at bucket 384) and the full-run peak (79.7 GiB at 640).

| run (300 ms) | baseline h | est. h | train time × | peak GiB, baseline → smoothed | RTX 5090 (32 GB) |
|---|---|---|---|---|---|
| B AR | 8.9 | ~4.5 | 0.42 | 35.9 → ~20.5 | fits |
| B diffusion (plain) | 29.9 | ~16 | 0.53 | 79.7 → ~37 | no: ~43% of batches need bucket 256 (~37 GiB) |
| C AR | 8.1 | ~4.0 | 0.42 | 35.9 → ~20.5 | fits |
| C diffusion (plain) | (~30, as B) | ~16 | 0.53 | 79.7 → ~37 | no |

All four: ~41 GPU h vs ~77 h for the baselines. Later points: at 1 s, AR ~3.0 / 2.6 h at ~15 GiB and diffusion
~12.5 h at ~23 GiB (bucket 128); at 2 s, AR ~2.5 h at ~14 GiB, diffusion ~12.5 h (the 128-token minimum bucket).
Both would fit a 5090, but their baselines ran on the RTX PRO 6000, so they would need same-machine baselines too.
At ~130 positions per row the AR step may stop shrinking in proportion (launch-bound), so the AR times are
optimistic by perhaps 20%.

## 5. Readout (`scripts/smoothing_report.py`, CPU, from saved decodes)

```bash
python scripts/smoothing_report.py --entry smooth-300ms [--probe results/temporal_smoothing/probe_smooth-300ms_s42.json]
# -> results/stage2/temporal_smoothing_smooth300ms.{json,md}
```

Paired trial bootstrap over BIT-test (713 trials, the same resamples for every run and statistic):
- per run: WER (real, null shuffled, prompt only), grounding gap G = WER(null shuffled) − WER(real), derailed share;
- per cell: cost WER(smoothed) − WER(baseline), change in G, grounding kept G(smoothed) / G(baseline);
- **diffusion's gain** WER(AR) − WER(diffusion) per arm, at baseline and smoothed, and its change, which is the
  AR-vs-diffusion difference-in-differences (AR's cost − diffusion's cost), plus the grounding-kept difference;
- **alignment's gain** WER(B) − WER(C) per decoder, at baseline and smoothed, and its change;
- the probe table, and whether its windows are the runs' (digests).

**Reading** (a difference counts only if its CI excludes 0, and beyond seed spread once the B seeds exist):
- diffusion's gain kept under smoothing: diffusion's advantage does not depend on sub-300 ms timing;
- C's gain kept: neither does the alignment's;
- the probe says what "removed" means. If `smoothed` still reads the bag well above chance, phoneme identity is still
  in the input, only without timing and order, and the 1 s / 2 s points push further.

## 6. Default off, and tests (`tests/test_temporal_smoothing.py`)

`train_stage2.py` (additive): `--temporal-smoothing` uses `default=argparse.SUPPRESS`, so without it `vars(args)`, and
so run.json's args, have no new key. Every use sits under `if smoothing:` (an AST test). With the flag absent,
BIT's Trainer receives the very same arrays (identity and bytes) and the same config. With it, it receives exactly
`apply_to_dataset`'s output, and the config is still identical. Two mutation checks (the hook always on; the flag
defaulting on) make that test fail. No existing config file changed.

Tests: 26 in BIT's pinned env (torch 2.7.1, transformers 4.48.2, PEFT 0.11.1); 24 + 2 skipped (BIT-env only) in the
project venv. The dry-run test drives the real baselines' run.json.

## 7. Files

New: `src/bit_experiments/{temporal_smoothing,window_probe}.py`, `configs/temporal_smoothing.yaml`,
`scripts/{temporal_smoothing_probe,smoothing_report}.py`, `ops/temporal-smoothing/launch.py` (ops/ is gitignored, like
the other launchers; its tests skip without it), `tests/test_temporal_smoothing.py`, this file. Changed: `scripts/train_stage2.py` (the flag, the hook after
`load_dataset`, run.json's `temporal_smoothing` report, and the decode meta key; all under `if smoothing:`).
