# Arm C, explored further

**Tier 1 (arm C is the headline arm) and tier 2 (what its alignment contributes; DESIGN.md §0).** Approved 2026-11-02.
Code: `scripts/sentence_retrieval.py`, the `frozen_core` kind in `src/bit_experiments/neural_ablations.py` (entries
`frozen-core-C`, `frozen-core-ssl` in `configs/ablations.yaml`), `ops/arm-c/launch.py`. Every reading rule below was
fixed before any of these jobs ran.

## 1. Why

- **Stage 1 works on its own.** With no LLM and no phoneme labels, arm C's aligned encoder ranks the right sentence
  first among 704 test sentences 35.8% of the time (chance 0.14%), and 36.1% on sentences unseen in training. (§2's
  result: 32.3% without a padding leak in Stage 1's evaluation.)
- **It holds less frame-level phoneme information than its input.** Linear phoneme probe, test (PROBES_FOILS.md):
  C Stage 1 encoder 49.2% (1.03 bits), against the SSL encoder 54.7% (1.43 bits), the raw input 54.8% (1.41 bits),
  arm B 63.2% (2.05 bits) and arm A 81.2%; majority 41.2%.
- **Stage 2 puts phonemes back.** After word-loss training the C encoders reach 61.5–63.1% (1.9–2.0 bits), like B's.
- **C ends up no better than B.** Test WER, one seed for C: C AR 29.2% vs B AR 34.2 / 28.3 / 32.5% (seeds 42/43/44);
  C diffusion 22.7% vs B diffusion 21.8%. B AR's seed SD is 3.05 pp.

So the question is whether a sentence-aligned, phoneme-light encoder can drive the decoder if Stage 2 can't rewrite
it, and whether C's gain under AR is real.

## 2. Sentence retrieval from frozen encoders (CPU, minutes)

`scripts/sentence_retrieval.py`. For each encoder (SSL, A AR, B AR, B diffusion, C Stage 1, C AR, C diffusion), the
mean over a trial's patches of the encoder output and of the projector output. Then:

- **Fixed head:** Stage 1's own head. On C Stage 1 it must reproduce Stage 1's retrieval (35.8% test top-1, within
  2 pp, or the pipeline differs from Stage 1's and the job is not read). On a Stage 2 C run it measures how far
  Stage 2 moved the encoder and projector from Stage 1's coordinates; `s1proj` puts the Stage 2 encoder through
  Stage 1's projector, which isolates the encoder.
- **Refit head:** a fresh head of the same form, fit on train, stopped on val, scored on test: how much sentence
  identity a linear map can read from the pooled vector, in any coordinates.

Readings (test top-1, trial-bootstrap CIs, paired: same resamples):
- **Stage 2 keeps the alignment** if a C run's fixed-head top-1 is at least half of Stage 1's (≥ 17.9%), **loses
  it** below 5%, in between partly.
- **Stage 1 adds readable sentence identity** if C Stage 1's refit top-1 beats both B encoders' with a paired CI
  above 0; **it doesn't** if the CI includes 0. The refit reads a mean over the trial, so word order is lost; it
  measures identity, not meaning.

### Result (2026-11-02; CPU, 30 min; `results/arm_c/retrieval/`, `results/arm_c/stage1_repro.json`)

**The reproduction check failed as written, and the cause is in Stage 1's own number.** Stage 1's head on its own
encoder gave 32.3% test top-1 here, not 35.8%. `ops/arm-c/stage1_repro.py` scored the same checkpoint with Stage 1's
own code: 35.8% in its padded chunks of 128, but 32.3% with one trial per batch and 32.3% with Stage 2's pad-masked
smoothing. Stage 1 has no padding fix, so in a padded batch its input smoothing leaks the pad value into the last bins
of every shorter trial. That carries the trial's length relative to the batch, a cue to which sentence it is. So
Stage 1's reported 35.8% (and 36.1% unseen) includes about 3.5 pp from padding; the clean value, and what Stage 2
feeds the encoder, is 32.3%. Stage 1 also trained with that leak. The rule's threshold was set from the leaky number,
so the fixed-head readings below give both: the threshold as written (17.9%) and half the clean value (16.1%).

Test top-1, 704 candidates (chance 0.14%), trial-bootstrap 95% CIs:

| encoder | refit, encoder | refit, projector | fixed (Stage 1's head), projector | fixed, Stage 1's projector |
|---|---|---|---|---|
| SSL | 19.4 [16.4, 22.3] | – | – | – |
| C Stage 1 | 44.5 [40.8, 47.8] | 36.0 [32.4, 39.6] | 32.3 [28.8, 35.6] | (same) |
| C AR | 73.1 [69.7, 76.2] | 77.8 [74.9, 80.8] | 17.3 [14.3, 19.9] | 11.1 [8.7, 13.5] |
| C diffusion | 64.8 [61.2, 68.2] | 69.6 [66.2, 72.8] | 13.5 [11.1, 16.0] | 10.2 [8.1, 12.6] |
| B AR | 70.5 [67.2, 74.1] | 79.8 [76.9, 82.7] | 0.1 | – |
| B diffusion | 64.8 [61.0, 68.2] | 78.4 [75.2, 81.3] | 0.4 | – |
| A AR | 92.0 [89.9, 94.0] | 94.2 [92.4, 95.9] | 0.3 | – |

- **Stage 1 doesn't add readable sentence identity: it holds less than any Stage 2 encoder.** C Stage 1's refit
  (encoder) is below B AR by 26.1 pp [21.9, 30.0] and below B diffusion by 20.3 [16.3, 24.3], though above SSL by
  25.1 [21.3, 29.2]. This is the readout Stage 1 was trained for (a linear map of the trial mean), so it is the
  test most favourable to it. Its own head (32.3%) is close to the best linear head on its projector output (36.0%):
  Stage 1 spent its capacity on what its head reads, and that is less than word loss makes readable.
- **After Stage 2, C and B encoders hold the same identity:** C AR − B AR +2.5 [−0.7, +5.9], C diffusion − B
  diffusion +0.0 [−3.4, +3.5].
- **Phoneme content and sentence identity go together.** Arm A's phoneme-trained encoder is far ahead (92.0%): a mean
  over frames that each carry the phoneme (a bag of phonemes) picks out the sentence among 704 almost every time.
  Identity broadly follows the frame phoneme probe (A 81%; B and C after Stage 2 62–63%, identity 65–73%; C Stage 1
  49%, 44.5%), except SSL (55% probe on TX-only input, 19.4% identity).
- **Stage 2 moves the encoder out of Stage 1's coordinates, only partly kept:** C AR 17.3% through Stage 1's head
  (between "partly" and "keeps": above half the clean value, below the threshold as written), C diffusion 13.5%
  (partly). The encoder alone, through Stage 1's projector: 11.1% / 10.2% (partly). Stage 2 rebuilds sentence identity
  (44.5 → 73.1% / 64.8%) mostly in new directions.

For the frozen pair (§3), this predicts frozen-C sits between frozen SSL and trained encoders: its encoder carries
more sentence identity than SSL's but much less than any word-trained one.

## 3. Frozen-encoder Stage 2 (GPU)

`ops/arm-c/launch.py`, from the code copy `/workspace/c-explore` on the GPU host. Kind `frozen_core`: the encoder is
frozen in eval mode except its read-in, whose gradient passes through the frozen rest. The SSL core has no read-in
for Stage 2's 512 features, so it needs one trained; arm C's starts from Stage 1's. Both runs train the projector
(C: from Stage 1's) and the LoRA, as arms C and B do.

| run | encoder | decoder | est. |
|---|---|---|---|
| `C_ssl_aero-1-audio-diffusion_frozencore-check_s42` | C Stage 1, frozen core | Aero block diffusion (plain), stopped at epoch 10 | ~2.5 h |
| `C_ssl_l14_b1024_frozencore_s42` | C Stage 1, frozen core | Aero AR | ~8 h |
| `B_ssl_frozencore_s42` | SSL core, frozen core | Aero AR | ~8 h |

Readings:
- **Diffusion check** (epoch-10 val WER): ≤ 50% reads the frozen aligned encoder (a full run is then the user's
  call); ≥ 70% doesn't (memorises, as on B_ssl_s42's frozen encoder: 80.6% at epoch 10); in between, unclear. Epoch 5
  can't decide: C diffusion's own joint run was at 69.2% then (37.1% at epoch 10).
- **Frozen pair, AR** (test greedy WER, one seed each): **the alignment carries decodable sentence information
  without Stage 2 rewriting the encoder** if frozen-C beats frozen-SSL by more than 8.5 pp (1.96 × √2 × B AR's seed
  SD of 3.05 pp) and the paired trial-bootstrap CI excludes 0. A smaller gap is "not shown". BERTScore F1 is reported
  next to it. Against C AR (joint): how much freezing costs.
- **Phonemes back?** The linear phoneme probe on frozen-C's encoder (run_probes_foils `--parts probe`) after the
  run: near C Stage 1's 49.2% means the retrained read-in did not put frame-level phoneme information back; near
  C AR's 63.1% means it did.

## 4. C seeds (GPU)

Stage 1 and C AR at seeds 43 and 44, from `/workspace/KunzDecoder` with seed 42's commands and code (unchanged since
C_ssl_l14_b1024_s42 ran): `scripts/phase4/train_stage1.py --out checkpoints/stage1/C_l14_b1024_s<N> --seed <N>`
(~1 h; its config equals seed 42's apart from the seed), then `scripts/phase4/train_stage2.py --name
C_ssl_l14_b1024_s<N> --arm C --init checkpoints/stage1/C_l14_b1024_s<N>/best --seed <N>` (~9 h).

Reading: **C beats B under AR** if C's three seeds' test WER is lower than B's three by a Welch t-test (p < 0.05,
two-sided) and the paired trial bootstrap of the two seed means has a CI above 0. Otherwise not shown. Stage 1's
retrieval across its three seeds is reported as its own spread, rescored without the padding leak
(`ops/arm-c/stage1_repro.py --ckpt checkpoints/stage1/C_l14_b1024_s<N>/best`); the seeds keep seed 42's Stage 1 code,
leak included, so they replicate it.

## 5. Order and cost

All on the GPU host after the B diffusion seeds (~Thu 11-05 morning): the diffusion check, the frozen pair, then
Stage 1 and C AR per seed (~38 GPU-h). The retrieval check runs on the host's CPU queue now.
