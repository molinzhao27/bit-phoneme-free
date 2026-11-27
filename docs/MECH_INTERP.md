# Mechanistic interpretability of the trained decoders: scope

Status (2026-11-04): scoping only. Nothing is built or queued. The user's decisions are in §8.

## 1. The question

What do our trained brain-to-text models represent, where in the model, and what does the LLM actually read
from the neural tokens? The user named four candidate levels. What we already know about each:

| Level | Prior from earlier work | What can be tested here |
|---|---|---|
| **Phonemes** | Strong and measured: frame probe, LDA, LEACE. Weaker and less separable in B than in A (LDA 44.6 / 45.4% vs 74.4%). Can't be erased nonlinearly without rewriting 80–140% of the variance. | Already well covered. New: where (layer, array, time) and whether the decoder *uses* it (causal tests, §4 Part II). |
| **Articulation** | Never measured directly. B2T '25 has no audio or kinematics. Sound-alike errors, especially under diffusion, suggest the decoders follow articulatory signal. | (a) Geometry: does phoneme structure follow articulatory features? Labels only, so this can't separate articulation from phoneme identity. (b) Within-phoneme variation (coarticulation, continuous articulator position). This is the only real articulation-vs-phoneme test, and it needs continuous targets (§3). |
| **Lexical** | Phoneme-free decoders behave like closed-vocabulary word recognisers (novel-word recall 5–8% vs arm A 19–27%). | "Retrieval" isn't required in a copy task: the sentence is on screen. Testable: word-level structure (boundaries, word identity beyond its phonemes), and word frequency and predictability (LLM surprisal) effects before word onset. |
| **Semantics** | No evidence beyond words in any encoder: foils, linguistic classifiers and the grammar-trained encoder were all null or tied with a text-only model. | Don't rebuild encoder-side semantic probes. The LLM half holds semantics by construction, so the open question is whether the neural input reaches it and when (§4 Part II). |

## 2. What's new (literature check, 2026-11-04, not exhaustive)

- **Closest prior work:** Maghsoudi & Mishra 2026 ([arXiv 2602.01247](https://arxiv.org/abs/2602.01247)).
  They used activation patching in a brain-to-speech decoder across vocalised, mimed and imagined speech, and
  found shared, compact, layer-specific subspaces. It's about speech mode, not content, and there's no LLM.
- **Olak et al. 2026** ([arXiv 2603.20246](https://arxiv.org/abs/2603.20246)): attention "chunking" in a
  seq2seq Transformer on T12. Descriptive attention maps only.
- **Willett 2023 / Card 2024:** articulatory structure in the raw neural activity, not in a decoder.
- **Not found:** interpretability of LLM-based brain-to-text decoders (how the LLM reads neural soft tokens),
  sparse autoencoders on neural-population encoders, or a comparison of training objectives on the same data.

**What's unique to us:** a controlled family of models on one dataset. It has three encoder objectives × two
decoders on the same LLM, three AR seeds (diffusion seeds landing this week), and frozen and LEACE-erased
encoders. Several behavioural findings still lack a mechanism:

- diffusion's errors are more sound-alike;
- diffusion gains −12.5 pp in arm B but 0 in arm A;
- one-way readability: a diffusion decoder can't learn on the AR-trained encoder, but AR can read the
  diffusion-trained one;
- phoneme information can't be erased without rewriting most of the features;
- arm C's Stage 2 rebuilds sentence identity outside Stage 1's coordinates.

## 3. Models and data on hand

- **Encoders:** NDT, 7 layers, d 384, 100 ms tokens. Raw input, random, SSL, A_ctc, C Stage 1;
  B AR s42/43/44; B diffusion s42 (s43/44 running); A and C × AR/diffusion (seed 42); B frozen and LEACE-erased
  (AR, and diffusion on its own encoder); C frozen-core (queued). Every BEST checkpoint is on the GPU host.
- **LLM:** Aero-1-Audio's Qwen2.5-1.5B (28 layers), LoRA r8. Neural tokens enter through BIT's MLP projector,
  followed by the prompt, then the text.
- **Labels:** frame phonemes from arm A's CTC alignment (this favours arm A); word timings derive from them.
  Transcripts. The eraser's frame-label cache.
- **Kunz T15 behaviours** (`data/raw/isolatedVerbalBehaviors`, 2024.04.07): attempted, mouthed, imagined
  (1st-person motor, 1st-person auditory), imagined listening, listening, reading. This is the only real
  "movement removed" contrast for T15, and reading speaks to the copy-task confound. Few words (7), so it
  suits representation tests, not sentence decoding.
- **Wairagkar T15 data** (Dryad 2280gb64f; on the GPU host, in the Wairagkar project): attempted speech with
  target speech features time-aligned to the neural data. If its trials overlap B2T '25's (same date and
  sentence), the overlapping trials get continuous acoustic targets, and an acoustic-to-articulatory inversion
  model then gives articulator trajectories. Caveat: the targets are TTS warped to the neural timing, not T15's
  real movements (T15 is dysarthric), so they inherit that alignment's assumptions.
- **Existing analyses that fold in:** `results/pca/` (geometry, phoneme separation), `results/probes/`
  (probes, RSA, foils), `results/linguistic/`, `results/grammar_encoder/`, `results/articulation_residual/`,
  `results/eraser_checks/`, `results/arm_c/retrieval/`, and the error analyses in `results/stage2/`.

## 4. Questions and tests

### Part I: what the encoders represent

- **I1. Phoneme geometry vs articulatory geometry (cheap).** RSA of phoneme centroids, per layer, for every
  encoder and the raw input. Compare them against articulatory-feature distance (place, manner, voicing,
  height, backness, rounding), an acoustic distance and an orthographic distance, with partial RSA. Does
  training keep, sharpen or discard the articulatory layout the raw input has? Labels only, so phoneme
  identity and articulation can't be separated here.
- **I2. Within-phoneme articulation (the real articulation test; needs check 0a).** Does an encoder predict
  articulator position beyond the phoneme label and its neighbours? Measure cross-validated residual R² by
  trial, compared with the raw input and SSL.
- **I3. Coarticulation from labels (cheap).** From frames inside the current phoneme, decode the previous and
  next phonemes and how far ahead the next one is readable (anticipation). Compare the encoders with the raw
  input.
- **I4. Word-level structure.**
  - (a) A word-boundary signal beyond phoneme transitions: probe word onsets against matched within-word
    transitions.
  - (b) Frequency and predictability: LLM surprisal of the upcoming word against encoder activity before word
    onset, controlling for duration, phonemes and position in the sentence.

  Prior: weak, and reading or planning load could explain any effect.
- **I5. Sparse autoencoders on encoder layers.** 384-d, ~7M training frames, so this trains in minutes.
  - Label each feature by phoneme, articulatory feature, silence and onset, word boundary, day and session,
    and trial.
  - Do A and B learn the same dictionary? Are features stable across B AR's three seeds?
  - Do any features track things no label explains? That's where something beyond phonemes would show up.

  This hasn't been done for neural-population encoders.

### Part II: how the LLM reads the neural tokens (the main novelty)

- **L1. Logit lens / tuned lens on neural positions.** At which LLM layer do neural positions start to predict
  the word being spoken at that time (aligned by word timings)? Does the projector already put them near
  word embeddings, or do words only form deep in the model? Compare arms A, B and C, and AR vs diffusion.
- **L2. Grounding per output word.** Use attention and attribution (attention knockout, gradient × input) from
  each output word to the neural positions, and compute a monotonic-alignment score. Relate it to error type
  (sound-alike, semantic, derailment).
  - Hypothesis from behaviour: AR derails when its reading leaves the neural tokens, while diffusion stays
    aligned.
  - B AR s43 hardly derails, so this must hold across seeds.
- **L3. Causal patching across trials** (the transplant method from the MechInterp project). Replace the
  neural tokens, or the LLM residual stream at those positions, in one word's time window with those from a
  donor trial: same word, a sound-alike word, or an unrelated word. Measure the shift in output logits.
  - A layer sweep locates where phonetic evidence becomes word identity.
  - Compare subspaces: top PCs vs random directions vs the probe span (compactness, as in MechInterp's VGGT
    comparison).
  - Every probe result in Part I needs a causal pair here before it's claimed as "used".
- **L4. Why readability is one-way (lower priority).** Compare what the AR and diffusion projectors read
  (row spaces, CKA). Patch AR-encoder subspaces into the diffusion decoder that trained on its own encoder.

### Part III: brain side

- **B1. Per array, over time.** With probes and patching restricted to each array (v6v, d6v, 55b, a4):
  - Does 55b carry information earlier relative to phoneme onset than 6v (planning vs execution)?
  - What kind of information does each array carry: phonemic, articulatory or word-level?

  Eval ablations already rank the arrays (dropping v6v or 55b costs ~21–22 pp, a4 ~12, d6v ~1–2). This part
  transfers directly to aphasia array placement.
- **B2. Behaviours (Kunz T15).** Run the frozen encoders on attempted, mouthed, imagined, listening and reading
  trials.
  - Which SAE features and probe directions stay active without overt movement, and which appear only during
    reading?
  - Needs input-feature compatibility (check 0d).

## 5. Confounds and limits

- **Copy task.** The sentence is on screen, and reading, planning and movement are locked together. Nothing
  here can show "language without motor" on B2T '25 alone; B2 is the only partial route.
- **Labels.** Phoneme timing comes from arm A's own alignment, which favours arm A by an unknown amount.
  There's no independent articulatory ground truth for T15.
- **Seeds.** The AR seed SD is 3 pp, and one behavioural finding ("AR keeps more meaning per error") held for
  s42 only. Mechanistic claims about B must replicate across the three AR seeds, and across the diffusion
  seeds once they're in.
- **Probes vs use.** A readable variable isn't necessarily a used one. Pair probes with causal tests (L3) and
  with the eraser results.
- **Slow features and trial variance.** Lag-1 autocorrelation is 0.98 and ~21% of B's variance is
  trial-level. Split everything by trial and control for position in the sentence.
- **Brain × objective.** What a decoder holds reflects the training objective as well as the brain. Always
  contrast against the raw input and SSL, and across objectives.

## 6. Plan and cost

**Phase 0: go / no-go checks (~1–2 days, ≤ 3 GPU-h).** Inference only, so it runs on the second host or the PC
and doesn't wait behind the main queue (B diffusion seeds and arm C runs until ~Sat).

- **0a.** Do Wairagkar's T15 trials overlap B2T '25's (date + sentence)? CPU, ~1 h.
- **0b.** Dump per-layer encoder features (val + test) for every encoder. ~1 GPU-h.
- **0c.** LLM pilot: logit lens and attention on 64 test trials, B AR s42 vs B diffusion s42. ~1 GPU-h.
  - Go for Part II if neural positions show time-aligned word predictions, or attention that tracks word
    timing above a shuffled-timing null.
  - Rule to be fixed before running.
- **0d.** Can the Kunz T15 behaviour files be fed to our encoders (features, bins, channel order)? CPU.

### 6a. Phase 0 rules (fixed 2026-11-04, before any run)

The user approved Phase 0 on 2026-11-04 ("go ahead and start on this project"). It stays in this repository for
now. Code: `scripts/mechinterp_features.py` (0b), `scripts/mechinterp_llm_pilot.py` (0c),
`src/bit_experiments/mechinterp.py` and `tests/test_mechinterp.py`.

**0c, LLM pilot.**
- **Runs and data:** B_ssl_s42 (AR) and B_ssl_aero-1-audio-diffusion_s42 (block diffusion). 64 seeded BIT-val
  trials (seed 0), drawn from the trials whose words all have frames in the label cache. Test isn't touched.
- **Word timing:** each word owns the non-SIL frames of its phonemes in arm A's alignment (100 ms frames).
- **Occlusion:** the LLM's neural input (projector output) in a 3-frame (300 ms) window is replaced by the mean
  projector output. The drop in each word's teacher-forced log p is assigned to the window's centre.
  - AR: BIT's forward.
  - Diffusion: the training layout with every target position masked.
  - Each forward is checked against the foil scorers' own code on the first trial.
- **Specificity:** per word, the mean drop on its own frames minus the mean on the other words' frames, averaged
  over words. Its null reassigns words to frame sets within the trial (exact over all permutations up to 6 words,
  200 draws above that).
- **Peak hit:** the drop peaks within 1 frame of the word's own frames, against the same null.
- **Rule R1 (decides Part II as time-aligned reading).** A decoder passes if both hold:
  - its specificity excess over the null has a trial-bootstrap 95% CI above 0;
  - its peak-hit excess over the null is ≥ 0.10 with a CI above 0.

  Part II goes ahead as planned if at least one decoder passes; a pass for one decoder and not the other becomes a
  Phase 1 question. If neither passes, rerun once with a 10-frame (1 s) window before rethinking Part II.
- **Rule R2 (decides L1, logit lens).** At every LLM layer (0 = input, 1–28 = outputs), take each word's first-token
  log p at each neural position (final norm + LM head), z-score it over frames, and compute the same specificity
  excess. L1 goes ahead if, for a decoder, ≥ 3 consecutive layers have a Bonferroni CI (α = 0.05 / 29) above 0.
- **Descriptive only:** the lag of each word's occlusion centroid from its own frames, and the median largest drop.
- **Amendment (2026-11-04, after a 2-trial plumbing smoke, host-2 job 393, before the 64-trial run).** Under teacher
  forcing most words are already near-certain from the earlier words (clean log p ≈ 0). No window changes them,
  so their all-zero rows only add noise (their arg-max lands on the first frame).
  - R1 is therefore scored on **affected words**: words whose largest occlusion drop is ≥ max(0.1 nats, 5 × the
    99th percentile of the noise floor). The null still reassigns every word's frames.
  - **Noise floor:** each occlusion batch carries two unoccluded control rows, and their gap is the floor.
  - The thresholds (CI above 0; peak excess ≥ 0.10) are unchanged. The share of affected words is reported.
  - **Added, descriptive:** the same statistics at word offsets −2 to +2 (evidence for word k on word k+δ's frames).
    The smoke's lens dipped below 0 at middle layers, which a next-word code would produce.
  - **Diffusion reference check:** the tolerance is 0.1 + 2% nats, because the foil scorer scores a 2-row batch
    (0.054 nats apart in the smoke). The AR check stays at 0.05 + 1% and matched exactly.

**0b, features:** per-layer encoder features on BIT-val for every encoder, on GPU host 1 CPU. It's checked by
reproducing the earlier PCA dump of B AR / B diffusion / arm A final-layer features (`/workspace/pca-check`), to
fp16 precision.

**0a and 0d** are data checks with no rule: the answer is the data's format and the overlap counts.

### 6b. Phase 0 results (2026-11-04)

**0c, LLM pilot** (host-2 job 394, 11 min; `results/mechinterp/phase0/llm_pilot/pilot.{md,json}`, raw per-trial
matrices in `raw.npz`). All 713 val trials were eligible, and 64 were scored. The reference checks passed: AR
equal to the foil scorer, diffusion 0.08 nats apart (tolerance 0.22). The noise floor was 0.000 nats (p99), so the
affected-word threshold is 0.1 nats.
- **R1, occlusion.**
  - **AR passes.** 114 of 432 words are affected (26%). Specificity excess 0.26 nats [0.12, 0.45]. Peak hit
    0.83 against a null of 0.15 (excess 0.68 [0.59, 0.76]). By offset, only the word's own frames carry evidence;
    neighbouring words' frames are at or below the null. **So when an AR word depends on the brain at all, the
    decoder reads it from the 300 ms windows when that word was spoken.**
  - **Diffusion fails** the specificity half: 0.08 [−0.07, 0.24]. Its peak hit is 0.50 against 0.15 (excess
    0.36 [0.27, 0.45]). More of its words are affected (178 / 432), and the evidence is spread: the word two back
    carries +0.17 [0.04, 0.30]. Likely cause: the scoring layouts differ. AR sees every earlier word as text.
    The all-masked diffusion layout masks a whole block at once, so the words in a block are inferred jointly from
    each other's frames. A fair comparison masks one word at a time (Phase 1).
  - **Centroid lag** (−0.6 s AR, −1.6 s diffusion) isn't interpretable. Small drops spread over the whole sentence
    pull it toward the sentence's middle.
- **R2, logit lens: both pass.**
  - **Layer 0** (the projector output, read through the LM head): each word's first token is strongly
    time-locked to its own frames (1.41 z [1.29, 1.53] AR, 1.34 [1.22, 1.49] diffusion). The neural soft tokens
    already sit nearest the embedding of the word being spoken, before any LLM layer.
  - **Layers ~4–23, both decoders:** own-word expression is below the null (about −0.5 z). At the frames of word
    j the lens shows word j+1 (offset −1: +0.4 to +0.8 z), a next-word prediction code at the neural positions.
  - **Late layers** (24–28) differ. Diffusion shows the previous word at word j's frames (+1.38 at layer 28), and
    AR shows mostly the next word.
  - **Caveats:** this is descriptive, with z-scored rows: it says when a word is most expressed, not that it's the
    top token.

**0b, features** (host-1 job 101, 4.6 min, CPU). `/workspace/mechinterp/results/mechinterp/features/` on GPU host 1 (12 GB,
not pulled) holds:
- 18 sources × layers 0–7 + final, on all 713 val trials (129,415 frames);
- the eraser outputs for the frozen and erased runs (their encoders are deduplicated);
- `labels_val.npz` (phoneme, label token, word index, trial, frame).

Check: the final layers of B AR, B diffusion and arm A are bit-identical to the earlier PCA dump, and the labels are
equal.

**0a, Wairagkar overlap** (`results/mechinterp/phase0/wairagkar_overlap.{md,json}`, `_trials.csv`;
`ops/mechinterp/wairagkar_overlap.py`).
- **Overlap:** 5,617 of Wairagkar's 8,489 trials are B2T '25 trials, confirmed neurally (98.9–100% agreement of
  crossing patterns vs ≤ 69% for other same-day trials). That's train 4,100, BIT-val 378 and BIT-test 379.
- **The targets don't give articulation.** They're TTS of the cue sentence warped to T15's timing, not his speech.
  Only day025 (279 overlapping trials, all train) was timed from the microphone. Every later session was timed by
  a brain-to-voice decoder run on these same neural data, which makes them circular. **So I2 as planned is
  dropped.**
- **What's left:** day025's microphone timing gives an independent check of arm A's alignment (the word timing
  every Part II result uses). The mapping to B2T bins is exact, with a per-trial offset.

**0d, Kunz T15 behaviours** (`results/mechinterp/phase0/kunz_compat.{md,json}`; converter
`ops/mechinterp/kunz_to_b2t.py`).
- **Compatible after an exact conversion:** 10 → 20 ms bins, channel order unchanged (Wairagkar's
  `reorder_channels` must *not* be applied), and B2T's normalisation. On 200 Kunz trials that are also B2T trials,
  the conversion rebuilds B2T's features to 6e-4 z.
- **Normalisation:** each trial is z-scored against itself and the previous 9 trials, clipped at ±10. It isn't
  "the preceding 20 trials", which DESIGN.md, EVAL_ABLATIONS.md and PRETRAIN_DATA.md quote.
- **Word separability of converted 2024.04.07 trials** (7 words, chance 14%, linear, cross-validated): attempted
  96%, mouthed 89%, listening 77%, imagined 22–43%, reading 28%.
- **Open:**
  - Normalisation across behaviours: each block holds one behaviour, so B2T's rule normalises each behaviour
    against itself, which removes up to ±0.28 z per array.
  - Matching processing is proven only for 03.03.
  - No encoder has been run on these 4 s single-word trials yet.

**Phase 1: core (~1–2 weeks, ~15–25 GPU-h, inference plus small probe and SAE training):** I1, I3, I5, L1–L3,
B1. Updated by Phase 0:
- L1 and L2/L3 go ahead, with AR first.
- Diffusion gets a one-word-masked layout before any AR vs diffusion claim.
- I2 is replaced by an alignment check on day025.
- B2 needs the normalisation decision.

**Phase 2: if Phase 0 allows:** I2 (needs the overlap and an inversion model), I4, B2, L4.

No new decoder training is needed.

### 6c. Phase 1, batch 1 rules (fixed 2026-11-04, before any run)

The user approved Phase 1 on 2026-11-04 ("start").

**Part I** (agent; rules recorded in its report and folded in here when done):
- I0: layer-wise phoneme probes.
- I1: articulatory RDM correlation, Holm-corrected Mantel tests, and CIs against the raw input.
- I3: coarticulation, measured as bits beyond a current-phoneme baseline.

**Day-25 timing check** (agent). Arm A's word timing counts as usable at 300 ms resolution if both hold on the 279
microphone-timed trials:
- the median absolute onset error is ≤ 150 ms;
- ≥ 80% of word centres fall inside the microphone interval ± 100 ms.

**LLM side** (`scripts/mechinterp_llm_phase1.py`, GPU host 2).
- **Trials:** 128 BIT-val trials (seed 1), drawn from those not in Phase 0's 64.
- **Runs:**
  - AR: A_ssl_s42, B_ssl_s42 / s43 / s44, C_ssl_l14_b1024_s42.
  - Diffusion: A_ssl_aero-1-audio-diffusion_s42, B_ssl_aero-1-audio-diffusion_s42 / s43,
    C_ssl_aero-1-audio-diffusion_s42.
- **Fair diffusion layout.** To score word k, every target token from word k onwards is masked and the earlier
  ones are clean, so each word sees the same text context as in AR teacher forcing. Each word gets its own forward
  passes.
- **R1, occlusion (as Phase 0).** Score affected words only, with a 3-frame window and the same thresholds.
  - Claim "AR reads brain-dependent words time-locked" only if B AR passes in all three seeds.
  - Claim the same for diffusion only if B diffusion passes in both seeds, under the fair layout.
  - An AR vs diffusion difference (paired by trial) is claimed only if its CI excludes 0 for the s42 pair and has
    the same sign for the s43 pair.
  - Arms A and C (one seed each) are descriptive.
- **R2, logit lens (as Phase 0):** per run, plus the offset profiles.
- **R4, vocabulary rank at layer 0.** At each word's own frames, the rank of its first token among the whole
  vocabulary, through the final norm and LM head applied to the LLM's neural input. Statistic: the top-10 rate,
  with the permutation null. Claim "the soft tokens sit near the spoken word's embedding" for a run if the excess
  has a CI above 0. Ranks at layers 4–28 (every 4th) are descriptive.
- **R3, word transplant (B AR s42–s44, B diffusion s42–s43).**
  - **Recipient words:** words whose log p drops by ≥ 0.1 nats when their own frames are mean-ablated.
  - **Donors** (seeded, from other BIT-val trials):
    - the same word string (when one exists);
    - a different word d, within ±30% of word k's frame count;
    - a third word w, different from both, also length-matched.
  - **Patch:** word k's frame span is replaced at the LLM's neural input by the donor word's frame span, and the
    sequence length follows the donor.
  - **R3a, identity transfer.** Let LO = log p(d | sentence with d in place of k) − log p(k | original sentence).
    Transfer = LO(d's frames) − LO(w's frames). The rule passes if the mean transfer has a trial-cluster bootstrap
    CI above 0.
  - **R3b, preservation.** The drop in log p(k) under a same-word patch is smaller than under w's frames: the mean
    difference has a CI above 0.
  - Claim "a word's identity can be transplanted with ~0.5 s of brain activity" only if R3a passes in all three B AR
    seeds; for diffusion, both seeds. The switch rate (the decoder prefers d) is descriptive.

### 6d. Phase 1 results

**Day-25 timing check: fails its rule, by a constant lead** (`results/mechinterp/phase1/alignment_day025.{md,json}`;
`ops/mechinterp/alignment_day025.py`). On 279 microphone-timed trials (1,186 words, all BIT train), arm A's word
onsets lead the microphone by a median of 520 ms (|error| 520 ms [510, 530]; the rule allows 150). 85% of word
centres fall within ±100 ms of the microphone interval (the rule needs 80%).
- **Segmentation is right; only the position is offset.** Arm A gets the words, their order and the gaps between
  them (900 vs 920 ms) right. A post-hoc 500 ms shift would bring the median error to 120 ms.
- **Unresolved:** how much of the lead is real motor lead (cortex fires before sound) and how much is CTC
  placement. These are also arm A's own training trials, from the first, slow session.
- **Consequence for the wording.** Every LLM-side result is time-locked to **arm A's alignment of the neural
  data**, not to the sound. "Read when the word was spoken" becomes "read from the frames arm A's alignment gives
  the word (about 0.5 s before its sound on day 25)".
- **Internal check:** the AR decoder's occlusion evidence sits on these frames, not one word later. The Phase 0
  offset +1 was −0.07 nats [−0.13, −0.01], against +0.26 on the word's own frames. So the decoders and arm A agree
  on where each word is in the neural data.

**Part I, encoder representations** (agent; local job 161 and local job 162; `results/mechinterp/phase1/part1/part1.{md,json}`
with `reading.md`; code `src/bit_experiments/mechinterp_part1.py`, `scripts/mechinterp_part1.py`, 13 tests). It
covers 121 representations: 13 encoders × 9 layers, plus the input, arm A's posterior and the two LEACE outputs. The
features are copied to `data/processed/mechinterp_features/` (gitignored).
- **I0, phoneme bits at the output** (39 classes, majority 8.4%):
  - input 1.55 (34%), SSL 1.40;
  - arm A 3.75–3.83 (79%);
  - B and C 2.2–2.4 (48%);
  - C Stage 1 0.90, the lowest of any trained encoder, which falls from layer 4.
- **I1, articulatory geometry: passes in 119 of 121.** Only the two LEACE outputs fail (r 0.08 / 0.04).
  - At the output, every encoder except arm A's CTC encoder sits below the input's r of 0.50; B and C are at
    0.25–0.30. The read-in (layer 0) sharpens the layout in A, B and C diffusion.
  - In B and C the drop is the vowel/consonant split collapsing (0.47 → 0.12–0.19), while the articulatory order
    within consonants rises (0.22 → 0.37–0.39, CIs exclude 0).
- **The objective sets the geometry, not the decoder.** The output RDMs of B AR, B diffusion, C AR and C diffusion
  agree at 0.95–0.97, seeds included; arm A's agrees with B at only 0.42–0.52. B AR seeds differ by ≤ 0.044 bits.
- **I3, coarticulation: passes everywhere, but it's weak evidence.**
  - The raw input carries next / previous / next+1 phonemes at 0.54 / 0.13 / 0.33 bits beyond the bigram.
  - At layers ≥ 1 this is context mixing by full-trial attention, not articulation.
  - Even at the input, a lag between the labels and the neural code could produce it, and the day-25 check shows
    the labels are offset from the sound. So I3 doesn't establish articulatory coarticulation.
- **LEACE removes the frame's own phoneme but not its neighbours.** The erased encoders sit at 0.03–0.04 bits for
  the own phoneme, yet keep 52–73% of the frozen encoder's next / next+1 / previous information. This is a likely
  mechanism for earlier findings: sentence-level sound survived LEACE, and the decoders still worked after erasure
  (+16 / +11 pp).
- **Caveats:**
  - The bias-corrected bootstrap was chosen after a 150-trial smoke; percentile intervals change 4 of 120 verdicts,
    none at an output layer.
  - Best layers are descriptive.
  - Convergence wasn't logged.

**LLM side** (host-2 job 396, 4 h 44 min; `results/mechinterp/phase1/llm/phase1_llm.{md,json}`, with raw matrices and
`transplant.json` per run). 128 new BIT-val trials, 811 words. All reference checks passed (AR exact; diffusion
within 0.6 nats of sentence totals of 37–150 nats), and the noise floor was 0. Verdicts by the §6c rules:
- **R1: AR passes in all three B seeds, so the claim holds.** When a word depends on the neural input, the AR
  decoder reads it from the frames arm A's alignment gives that word. Specificity excess +0.24 [0.16, 0.32],
  +0.37 [0.25, 0.50], +0.29 [0.19, 0.39]; peak hit 0.72–0.79 against a null of 0.16.
- **R1: B diffusion fails in both seeds, even with the fair layout.** Specificity +0.04 [−0.17, 0.20] and
  +0.05 [−0.12, 0.20].
  - Its peaks still usually land on the word's own frames (0.61 / 0.46 vs 0.15–0.17), but the mean evidence is
    spread across the sentence. Seed 43 also reads word k from the previous word's frames
    (+0.24 [0.08, 0.43]); seed 42 doesn't.
  - **The AR vs diffusion difference is claimed.** Paired, AR is more time-specific: +0.20 [0.02, 0.41] for the s42
    pair, +0.29 [0.13, 0.45] for s43.
- **R1 in arms A and C (one seed, descriptive): all four decoders pass.** A diffusion is the most specific of all
  nine (+0.57 [0.40, 0.73], peak 0.93), then C AR +0.38, A AR +0.44, C diffusion +0.24. So the diffusion decoder
  that fails is the one in arm B, where the encoder was trained jointly with diffusion and never saw phoneme or
  sentence-alignment training.
- **R3: a word's identity transplants with its frame span, and the claim holds for both decoders.**
  - Transfer is +14.5 to +15.1 nats in the three AR seeds and +16.3 / +17.8 in the two diffusion seeds, every CI far
    above 0.
  - Pasting another word d's span over word k makes the decoder prefer d in 64–76% of pairs (AR) and 78–80%
    (diffusion). With a third word's span it's 11–22%; with no patch, 2–6%.
  - Preservation passes in all five: with the same word's span from another sentence, the median drop in log p(k) is
    0.00 nats, against 9–13 with a third word's.
  - **Scale:** 378–458 pairs per run. Spans are arm A's word segments, a median of 14 frames (1.4 s, IQR 1.1–1.9 s),
    not the ~0.5 s the rule text guessed.
  - **Donors are almost all from other recording days** (2–4% same day). So the code carries a word's identity
    across sessions.
- **R2, logit lens:** passes in 8 of 9 runs.
  - B AR s43 fails only the 3-consecutive-layer criterion; its layer 0 is still strongly time-locked (+1.13 z).
  - Layer 0 is time-locked to the word in every run (+0.91 to +1.40 z).
  - Middle layers show the next word at word j's frames in all nine runs (offset −1: +0.4 to +0.8 z).
  - At layer 28, AR shows mostly the next word and diffusion the previous one (descriptive).
- **R4, vocabulary rank at layer 0: passes in 8 of 9 runs**; B AR s43 fails (median rank 32,072).
  - **Diffusion's neural input sits much closer to the word's embedding** than AR's, in every arm. Top-10 rate is
    10–14% for B / C diffusion against 2–6% for AR, and the median rank of the spoken word's first token is 256–1,024
    against 4,796–25,017 (A diffusion is 6,132).
  - **At layer 28 the diffusion decoders rank the spoken word high at its own frames:** median rank 24 for C
    diffusion and 44 for A diffusion; top-10 0.40 / 0.33 against nulls of 0.14.
- **Reading so far.** Both decoders read word identity from a local stretch of neural activity, and it transplants
  across sentences and days. The AR decoder reads each word from its own stretch. The arm B diffusion decoder also
  uses frames from elsewhere in the sentence, even though its neural input looks more like word embeddings. All of
  it is time-locked to arm A's alignment of the neural data (§6d, day-25 check).

### 6e. Phase 1, batch 2 rules (fixed 2026-11-05, before any run)

The user approved batch 2 on 2026-11-05 ("go"). Code: `scripts/mechinterp_llm_batch2.py`, run on GPU host 2.
- **Trials:** the same 128 BIT-val trials as batch 1.
- **Runs:** batch 1's nine, plus B diffusion s44 (finished 2026-11-05).
- **Who carries claims:** only the B runs, i.e. three AR seeds and three diffusion seeds. A claim for a decoder type needs
  all three of its seeds.
- **AR vs diffusion differences:** paired by trial, the CI must exclude 0 for the s42 pair, and the s43 and s44 pairs
  must have the same sign.
- **Arms A and C** are descriptive.

**Part P: layer-wise patching (where word identity leaves the neural positions).**
- **Patch points:** the residual stream entering decoder layer L, for L = 0, 2, …, 26, plus the last layer's output
  (L = 28). L = 0 is the LLM's neural input, where batch 1 transplanted.
- **Pairs:**
  - Recipient words are chosen as in R3: words whose own-span mean-ablation costs ≥ 0.1 nats.
  - Donors are drawn, seeded, from other val trials and have exactly the same frame-span length, so positions align
    and a residual can be swapped at any layer:
    - d, a different word;
    - w, a third word different from both.
  - Same-word donors of the same length, where one exists, are used for the S curve only (descriptive).
- **Batching:** every batch carries the clean recipient forward as row 0, plus one row per patch layer.
- **Conditions:**
  - **S(L), span swap.** The span's residual at layer L is replaced by the donor span's residual at layer L, taken
    from the donor's own forward. S(0) is the input transplant, whose transfer is T0.
  - **R_span(L), R_other(L), R_all(L), restore.** First the input transplant (the span becomes the donor's neural
    tokens). Then at layer L, the clean residual is copied back from row 0 onto, respectively:
    - the span;
    - every other neural position;
    - all neural positions.
- **Score:** transfer = LO_d − LO_w per condition and layer, as R3a (fair layout for diffusion). Fractions divide by the
  run's mean T0:
  - **R_all(L) / T0:** the share of the identity effect already off the neural positions (on the prompt's end and the
    text) before layer L.
  - **(R_span(L) − R_all(L)) / T0, "spread":** the share sitting in *other* neural positions at layer L.
  - **S(L) / T0:** the share the span's own layer-L state can still move.
- **Checks:** if any fails, stop and report.
  - **Self-swap:** in the first 3 pairs, patching the recipient's own stored residuals at every sweep layer into both
    the original and the substituted sentence changes the scores by ≤ 0.25 nats. This tests that residuals at neural
    positions don't depend on the target text.
    - *Amended 2026-11-05, after the plumbing smoke (host-2 jobs 405/406, 2 trials, B AR s42 + B diffusion s42) and before the
      real run.* The limit was 0.1 nats. The smoke's deviations were 0 in some pairs and up to 0.15 nats in others,
      in steps of 1/64 nat. That is bf16 noise from injecting states stored in a forward of a different shape (one row,
      own text) into a 16-row batch, about 1% of the smoke's T0 (9–10 nats).
    - Every other check came out at exactly 0.00 nats.
    - The smoke's 18 pairs aren't read as results.
    - *Amended again 2026-11-05, after the first full run stopped and before any of its output was read.*
      - **What happened:** host-2 job 407 finished B AR s42 and s43, then stopped at B AR s44's first pair (0.30 nats at
        layers 12 and 16 on the substituted sentence).
      - **Diagnostic (host-2 job 408, `ops/mechinterp/selfswap_diag.py`, B AR s44, 3 trials):**
        - The residuals at the neural positions are identical (relative difference 0.0 at every patch point) between
          one-row forwards with the original and the substituted sentence. So text independence, which this check was
          for, holds exactly.
        - The same trial differs by ~0.5% between a 1-row and a 16-row forward (bf16 batch shape). That moves word
          scores by up to 0.30 nats, mostly for low-probability words.
      - **New check:** text independence is tested directly. On the first 3 pairs, the residuals from one-row forwards
        with the original and the substituted sentence must agree to a relative difference ≤ 1e-6.
      - **The self-swap becomes the S curve's reported noise floor,** with an abort only above 1 nat. Misplaced
        positions would cost several nats; T0 is ~10–15 nats.
      - **Only S uses stored states.** The restore conditions and Part N copy from row 0 of the same forward, so the
        claims (P1, P2, N1, N2) never touch them.
      - **The run restarted from scratch** (all ten runs, one code version). The partial output was moved aside
        unread.
  - **Restore at the input:** R_span(0) and R_all(0) undo the transplant, so |mean transfer| ≤ 0.05 nats. Restoring
    the other positions at the input changes nothing, so mean |R_other(0) − S(0)| ≤ 0.05 nats.
  - **Swap at the output is a no-op:** S(28) has |mean transfer| ≤ 0.05 nats.
  - **Restore at the output equals the input transplant:** the mean |R_x(28) − S(0)| per pair is ≤ 0.05 nats.
- **P1, readout depth.**
  - The readout layer is the first sweep layer where R_all / T0 ≥ 0.5, with a trial-bootstrap CI. It is descriptive per
    run.
  - **Claim** "AR and diffusion move word identity off the neural positions at different depths" by the pair rule,
    applied to the per-trial mean R_all / T0 over layers 2–26.
- **P2, spread inside the LLM.**
  - The statistic is the per-trial mean spread over layers 2–26, with a trial-bootstrap CI.
  - **Claim** "the LLM moves word identity into other neural positions" for a decoder type if, in all three B seeds,
    the CI is above 0 and the mean is ≥ 0.10.
  - **Claim** "B diffusion spreads more than B AR" by the pair rule.
- **P3, the S curve:** descriptive. It reports the layer where S / T0 first falls below 0.5, and the same-word curve.

**Part N: neighbour test (why B diffusion's occlusion evidence is spread).**
- **What batch 1 already shows.** This is batch 1's occlusion data, read descriptively before these rules were written.
  Numbers are mean drops per 3-frame window on affected words, seeds 42 / 43.

  | | Own frames | Previous word's frames | Next word's frames |
  |---|---|---|---|
  | B diffusion | +0.13 / +0.20 | +0.04 / +0.27 | −0.16 / −0.11 |
  | B AR | +0.31 / +0.39 | +0.11 / +0.14 | −0.02 / −0.06 |

  Two readings fit. Either the previous word's frames carry information about word k, or they serve as an anchor that
  must match the text the decoder was given.
- **Words:** k ≥ 1, affected as R3 (own-span ablation ≥ 0.1 nats). Word k − 1 must have both a same-word donor and a
  different-word donor, each with exactly the same span length, so word k doesn't shift.
- **Conditions:** each is the drop in log p(k) from clean.
  - **Δown:** own span mean-ablated.
  - **Δprev:** previous span mean-ablated.
  - **Δprev_same / Δprev_diff:** previous span replaced by the same-word donor or by the different-word donor.
  - **Next span:** the same three conditions, descriptive.
- **Layouts:**
  - AR: teacher forcing.
  - Diffusion: the fair layout (as batch 1), and a one-word-masked layout where only word k's tokens are masked and every
    other target token is clean.
- **N1, "the previous word's frames carry information about word k":** mean Δprev_same has a trial-cluster CI above 0.
- **N2, "the previous word's frames act as an anchor that must match the text":** mean (Δprev_diff − Δprev_same) has a
  CI above 0.
- **When a claim holds:** for a decoder type, only if it passes in all three B seeds (fair layout for diffusion).
  - N1 and N2 can both hold.
  - The one-word-masked layout and arms A and C are descriptive.
  - AR vs diffusion on N1 and N2 follows the pair rule.

### 6f. Phase 1, batch 3 rules: B1, per array (fixed 2026-11-05, before any run)

The user said on 2026-11-05: "just keep going with experiments". The arrays are those of `configs/eval_ablations.yaml`,
each with 64 electrodes and so 128 input features (threshold crossings + spike-band power): v6v (ventral 6v), a4
(area 4), 55b, and d6v (dorsal 6v). All timing is relative to arm A's alignment (§6d, day-25 check).

**B1a, when each array carries phoneme information** (`scripts/mechinterp_b1_timing.py`, Mac CPU).
- **Data:**
  - BIT-val, 713 trials, input features as the encoder sees them (smoothed, 20 ms bins), from `mechinterp_features/input`.
  - Targets are the labelled non-SIL 100 ms frames, 39 classes.
  - Only frames with a full ±1 s of data on both sides are used, so every lag scores the same frames.
- **Predictor:** one array's mean over a 100 ms window (5 bins, 128 features) starting ℓ ms after the frame's start,
  for ℓ = −1000, −960, …, +1000 (51 lags).
- **Probe:**
  - Part I's linear multinomial probe: 5-fold cross-validation by trial.
  - L2 is chosen inside each training fold at ℓ = 0 and kept for every lag of that array.
  - The output is information in bits per frame per lag.
- **Timing statistic:** the half-max centroid, i.e. the bits-weighted mean lag over the lags whose bits are at least half
  the array's peak.
- **CIs:** trial bootstrap over per-trial held-out sums, 2,000 draws, shared across arrays so array differences are
  paired.
- **Rule (primary contrast, fixed in advance):**
  - Claim "55b carries phoneme information earlier than ventral 6v" if the centroid difference 55b − v6v has a CI below
    0.
  - Claim "later" if the CI is above 0.
  - The other five array pairs, peak lags and peak bits are descriptive.

**B1b, which array's activity carries the word identity the decoder uses** (`scripts/mechinterp_b1_transplant.py`,
GPU host 2, after batch 2).
- **Pairs and donors:** the same 128 trials and exact-length donors (d, w) as batch 2. Recipient words cost ≥ 0.1 nats
  when their span is mean-ablated at the LLM's input, as in batch 2.
- **Transplant:** at the raw input, before the encoder (20 ms bins of word k's frame span). One array's 128 channels at
  a time are replaced by the donor's (5 conditions: v6v, a4, 55b, d6v, and all four together). The encoder then
  runs as usual.
- **Score:** transfer = LO_d − LO_w per condition, as R3a (fair layout for diffusion), with a trial-cluster bootstrap.
- **Claims** (B runs; arms A and C are descriptive):
  - "The decoder reads word identity from array X": X's mean transfer has a CI above 0 in all three B seeds of a decoder
    type.
  - "Array X carries more of it than array Y" (any pair): the per-pair difference has a CI excluding 0, with the same
    sign, in all three seeds of a type.
  - Share of the all-arrays transfer: descriptive.

### 6f2. Phase 1, batch 4 rules: B2, Kunz behaviours (fixed 2026-11-05, before any run)

**Normalisation.** The user wasn't asked again, given "just keep going". Every claim must hold under both of check 0d's
normalisations (§7 of `results/mechinterp/phase0/kunz_compat.md`):
- `b2t`: per file, the encoders' own input distribution;
- `ref`: one scale, from the attempted file's statistics.

**Data.**
- T15 2024.04.07 isolated files, converted with `ops/mechinterp/kunz_to_b2t.py`. There are 7 behaviours × 7 words;
  DO_NOTHING trials are excluded.
- **Active behaviours** (attempted, mouthed, imagined1stMotor, imagined1stAuditory, imaginedListening): the B2T window,
  scored on the go-period frames.
- **Passive behaviours** (listening, reading): the delay_go window, scored on the delay frames, because the stimulus
  plays during the delay.

**Representations** (final encoder layer):
- SSL;
- A_ctc, plus its own CTC posterior;
- the encoders of A_ssl_s42, A diffusion, B AR s42–s44, B diffusion s42–s44, C AR, C diffusion and C_stage1;
- the input, for M2.

**M1, zero-shot phoneme evidence.** No Kunz label is used to fit anything.
- **Probe:** per encoder, a 40-class linear probe (39 phonemes + SIL; Part I's code, L2 chosen on an inner trial split),
  fit on all labelled BIT-val frames.
- **Score for word w:** the mean, over w's phonemes, of the log of the probe's posterior averaged over the trial's
  frames, minus the same quantity averaged over every trial of the behaviour. The scorer predicts the highest-scoring
  word.
- **Dictionary (CMU):** ban B AE N, choice CH OY S, day D EY, feel F IY L, kite K AY T, though DH OW, were W ER. The 7
  phoneme sets are disjoint.
- **Statistic:** accuracy per encoder × behaviour (chance 1/7), with a trial-bootstrap CI and a 1,000-shuffle
  cue-permutation p.
- **Claims:**
  - "Encoder E's attempted-speech phoneme code is active in behaviour X": the CI is above 1/7 under both normalisations.
  - "This holds for arm B": all six B encoders pass for X.

**M2, word decoding with labels (descriptive unless stated).**
- **Model:** a 7-way multinomial LR on the window-mean features. Inputs are the encoder's 384 dims or the input's 512
  features. 10-fold stratified CV; L2 is chosen inside each training fold.
- **Within behaviour:** accuracy per representation × behaviour.
- **Encoder vs input claim:** "the encoder keeps more (or less) word information than its input in behaviour X" if the
  paired difference has a CI excluding 0 under both normalisations, in all six B encoders, with the same sign.
- **Transfer:** trained on all attempted trials, tested on each other behaviour.

**Limits:**
- One session.
- 4 s single-word trials, unlike the 15–22 s sentences the encoders were trained on.
- The isolated collection was not in the SSL corpus.
- B2T's per-file z-scoring removes level differences between behaviours (up to ±0.28 z).

### 6g. Batch 3 results

**B1a: 55b carries phoneme information earlier than ventral 6v, so the rule's claim holds** (local job 163, 4 min;
`results/mechinterp/phase1/b1/timing.{md,json}`).
- **Data:** 62,334 frames from 713 BIT-val trials. A 40-trial plumbing smoke ran first; the rule didn't change after it.
- **Primary contrast:** the half-max centroid difference 55b − v6v is −148 ms [−166, −116].
- **Per array:**

  | Array | Peak bits | Peak lag | Centroid | Reaches half its peak at | Falls below half at |
  |---|---|---|---|---|---|
  | v6v | 1.00 | +40 ms | −11 ms [−41, −8] | −520 ms | +480 ms |
  | a4 | 0.73 | 0 ms | −11 ms [−29, +5] | −520 ms | +480 ms |
  | 55b | 0.64 | 0 ms | −159 ms [−179, −140] | −760 ms | +400 ms |
  | d6v | 0.24 | 0 ms | +33 ms [+13, +52] | −320 ms | +400 ms |

  Every array peaks at the frame itself. 55b's information rises ~240 ms earlier than ventral 6v's and area 4's, and
  falls ~80 ms earlier. At −800 ms 55b still holds 49% of its peak, against 33% for v6v.
- **Descriptive differences:**
  - Ventral 6v and area 4 match (0 ms [−30, +18]).
  - Dorsal 6v is the latest and carries the least (v6v − d6v −44 ms [−77, −25]).
- **Limits:**
  - Timing is relative to arm A's alignment, which leads the microphone by ~0.5 s on day 25. The input smoothing is the
    same for every array, so it doesn't bias the comparison between arrays.
  - The curves are ~1 s wide. Neighbouring phonemes are correlated, so activity about an earlier phoneme also predicts
    the current one. The same is true for every array.
  - A phoneme probe can't tell anticipation (planning the coming sound) from a slower code that also covers earlier
    sounds.
  - Single participant.
- **Relevance:** 55b, the array outside the core speech-motor strip, carries less phoneme information than ventral 6v
  (0.64 vs 1.00 bits), and carries it earlier. For aphasia placement, this fits 55b holding a planning-stage signal,
  which B1b tests on the decoder side.

**B1b: both decoders read word identity from ventral 6v, 55b and area 4; ventral 6v and 55b carry the most and don't
differ** (smoke host-2 job 410, 2 trials, ok; full run host-2 job 411, 27 min; `results/mechinterp/phase1/b1/transplant.{md,json}`).
- **Transfer per array (nats, trial-cluster CI; share of the all-arrays transfer).** 366–511 pairs per run.

  | Run | v6v | a4 | 55b | d6v | All four |
  |---|---|---|---|---|---|
  | B AR s42 | 2.55 [1.99, 3.11]; 0.21 | 1.65 [1.17, 2.14]; 0.14 | 2.49 [1.91, 3.07]; 0.20 | 0.28 [0.11, 0.46]; 0.02 | 12.20 |
  | B AR s43 | 1.88 [1.29, 2.50]; 0.16 | 1.09 [0.58, 1.62]; 0.09 | 2.30 [1.75, 2.85]; 0.19 | 0.21 [0.03, 0.40]; 0.02 | 11.91 |
  | B AR s44 | 2.47 [1.82, 3.16]; 0.21 | 1.31 [0.78, 1.84]; 0.11 | 2.33 [1.78, 2.88]; 0.20 | 0.30 [0.11, 0.52]; 0.03 | 11.85 |
  | B diff s42 | 2.83 [2.25, 3.45]; 0.21 | 1.26 [0.70, 1.85]; 0.09 | 2.77 [2.01, 3.53]; 0.20 | 0.23 [−0.01, 0.46]; 0.02 | 13.67 |
  | B diff s43 | 3.02 [2.39, 3.65]; 0.21 | 1.16 [0.65, 1.68]; 0.08 | 2.09 [1.40, 2.78]; 0.15 | 0.31 [0.09, 0.53]; 0.02 | 14.08 |
  | B diff s44 | 2.77 [2.24, 3.36]; 0.20 | 1.17 [0.65, 1.68]; 0.08 | 2.30 [1.73, 2.86]; 0.16 | 0.30 [0.12, 0.50]; 0.02 | 14.13 |

- **"Reads from array X":**
  - AR: all four arrays (d6v only just: 0.21–0.30 nats).
  - Diffusion: v6v, a4 and 55b. d6v fails, because diffusion s42's CI touches 0 (0.23 [−0.01, 0.46]).
- **"Array X carries more than Y", the same in all three seeds of both decoder types:** v6v > a4, v6v > d6v, 55b > a4,
  55b > d6v and a4 > d6v. v6v vs 55b is not different (one seed of six excludes 0). So v6v ≈ 55b > a4 > d6v, the same
  order as the eval-time array drops (+21.9, +21.0, +10.6, +1.3 pp test WER for B diffusion s42).
- **Descriptive:**
  - **The arrays add up to only about half the whole.** Single-array transfers sum to 46–57% of the all-arrays
    transfer in the B runs. The decoder needs the arrays to agree.
  - **Arm A's phoneme encoder needs that agreement more.** Single arrays move 0.9–1.3 nats (v6v, 55b) and ≤ 0.4 nats
    (a4, d6v), summing to 16–17% of the whole. Arm C sits with B (41–46%).
  - **Against B1a:** 55b holds fewer linearly readable phoneme bits than v6v (0.64 vs 1.00) and than a4 (0.73), yet a
    55b transplant moves the decoder's word choice as much as v6v's and more than a4's. So the decoders use 55b for
    more than its frame-level phoneme content. It could be word-level or earlier, planning-stage information; B1a's
    probe is linear and per frame, so this is a lead, not a claim.
  - Switch rates (the share of pairs whose transplant moves the decoder toward the donor's word) are 0.84–0.95 for v6v,
    a4 and 55b, and 0.66–0.70 for d6v.

**B2: arm B's attempted-speech phoneme code is active, zero-shot, in mouthed speech, imagined listening and passive
listening, but not reliably in imagined speaking or silent reading.**
- **Jobs and files:**
  - Kunz conversion on the Mac (`ops/mechinterp/convert_kunz.sh`; 1,360 trials per normalisation, 1,180 with a word).
  - Encoder pass host-1 job 105 (CPU, 1 min). host-1 jobs 103/104 failed on plumbing (macOS `._` files, a `savez` key) before
    computing anything.
  - Analysis local job 164 (10 min); `results/mechinterp/phase1/b2/b2.{md,json}`.
  - Diffusion s44's BIT-val features: host-1 job 102.
- **What was on screen:** listening was audio only, with no text (Kunz readme). Reading was text only. Active
  behaviours showed the text during the delay and are scored on the go period.

**M1 (zero-shot).** The probe was trained only on copy-task sentence frames; chance is 0.14. Accuracy ranges across the
six B encoders, b2t / ref normalisation:

| Behaviour | B encoders (b2t / ref) | Lowest CI bound | Arm-B claim |
|---|---|---|---|
| Attempted | 0.86–0.94 / 0.81–0.93 | | holds |
| Mouthed | 0.78–0.81 / 0.69–0.75 | | holds |
| Imagined listening | 0.31–0.37 / 0.29–0.35 | 0.22 | holds |
| Passive listening | 0.26–0.36 / 0.30–0.36 | 0.19 | holds |
| Imagined motor | 0.23–0.29 / 0.18–0.22 | 0.13 (diffusion s43, ref) | fails |
| Imagined auditory | 0.20–0.26 / 0.20–0.24 | 0.14 (AR s43, ref) | fails |
| Reading | 0.16–0.21 / 0.16–0.23 | 0.10 | fails |

- **References:**
  - SSL encoder: 0.78 / 0.76 attempted, 0.23 / 0.23 imagined listening, 0.34 / 0.32 listening.
  - Arm A's CTC head, used directly: 0.95 attempted, 0.30 / 0.21 imagined listening, 0.29 / 0.27 listening.
- **Reading.** The code a decoder trained on attempted sentences reads also responds to *heard* words and to imagined
  hearing, more weakly (about a third of trials right against a seventh by chance). It doesn't respond reliably to
  imagined speaking.
- **Caveats:**
  - One session, single-syllable words, 20–30 trials per word and behaviour.
  - Imagined motor and imagined auditory miss narrowly, under the `ref` normalisation only.

**M2 (supervised, descriptive).** No "encoder vs input" claim holds in any behaviour. B encoders keep about what the input
has:
- imagined motor 0.38–0.40 vs input 0.36 (b2t);
- listening 0.62–0.68 vs 0.69;
- reading 0.26–0.32 vs 0.34.

**Arm A's encoders lose the non-overt information that the input, SSL, B and C keep.** The pattern is the same under
both normalisations (descriptive; no rule was set for arm A):

| Behaviour | A encoders (b2t / ref) | Input (b2t / ref) |
|---|---|---|
| Imagined motor | 0.23–0.26 / 0.20–0.22 | 0.36 / 0.37 |
| Listening | 0.51–0.52 / 0.41–0.46 | 0.69 / 0.76 |
| Reading | 0.14–0.15 / 0.10–0.19 | 0.34 / 0.34 |
| Attempted | 0.99–1.00 | 0.96 / 0.99 |
| Mouthed | 0.91–0.93 | 0.86 / 0.91 |

So phoneme CTC training specialises the encoder to overt articulation. Training through the LLM (B, C) doesn't. That
matters for aphasia, where overt articulation is the missing signal.

**Transfer from attempted speech (descriptive).**
- B encoders reach 0.40–0.47 (b2t) for imagined listening, against the input's 0.32 and arm A's 0.25–0.29. Under `ref`
  the range is wider: 0.20–0.39 against the input's 0.23.
- Listening: 0.38–0.46 (b2t) against 0.34.

### 6h. Batch 2 results

host-2 job 409, all ten runs, 4 h 21 min (12–52 min per run, peak ≤ 22.4 GiB);
`results/mechinterp/phase1/batch2/batch2.{md,json}`, per-run `patch.json` / `neighbour.json`, `donors.json`.

**Checks: all pass in all ten runs.**
- Text independence: relative difference 0.0.
- Restore at the input and output, and the no-op at the output: within 0.05 nats.
- Self-swap noise floor of S: median 0.00–0.01 nats, max 0.06–0.38 nats, against T0 of 13–25 nats.

**Part P: word identity stays in its own span until layers ~18–26, then the text reads it, the same way in AR and
diffusion.**
- **Per run** (fractions of T0, mean over layers 2–26; readout = first layer where R_all / T0 ≥ 0.5):

  | Run | Pairs | T0 (nats) | Readout layer | S half layer | Text side | Spread | In span |
  |---|---|---|---|---|---|---|---|
  | B AR s42 | 376 | 13.6 | 24 | 20 | 0.12 | 0.002 | 0.93 |
  | B AR s43 | 452 | 14.6 | **28** | 20 | 0.02 | 0.007 | 1.01 |
  | B AR s44 | 398 | 13.9 | 24 | 20 | 0.14 | 0.016 | 0.90 |
  | B diff s42 | 372 | 16.1 | 24 | 20 | 0.13 | 0.016 | 0.89 |
  | B diff s43 | 432 | 17.6 | 24 | 18 | 0.13 | 0.024 | 0.88 |
  | B diff s44 | 511 | 17.4 | 24 | 16 | 0.13 | 0.015 | 0.86 |
  | A AR / A diff | 637 / 700 | 19.8 / 25.1 | 24 / 24 | 20 / 20 | 0.18 / 0.17 | 0.040 / 0.013 | 0.84 / 0.84 |
  | C AR / C diff | 369 / 499 | 13.1 / 16.3 | 24 / 24 | 20 / 16 | 0.14 / 0.13 | 0.012 / 0.019 | 0.92 / 0.88 |

- **P1, readout depth: no claim.** AR − diffusion in mean R_all / T0 is −0.007 [−0.025, +0.009] for s42, so the pair
  rule fails. The s43 pair (−0.106) is driven by one AR seed.
  - In every run except B AR s43, R_all / T0 is ~0 up to layer 18, then 0.14–0.27 at 20, 0.53–0.73 at 24, and
    0.66–0.85 at 26. The reading happens in layers 18–19, 22–23 and 26–27.
  - **B AR s43 reads late:** R_all / T0 is 0.01 at layer 20, 0.05 at 24 and 0.13 at 26, so ~87% of the word's effect
    reaches the text only in the last two layers. This is the same seed that failed batch 1's R2 (3-layer criterion)
    and R4 (median rank 32,072). Its config differs from s42/s44 only by the seed, and it's the best AR seed by WER
    (28.3%). So seeds of one configuration can learn different readout depths (descriptive).
- **P2, spread inside the LLM: no claim for either decoder type.** Spread is 0.002–0.024 of T0 in the B runs, far under
  the 0.10 bar. The diffusion − AR pair also fails: +0.014 [+0.008, +0.020], +0.017, then −0.001 for s44.
  - In-span shares are 0.86–1.01, and the restore curves add up (additivity 0.99–1.04). The donor word's identity isn't
    copied into the other neural positions. It waits in its own span until text positions read it.
- **P3, the S curve (descriptive): diffusion's span states depend more on their sentence in the middle layers.**
  - S / T0 at layer 16: AR 0.74 / 0.80 / 0.75, diffusion 0.69 / 0.65 / 0.47. Its half layer: AR 20 in all seeds,
    diffusion 20 / 18 / 16; C diffusion 16.
  - The span's own state at layer L, taken from the donor's forward, moves the decoder less than the same word's input
    tokens do, and this shortfall starts earlier under diffusion.
  - **Same-word swaps say the same:** swapping in the same word's layer-L state from another sentence moves log p by at
    most 0.35 nats at layers 0–10 in every run, against 9–14 nats lost for a third word (B runs).
    - At layers 14–18 the same-word swap costs AR ≤ 0.2 nats (s42 / s44 ≤ 0.07), and diffusion 0.2 (s42), 0.7–0.9
      (s43) and 1.0–1.4 nats (s44).
    - With P2's near-zero spread, this reads as context flowing *into* a diffusion span from its neighbours, not
      identity flowing *out* of it.

**Part N: the previous word's frames act as an anchor for both decoders and carry no extra information about word k.**
Drops in log p(k), nats, trial-cluster CIs; AR teacher-forced, diffusion fair layout:

| Run | Own | Prev mean-ablated | Prev same-word | Prev diff − same | Next diff |
|---|---|---|---|---|---|
| B AR s42 | 6.50 | 0.47 | −0.02 [−0.08, +0.04] | 1.02 [0.67, 1.38] | 0.10 [−0.03, +0.22] |
| B AR s43 | 7.04 | 0.89 | −0.04 [−0.13, +0.04] | 0.99 [0.63, 1.39] | 0.01 [−0.11, +0.13] |
| B AR s44 | 6.77 | 0.70 | −0.05 [−0.11, +0.01] | 1.07 [0.63, 1.58] | 0.07 [−0.09, +0.25] |
| B diff s42 | 5.61 | 1.14 | +0.07 [−0.03, +0.19] | 1.58 [0.98, 2.22] | 0.59 [0.10, 1.15] |
| B diff s43 | 6.65 | 1.29 | +0.06 [−0.00, +0.12] | 0.59 [0.22, 1.00] | 0.27 [0.00, 0.61] |
| B diff s44 | 9.87 | 1.72 | −0.01 [−0.08, +0.07] | 0.51 [0.29, 0.74] | 0.35 [0.13, 0.57] |

- **N1, "the previous word's frames carry information about word k": fails for both decoder types.** Replacing the
  previous span with the same word from another sentence costs nothing.
- **N2, "they act as an anchor that must match the text": holds for both decoder types,** in all three seeds each. If
  the previous span shows a different word than the text, word k loses 0.5–1.6 nats.
  - "Anchor" is the rule's name for it. A mismatch could also break the decoder's alignment of text to frames, or feed
    a wrong word into its context; this test doesn't separate those.
- **AR vs diffusion: neither N1 nor N2 differs by the pair rule** (N2 AR − diffusion −0.71 [−1.66, +0.21] for s42).
- **Descriptive:**
  - Diffusion leans more on the previous span when it is ablated (Δprev / Δown 0.17–0.20, against AR's 0.07–0.13).
  - Diffusion, unlike AR, is sensitive to which word the *next* span shows: +0.27 to +0.59 nats when it's a different
    word, while AR's effect is ~0. In the fair layout the next word's text is masked too, so this isn't a mismatch with
    given text. It fits diffusion decoding word k jointly with the masked words after it.
  - The one-word-masked layout gives the same picture (N2 holds in 2 of 3 seeds; s43: 0.32 [−0.03, +0.66]).

**Reading: why batch 1 found B diffusion's evidence spread across the sentence.**
- Not because the LLM moves word identity between neural positions (P2: no spread in either decoder).
- Not because neighbouring frames carry information about word k (N1 fails).
- Both decoders check the neighbouring frames against the text (N2).
- On top of that, diffusion:
  - mixes sentence context into each span's middle-layer state (P3);
  - is sensitive to the next word's identity, as joint decoding would be.

Those two are descriptive, so the account is a lead, not a claim. The readout layers are the same as AR's.

### 6i. Phase 1, batch 5 rules: L3, which part of the encoder output carries the word identity the decoder uses (fixed 2026-11-05, before any run)

The user said on 2026-11-05: "just keep going with experiments". This is L3's subspace comparison (§4), and the causal
side of the eraser results:
- LEACE retraining cost +16.4 pp (AR) and +11.4 pp (diffusion) but left decoding far above chance.
- Erasing at decode time without retraining broke B AR (96.8% WER).

So: in the original decoders, transplant only part of a word's encoder output and see what moves the decoder's choice.
Code: `scripts/mechinterp_l3_subspace.py`, run on GPU host 2.
- **Trials, donors, recipient words:** as B1b. The same 128 BIT-val trials and exact-length d / w donors; recipients
  are words whose own-span mean-ablation at the LLM input costs ≥ 0.1 nats.
- **Where:** the encoder output h (384-d per 100 ms frame) on word k's span. The projector then runs as usual. It acts
  on each frame alone, so frames outside the span are untouched.
- **Subspaces, fitted per run** on the encoder outputs of the other BIT-val trials (all labelled frames, the eraser's
  40 classes; the 128 patch trials are excluded):
  - **full:** the whole span, h_don. This is batch 2's S(0).
  - **phon:** h_rec + (I − A)(h_don − h_rec), with A the LEACE map (`neural_ablations.leace`, rank r, expected 39). This
    is the part LEACE removes.
  - **rest:** h_rec + A(h_don − h_rec), the complement. phon and rest add up to full exactly at h.
  - **pc:** orthogonal projection onto the top r principal components of h.
  - **rand:** orthogonal projection onto a random r-dimensional subspace. Eight seeded draws are shared across runs;
    pair i uses draw i mod 8.
- **Score:** transfer = LO_d − LO_w per condition, as R3a (fair layout for diffusion), with a trial-cluster bootstrap
  (2,000 draws).
- **Checks** (stop and report if any fails):
  - The encoder plus projector, run separately, reproduce the model's own neural tokens: max |diff| ≤ 1e-3 × max |E|.
  - LEACE on the fitting frames: after A, every class mean equals the overall mean, to within 1e-3 of the features'
    mean sd.
  - **The subspace generalises to the patch trials.** A linear probe (`probes.fit_linear_probe`; train / val split of
    the fitting trials) is tested on the 128 trials' frames. After A it must be ≤ the majority rate + 2 pp. Without A,
    it must be ≥ the majority rate + 10 pp.
- **Claims** (B runs, all three seeds of a decoder type; arms A and C are descriptive):
  - **L3a, "the decoder reads word identity from outside the linear phoneme subspace":** rest's transfer CI is above
    0.
  - **L3b, "… through the linear phoneme subspace":** phon's CI is above 0.
  - **L3c, "the phoneme subspace carries more than the same number of top PCs":** the per-pair phon − pc CI is above
    0, and "less" if all are below 0.
  - **L3d, the same against a random subspace:** phon − rand.
  - **L3e, AR vs diffusion:** rest's share of the full transfer (Σ rest / Σ full), with a paired trial bootstrap, by
    the pair rule (the s42 CI excludes 0; s43 and s44 have the same sign).
- **Descriptive:**
  - every condition's share of full;
  - additivity, (phon + rest) / full (not exact, because the host's projector is an MLP);
  - the share of the squared span difference each condition moves, ||M Δ||² / ||Δ||²;
  - switch rates.
- **Limit:** "outside the linear phoneme subspace" is not "beyond phonemes". After LEACE an MLP probe still reads
  57.5% (majority 41.3%), so rest still holds nonlinearly coded phoneme information.

### 6j. Phase 1, batch 6 rules: I5, sparse autoencoders on the encoder outputs (fixed 2026-11-05, before any run)

This is I5 (§4), under the same instruction as batch 5. The question: is the variance the B encoders hold beyond arm
A's (trial-level share 21–22% vs 5%, §PCA in CLAUDE.md) made of interpretable parts, and of which kind? Code:
`scripts/mechinterp_sae.py`.
- **Encoders** (the `final` output, 384-d, which the projector reads):
  - random and ssl;
  - A AR s42 and A diffusion s42;
  - B AR s42 / s43 / s44 and B diffusion s42 / s43 / s44;
  - C Stage 1, C AR s42 and C diffusion s42.
- **Data:**
  - SAEs train on every BIT-train frame (100 ms, silence included). These are dumped with
    `mechinterp_features.py --final-only --splits train`.
  - Everything else is measured on BIT-val (713 trials, 129,415 frames, `labels_val.npz`).
- **SAE: TopK** (Gao et al. 2024).
  - Encode: z = TopK_k(W_enc (x − b_pre) + b_enc). Decode: x̂ = W_dec z + b_pre.
  - Sizes: m = 3,072 (8×), k = 32.
  - Input: centred by the train mean and scaled so the mean squared norm is d.
  - Decoder columns have unit norm. An AuxK loss acts on features dead for the last epoch (k_aux = 256, weight 1/32).
  - Training: Adam, lr 3e-4, batch 4,096, 30 epochs.
  - Two SAE seeds (0, 1) per encoder.
- **Gate:** each SAE must explain ≥ 0.80 of val variance, with ≤ 20% of features never active on val.
  - If an A, B or C SAE fails, stop and report.
  - random or ssl failing is reported, and that encoder is left out.
- **Feature labels** (val; live features are active on ≥ 0.1% of frames). For each feature's activation a:
  - **phonetic AUC:** the maximum one-vs-rest AUC over:
    - the 40 frame classes (39 phonemes + SIL);
    - the articulatory classes of `mechinterp_part1`: consonant place, manner and voicing; vowel height (3 bins),
      backness (3 bins) and rounding; vowel vs consonant.
  - **onset AUC:** a word's first frame vs the other frames inside words.
  - **day η²:** the share of a's variance between recording days.
  - **trial η²:** the share between trials, minus day η².
  - **time ρ:** the Spearman correlation with the frame's relative position in its trial.
- **Category,** first match in this order:
  1. phonetic (phonetic AUC ≥ 0.75);
  2. onset (onset AUC ≥ 0.75);
  3. session (day η² ≥ 0.30);
  4. time (|ρ| ≥ 0.30);
  5. trial (trial η² ≥ 0.50);
  6. unlabelled.

  A category's share is the variance-weighted share of its features: E[a²] ||d||² over the sum for live features.
- **Claims:** each must hold for both SAE seeds. "Every B" means all six B encoders.
  - **I5a, "B's dictionaries are less phonetic than arm A's":** every B encoder's phonetic share is below both A
    encoders' by ≥ 0.10.
  - **I5b, "B holds unlabelled variance that arm A doesn't":** every B encoder's unlabelled share exceeds both A
    encoders' by ≥ 0.10.
  - **I5c, "B holds trial-level structure that arm A doesn't":** the same rule for trial + time + session combined.
  - The SAE-seed spread (|seed 0 − seed 1| per share) is reported. A claim whose gap is smaller than the largest
    seed spread among the encoders involved doesn't count.
- **Descriptive:**
  - **Dictionary similarity:** per encoder pair, the mean over live features of the best-match activation
    correlation on val. The ceiling is the same encoder with SAE seeds 0 vs 1. Pairs reported: B AR seeds, B AR vs B
    diffusion, A vs B, B vs random and B vs ssl.
  - For the top 10 unlabelled and trial features of each B encoder: the val sentences with the highest mean
    activation, for reading by eye.
- **Limits:**
  - Thresholds are conventions, so shares are only compared between encoders.
  - Labels come from arm A's alignment, which favours arm A's phonetic share by an unknown amount.

### 6k. Batch 5 results (L3)

host-2 job 413, all ten runs, 27 min, after smoke host-2 job 412; `results/mechinterp/phase1/l3/l3.{md,json}`.

**Checks: all pass in all ten runs.**
- The projector reproduces the model's own neural tokens exactly (max diff 0.0).
- The LEACE guard error is ≤ 2e-8.
- **The held-out probe drops to exactly the majority rate (41.0%)** on the 128 patch trials, from 60–62% (B, C) and
  81% (A). LEACE rank is 39 in every run, fitted on 89,099 frames from 585 trials.

**The decoders read a word mostly through the linear phoneme subspace, partly from outside it, and the two parts work
together.** Transfer in nats, then the share of the full transfer; "moved" is the share of the span's squared
difference each condition carries:

| Run | Full | phon (39-d) | rest (345-d) | Top 39 PCs | Random 39-d | (phon + rest) / full |
|---|---|---|---|---|---|---|
| B AR s42 | 13.65 | 9.02; 0.66 | 2.59; 0.19 | 13.18; 0.97 | 0.70; 0.05 | 0.85 |
| B AR s43 | 14.69 | 8.45; 0.58 | 2.65; 0.18 | 13.98; 0.95 | 0.50; 0.03 | 0.76 |
| B AR s44 | 13.93 | 9.22; 0.66 | 2.49; 0.18 | 13.46; 0.97 | 0.64; 0.05 | 0.84 |
| B diff s42 | 16.01 | 8.37; 0.52 | 3.60; 0.23 | 14.96; 0.93 | 0.60; 0.04 | 0.75 |
| B diff s43 | 17.54 | 9.48; 0.54 | 2.90; 0.17 | 16.17; 0.92 | 0.68; 0.04 | 0.71 |
| B diff s44 | 17.42 | 10.81; 0.62 | 3.11; 0.18 | 16.10; 0.92 | 0.46; 0.03 | 0.80 |
| A AR / A diff | 19.79 / 25.13 | 0.75 / 0.66 | 0.12 / 0.11 | 0.95 / 0.96 | 0.02 / 0.01 | 0.86 / 0.77 |
| C AR / C diff | 13.10 / 16.30 | 0.65 / 0.58 | 0.13 / 0.15 | 0.96 / 0.91 | 0.04 / 0.04 | 0.77 / 0.73 |

Moved share in the B runs: phon 0.39–0.46, rest 0.57–0.64, PCs 0.71–0.77, random 0.10.

- **L3a holds for both decoder types: they read word identity from outside the linear phoneme subspace.** rest's
  transfer is 2.5–3.6 nats, with CIs above 0 in all six B runs. That is 17–23% of the full transfer.
- **L3b holds for both:** phon moves 8.4–10.8 nats, 52–66% of the full transfer.
- **L3c, against the top PCs: "less" for both.** The top 39 principal components carry 92–97% of the transfer
  (phon − pc −4.2 to −6.7 nats). They also move more of the span (0.71–0.77 vs 0.39–0.46).
- **L3d, against a random subspace: "more" for both.** phon − rand is +7.8 to +10.4 nats. A random 39-d subspace
  carries 3–5%.
- **L3e: no AR vs diffusion difference** in rest's share: −0.036 [−0.083, +0.014] for s42, then +0.015 and −0.000.

**Descriptive:**
- **Transfer per unit of moved squared difference (share / moved):**

  | Condition | B runs | Arm A |
  |---|---|---|
  | phon | 1.30–1.53 | 1.15–1.26 |
  | Top PCs | 1.25–1.31 | — |
  | rest | 0.26–0.35 | 0.24–0.27 |
  | Random | 0.26–0.51 | 0.12–0.16 |

  - The phoneme subspace is the densest carrier of word identity, slightly denser than the top PCs.
  - The 345 directions outside it carry identity at about the rate of random directions.
- **B reads somewhat more from outside the phoneme subspace than arm A does:** 0.17–0.23 against 0.11–0.12.
- **The parts are superadditive:** phon + rest give 71–86% of the full transfer, as with the arrays in B1b.
- Switch rates: phon 0.98–1.00, rest 0.92–0.97, random 0.72–0.80.

**Reading.**
- In the original decoders, a word's identity sits mostly in the 39 directions that linearly code phonemes, and in the
  high-variance directions that overlap them.
- The other 345 directions carry a real but small part, about what their variance would give by chance. They also
  still hold nonlinearly coded phonemes (§6i limit).
- This fits the LEACE runs. Erasing at decode time removes most of what the decoder reads (96.8% WER). A retrained
  decoder learns to use the rest (44.3%).
- Nothing here points to a separate non-phonetic channel.

### 6l. Batch 6 (I5, SAEs): stopped at the gate

**What ran:**
- host-2 job 416 dumped `final` for all 13 encoders: 1,415,560 train frames (8,072 trials) and 129,415 val frames. It ran on
  GPU with bf16 autocast, so values differ slightly from the CPU dump in `data/processed/mechinterp_features`.
- host-2 job 417 trained the SAEs in the rule's order. It stopped at B AR s43, SAE seed 0: FVE 0.799 against the 0.80 gate.
  Under §6j that stops the batch, so **no claim is read.** Before the run, the 30-trial smoke (host-2 jobs 414/415) checked the
  plumbing only.
- Files: `results/mechinterp/phase1/sae/` (summary and per-SAE feature tables). Weights and val codes are on GPU host 2
  only.

**Seen before the stop (descriptive only):**

| Encoder | FVE (seeds 0 / 1) | Phonetic share | Unlabelled share | Same-encoder dictionary match |
|---|---|---|---|---|
| random | 0.653 / 0.651 | 0.02 / 0.04 | 0.98 / 0.96 | 0.15 |
| ssl | 0.710 / 0.710 | 0.01 / 0.01 | 0.92 / 0.90 (session 0.07–0.09) | 0.32 |
| A AR | 0.903 / 0.903 | 0.37 / 0.38 | 0.57 / 0.60 | 0.40 |
| A diff | 0.908 / 0.908 | 0.39 / 0.43 | 0.56 / 0.54 | 0.40 |
| B AR s42 | 0.835 / 0.836 | **0.24 / 0.37** | 0.74 / 0.63 | 0.21 |
| B AR s43 | 0.799 / — | 0.12 | 0.87 | — |

- **The category shares aren't stable enough for the rule.** B AR s42's phonetic share moves 0.12 between SAE seeds.
  - A few heavy features (5–9% of the weight each) sit near the 0.75 AUC threshold.
  - The rule's noise test (the gap must exceed the largest SAE-seed spread) would therefore probably fail even
    with the gate passed.
  - A continuous measure is steadier: weighted mean phonetic AUC 0.725 / 0.729 (A AR), 0.634 / 0.665 (B AR s42) and
    0.597 (B AR s43).
- **B's encoder outputs are harder to compress sparsely,** and their dictionaries don't reproduce:
  - FVE at k = 32 is 0.80–0.84 against arm A's 0.90–0.91, which fits B's higher participation ratio (35–43 vs 9).
  - Two SAE seeds on the same B encoder match at 0.21, against 0.40 for arm A and 0.32 for ssl.
  - So no stable sparse basis was found for B. Feature-level reading of B (the top-sentence lists) would describe one
    SAE seed, not the encoder.
- No trial-level or time features of any weight showed up in the encoders read so far (trial + time ≤ 0.04).

**Options (the user's call, since some outputs have been seen):**
1. An amended rerun, labelled post hoc: k = 64 for every SAE, and a continuous statistic (weighted mean phonetic AUC)
   in place of the thresholded shares; ~50 min.
2. Stop the SAE line, keeping the descriptive points above.

### 6m. Phase 2, batch 1 rules: T1, what the LLM's tuning does (LoRA off, scaled, by layer band, swapped) (fixed 2026-11-12, before any run)

The user said on 2026-11-12: "OK lets do it" (T1, then the convergence test T4 and the grounding direction T6, each
with its own rules). The question: how did the LLM change when it learned to read neural input? Each Stage 2 run has
three trained parts: the encoder, the projector, and a rank-8 LoRA on the LLM's attention and MLP projections (28
layers × 7 modules). The base LLM is frozen. T1 changes only which LoRA runs with which encoder + projector, and
decodes. Code: `scripts/mechinterp_lora.py`, run on GPU host 2.

- **Data and decoding:** all 713 BIT-val trials, free generation, greedy, as `train_stage2.py --eval-only` (the same
  `stage2.generate`). Test is not touched.
- **Conditions per run** (its own encoder + projector), each with real input, and those marked * also with shuffled
  input (`null_shuffled`: another trial's neural data, same seed for every condition):
  - **full*:** the trained LoRA (scale 1).
  - **off*:** LoRA scale 0, which is the base LLM exactly.
  - **dose:** scale 0.25, 0.5, 0.75 on every layer.
  - **band off*:** scale 0 in layers 0–8, 9–18 or 19–27 only (early / middle / late), 1 elsewhere.
- **Swaps*** (the six B runs): the model of run j (its LoRA, its decoder type) with run i's encoder + projector (all
  trained tensors outside the LLM), for every i ≠ j. Within a decoder type this is the LoRA swap. Across types it asks
  whether one decoder's tuning can read the other's encoder without retraining.
- **Runs:** dose and bands for all ten runs of batch 2 (B AR and B diffusion × 3 seeds, arms A and C × both decoders).
- **Score:** clipped WER: each sentence's word errors capped at its reference length, summed over sentences, so a
  runaway output counts as 100% and a shuffled-input decode can't exceed 100%. **Grounded gain** G = clipped WER with
  shuffled input − with real input. **Retained share** R = G(condition) / G(full of the same encoder + projector).
  Paired bootstrap over trials, 2,000 draws. Plain WER, exact-match and derailed (sentence WER ≥ 100%) rates are
  reported beside it.
- **Checks** (stop and report if any fails):
  - **Reproduction:** each run's full decode against its stored BIT-val greedy decode: WER within 0.5 pp and ≥ 95% of
    decodes identical (the two hosts agreed on 97.6% for B_ssl_s42).
    - **Amended 2026-11-12, after the first full job (GPU host 2 job 497) stopped on this check; no claim had been
      read.** B_ssl_s42 passed (95.8% identical, WER 31.66 vs 31.64%). B_ssl_s43 failed: 91.7% identical, though its
      WER matched (26.52 vs 26.37%). Both stored decodes came from GPU host 1, and the 95% line came from one run's
      host-to-host parity, so it tested the hosts as much as this script. The reference is now a same-host decode:
      `train_stage2.py --eval-only` on GPU host 2 for the seven runs first decoded on host 1 (job 500; the B
      diffusion seeds already had one). The thresholds are unchanged, so the check is stricter about the script
      and no longer depends on the host. The host-1 decodes are kept in `lora_refs/host1/`.
  - **LoRA census:** 196 LoRA modules in the LLM decoder per run, all with the trained scale 4.0 (α 32 / r 8), and
    every scale restored after each condition.
  - **Swap:** the donor's non-LLM tensors have exactly the recipient's keys and shapes; after the swaps the run's own
    tensors are reloaded and the full decode is repeated on the first 50 trials and must be identical.
- **Claims** (B runs; a claim needs all three seeds of a decoder type; arms A and C are descriptive):
  - **T1a, "the projector does the translating" (AR only):** R(off) ≥ 0.8 in every seed. **"The LLM's tuning is
    necessary":** R(off) ≤ 0.2 in every seed (upper CI). Otherwise partial.
    Diffusion's off condition is reported but not read: the base LLM never saw mask tokens or two-way attention, so
    it fails for reasons unrelated to neural input.
  - **T1b, "a shared way of reading" vs "a private code" (within type):** every off-diagonal R(swap) ≥ 0.8 = shared;
    every one ≤ 0.2 = private; otherwise mixed, with the 3 × 3 table.
  - **T1c, "a foreign LoRA is worse than none" (AR only):** per (i, j), G(swap) − G(off of i), CI below 0 for all six
    pairs; "better than none" if above 0 for all six.
  - **T1d, "the late layers' tuning matters most":** the late band's cost (clipped WER of band-off − full, paired)
    exceeds both other bands' with the CI of each difference above 0, in all three seeds. The same is read for the
    early and middle band.
  - **T1e, cross-type asymmetry:** mean R of (AR LoRA on a diffusion encoder + projector) − mean R of (diffusion LoRA
    on an AR one), over the nine pairs each, bootstrap CI excluding 0. The frozen-encoder runs predict a positive
    sign (the diffusion-trained encoder served both decoders after retraining; the AR-trained one only AR).
- **Descriptive:** the dose curves; whether B AR s43 (the late reader of batch 2) differs in its bands; arms A and C.
- **Limits:**
  - A LoRA scaled or removed takes the model off the weights it was trained with, so a cost shows that the tuning
    is used as trained, not where information is stored.
  - Swaps are zero-shot. The frozen-encoder runs showed that retraining a decoder on a foreign encoder can succeed
    where this fails.
  - One greedy decode per condition, val only.

### 6n. Phase 2, batch 2 rules: T4 (where a neural word meets a text word) and T6 (a grounding direction) (fixed 2026-11-12, before any run)

Both read the same residual-stream states, so one script extracts them (`scripts/mechinterp_states.py`, GPU host 2)
and analyses them. The causal steps (patching a text state into the neural span; steering along the direction)
depend on which layer and direction this batch finds. They get their own rules afterwards.

- **Trials:** every BIT-val trial that passes batch 1's eligibility (arm A's alignment gives each word a frame span).
  Runs: the ten of batch 2. Points: the residual entering layers 0, 2, …, 26 and the last layer's output (15).
- **Passes per trial** (teacher forcing; diffusion: the fair layout per word, and the all-masked layout for spans):
  - **neural, tuned:** the reference sentence with the trial's neural tokens. Stored per word k: the mean state over
    its frame span (*span*), the state at the position that predicts its first token (*pred*), its log p, and the
    entropy and top probability of that prediction.
  - **swapped:** the same with two other trials' neural tokens (seeded). **Brain dependence** Δ_k = log p(word k |
    own input) − mean log p(word k | another trial's input).
  - **text only, tuned:** prompt and sentence without neural tokens. Stored per word: the mean state over its own
    tokens (*text*), and its log p (the tuned model's language prior).
  - **neural and text only with the LoRA off** (scale 0, as T1): *span* and *text* of the base LLM, and the base
    LLM's prior.
  - **own output:** the run's greedy decode from T1 (`full.csv`), teacher-forced with the neural tokens and text
    only (tuned and LoRA off), for every val trial: *pred*, log p, entropy, top probability and both priors per
    decoded word. A decoded word is **wrong** if the word-level alignment to the reference doesn't match it.
- **Checks** (stop and report if any fails): the neural pass reproduces the foil scorer's sentence log p (batch 1's
  tolerance); *span* doesn't depend on the sentence (three trials: the same words in another order, so the sequence
  length is unchanged, relative difference ≤ 1e-6; another trial's sentence, ≤ 2%); at point 0, *span* and *text* are
  identical with the LoRA on and off.
  - **Amended 2026-11-12 after plumbing smokes (GPU host 2 jobs 492, 494, 496; 8 and 40 trials), before any real
    run.** The check was "another sentence: ≤ 1e-6". AR gives exactly 0. Diffusion gave 0.2–0.5%, for two reasons
    that aren't text dependence. First, my check compared a one-row forward with row 0 of a larger batch, and rows of
    different batch sizes differ by bf16's rounding step (2⁻⁸ ≈ 0.39%; seen: 0.24–0.44%). Batch 2 compared one-row
    forwards, and the check now does too. Second, another sentence can change the sequence length, and with it the
    attention kernel's block layout (seen: 0.29% on one trial of three, 0 on the others). With the length held
    fixed the difference is exactly 0 on all three trials, so that is the exact check, and the other-length
    difference is bounded at 2% and reported. The stored diffusion states come from multi-row batches, so they carry
    that rounding noise (≤ 0.5% of the largest value).

**T4.** Per run and point, a map from *span* to *text* of the same word: both sides centred and reduced to 256
principal components on the fitting trials, then ridge (λ picked on a held-out fifth of the fitting trials), 5 folds
by trial. Also **no map:** the cosine of the centred states directly, since both live in the same residual stream.
- **Score:** rank accuracy. For each held-out word, the share of candidates that its own *text* state beats, by
  cosine with the mapped *span*. Candidates are held-out words of another word type at the same word index, so
  sentence position can't carry it; ≥ 5 candidates needed. Chance 0.5. Mean over words, trial-cluster bootstrap
  (2,000 draws).
- **Controls and variants:** a map fitted on pairs shuffled within word index; **new words** (held-out words whose
  type isn't among the fitting targets); **length-matched** candidates (word length within one character); targets
  word k − 1 and k + 1; the base LLM (LoRA off on both sides); and, descriptive, top-1 among all held-out words of
  other types (added after the plumbing smoke, before any real run: rank accuracy among a handful of same-index
  candidates sat near its ceiling there).
- **Claims** (B runs, all three seeds of a decoder type; arms A and C descriptive):
  - **T4a, "neural words and text words meet":** the best point's rank accuracy exceeds the shuffled map's best
    point, with the best point re-picked inside every bootstrap draw for both. **T4a-new:** the same on new words
    (a lexical code, not memorised pairs).
  - **T4b, where:** the meeting point = the first point reaching half of the maximum (rank accuracy − 0.5). AR −
    diffusion by the pair rule (the s42 CI excludes 0; s43 and s44 have the same sign). Prediction: diffusion
    earlier.
  - **T4c, "tuning creates the meeting":** tuned − base rank accuracy at the tuned run's best point (re-picked per
    draw), CI above 0.
  - **T4d, "the same coordinates":** the no-map rank accuracy above 0.5 (CI), at the point picked on a seeded half
    of the trials and scored on the other half; and whether that needs the tuning (tuned − base at that point).
- **Limits:** *text* states come from the reference sentence in context, so a match can also reflect the words
  around it. Rank accuracy among other word types can be carried by coarse classes (function vs content words); the
  length-matched variant bounds part of that. Diffusion's text-only pass uses the training layout without neural
  tokens, which it never saw in training.

**T6.** Per run, a ridge regression of Δ_k (reference sentences, winsorised at its 1st and 99th percentiles) on
*pred*, 5 folds by trial (the same folds as T4, defined over all val trials).
- **Baseline features:** the word's log p, entropy, top probability, word index, token count, log training
  frequency, and the tuned and base priors; standardised, with squares.
- **Probe:** baseline + 256 principal components of *pred* at one point, the point picked on a held-out fifth of
  the fitting trials.
- **Claims** (as above, all three seeds of a type):
  - **T6a, "the model's state says how much a word depends on the brain, beyond confidence":** held-out R² of
    baseline + probe − baseline alone, trial-cluster bootstrap CI above 0.
  - **T6b, "that signal flags wrong words":** on the run's own output, a logistic error detector with the baseline
    features (5 folds by trial), with and without one extra feature: the T6a probe's state-only score (the
    direction, applied by fold so no trial scores itself). AUROC gain CI above 0.
  - **T6c, derailed sentences (sentence WER ≥ 100%):** the same with per-sentence means and minima. Read as a claim
    only for runs with ≥ 30 derailed val sentences; otherwise descriptive.
- **Descriptive:** state-only R² per point; where B AR s43 (2.9% derailed on test) sits against s42 (9.3%).
- **Limits:** Δ is measured under teacher forcing, and for diffusion in the fair layout, which isn't how it decodes.
  A state-only probe can read the output distribution itself, so only the gain over the baseline counts.

### 6o. Phase 2, batch 1 results: T1 (2026-11-13)

GPU host 2 jobs 500 (same-host reference decodes) and 501 (T1, 4 h 36 min). Pulled to
`results/mechinterp/phase2/lora/` (`lora.md`, `lora.json`, one csv per condition). All 713 BIT-val trials, greedy.
Checks: every run's full decode is identical to its same-host stored decode (100% of sentences, ten runs); 196 LoRA
modules at scale 4.0 in every run; after the swaps every B run's own decode is identical on the 50 recheck trials.
cWER = clipped WER; R = retained share of the full model's grounded gain. One greedy decode per condition.

**By the rules.**
- **T1a, AR: the LLM's tuning is necessary.** With the LoRA off, R = 0.000 / 0.002 / 0.001 (s42 / s43 / s44; cWER
  100%, 99–100% of sentences derailed). The projector alone doesn't make the base LLM read neural input, in any arm
  (arm A AR 0.04, arm C AR 0.00). Diffusion: 0.00–0.01, reported but not read.
- **T1b: mixed for both decoder types, in different ways.**
  - **AR:** s42 and s44 read each other's encoder + projector almost as well as their own (R 0.92 [0.90, 0.95]
    both ways). Every pair with s43 gives 0.00–0.03, in both directions. So two seeds found the same way of reading
    and the third a private one.
  - **Diffusion:** all six pairs keep 0.73–0.89, just short of the 0.8 line for "shared" (four of six are above
    it). No private seed.
- **T1c: neither.** A foreign AR LoRA is far better than none between s42 and s44 (+0.62 / +0.63) and no better
  than none with s43.
- **T1d: no band stands out in all three seeds of either type.**
  - **AR:** s42 and s44 lean on the middle layers (cost of switching the band off, cWER: early 0.04 / 0.11, middle
    0.50 / 0.28, late 0.34 / 0.17). s43 is the reverse: early 0.70 and late 0.73 (each alone takes it to chance),
    middle 0.26.
  - **Diffusion:** the late band matters least in every seed (0.15 / 0.14 / 0.17), the early band most or tied
    (0.39 / 0.69 / 0.69; middle 0.38 / 0.47 / 0.51). In s42 early and middle tie (+0.01 [−0.02, +0.03]), so the
    rule's "one band above both others in all three seeds" isn't met.
- **T1e: asymmetric by the rule, but the difference is small** (+0.04 [+0.02, +0.06]: AR LoRA on a diffusion
  encoder + projector 0.41, diffusion LoRA on an AR one 0.37), and both means are pulled down by s43's zeros.

**Descriptive.**
- **Cross-type swaps work without retraining, except with s43.** Leaving s43 out: an AR LoRA on a diffusion
  encoder + projector keeps 0.56–0.73 (mean 0.62), a diffusion LoRA on an AR one 0.50–0.65 (mean 0.55; val WER
  54–64% against 20–21% with its own). The frozen-encoder runs had found that a diffusion decoder couldn't learn
  on B_ssl_s42's frozen encoder (85% val WER at epoch 5, memorising). Here the same encoder with its own trained
  projector is read zero-shot at 62%. The difference between the two set-ups is the projector: there it started
  fresh. So what the decoders share is the projector's output format, not the encoder's.
- **B AR s43 is the odd seed throughout:** private in every swap, brittle to scaling (LoRA × 0.75 costs 9 pp of
  cWER, × 0.5 takes it to 92%; s42 and s44 lose 1 pp and 7–13 pp), and dependent on the early and late bands.
  It is also the seed with the best WER, the fewest derailments, the late readout in batch 2 and the failed R2 /
  R4 in batch 1.
- **Dose:** every run tolerates × 0.75 (cost ≤ 1 pp) except s43; × 0.5 costs 1–13 pp (s43 66); × 0.25 is near
  chance for arm B and C (cWER 80–100%) but not for arm A (29–31%).
- **Arm A needs less of the tuning.** AR: only the late band matters (cost 0.64; early 0.05, middle 0.01).
  Diffusion: early 0.27, middle 0.16, late 0.03. Arm C looks like arm B (AR: late 0.46, middle 0.25, early 0.10;
  diffusion: early 0.64, middle 0.57, late 0.28).

**Reading.** The LLM doesn't stay a stock language model with a translating projector in front: with the tuning
removed it reads nothing. But the tuning isn't one fixed solution either. Diffusion finds nearly the same one every
seed, which fits its 8× smaller seed spread in WER. AR finds at least two, and they don't interoperate.

**Limits.** Scaling or removing a LoRA takes the model off its trained weights, so a cost shows the tuning is used
as trained, not where information sits. Swaps are zero-shot. Val only, one decode per condition, three seeds per
type (so "two of three AR seeds share" is one observation, not a rate).

### 6p. Phase 2, batch 2 results: T4 and T6 (2026-11-13)

GPU host 2 job 502 (extraction 57 min, analysis 30 min). Pulled to `results/mechinterp/phase2/states/`
(`states.md`, `states.json`, per-run `analysis.json`, `t4.npz`, `t6.npz`; the 1.2 GB `states.npz` per run stays on
the host). All 713 BIT-val trials were eligible: 4,675 reference words, 4,659 scored in T4, 4,605–4,668 own-output
words. Checks pass in all ten runs: the foil scorer's log p is reproduced; *span* is exactly equal with the same
words in another order; another sentence changes it by 0 (AR) or 0.19–0.29% (diffusion; arm A diffusion 1.7%, near
the 2% bound); point 0 is identical with the LoRA off.

**T4 by the rules.**
- **T4a holds, both decoder types, and on new words (T4a-new).** Rank accuracy at the best point 0.987–0.994
  against the shuffled map's 0.52–0.54 (difference +0.46 in every run). On words whose type the map never saw:
  0.97–0.99.
- **T4b doesn't hold, because the measure can't tell.** Rank accuracy is already 0.965–0.970 at point 0, the LLM's
  input, so the "meeting point" is layer 0 for every run and AR − diffusion is 0.
- **T4c holds, but on a saturated scale:** tuned − base +0.005 to +0.011 (AR), +0.019 to +0.020 (diffusion).
- **T4d holds:** with no fitted map, rank accuracy 0.983–0.988; tuned − base +0.01 to +0.03 (AR), +0.07 to +0.09
  (diffusion).

**The rule's score saturated, so the descriptive top-1 score carries the result** (is the word's own text state the
nearest among all ~930 held-out words of other types; chance ≈ 0.1%). Not a claim under §6n.

| | point 0 | tuned, best point | LoRA off, best point |
|---|---|---|---|
| B AR, fitted map (s42 / s43 / s44) | 0.54 / 0.56 / 0.53 | 0.66 / 0.71 / 0.71 (layers 14–22) | 0.60 / 0.62 / 0.60 (layer 2) |
| B diffusion, fitted map | 0.54 / 0.54 / 0.53 | 0.80 / 0.80 / 0.76 (layers 14–22) | 0.57 / 0.58 / 0.56 (layer 2) |
| B AR, no map | 0.21 / 0.07 / 0.22 | 0.56 / 0.56 / 0.60 | 0.41 / 0.36 / 0.44 |
| B diffusion, no map | 0.14 / 0.19 / 0.20 | 0.61 / 0.67 / 0.63 | 0.34 / 0.36 / 0.30 |
| A AR / A diffusion, fitted map | 0.67 / 0.68 | 0.91 / 0.92 (layer 14) | 0.82 / 0.81 |
| C AR / C diffusion, fitted map | 0.54 / 0.51 | 0.72 / 0.73 | 0.60 / 0.54 |

- **Word identity is already linearly readable at the LLM's input.** A linear map from the projector's output on
  a word's frames picks that word's token embedding out of ~930 in 53–56% of cases (arm A 67%).
- **The tuned layers sharpen it, the base LLM's layers don't.** Tuned: up to 0.66–0.71 (AR) and 0.76–0.80
  (diffusion) in the middle and upper layers, then down again at the output. LoRA off: flat at 0.56–0.62 and
  falling. So the tuning's gain is about +0.07 to +0.11 for AR and +0.20 to +0.23 for diffusion.
- **The two sides share coordinates, more so after tuning.** With no map at all, top-1 goes from 0.07–0.22 at the
  input to 0.56–0.67 in the tuned middle layers (LoRA off: 0.30–0.44).
- **B AR s43's input sits furthest from the text coordinates** (no-map top-1 0.07 at point 0, against 0.21 / 0.22
  for s42 / s44), which fits its private code in T1.
- **Neighbours are in there too.** The same map aimed at the previous or next word reaches rank accuracy
  0.85–0.99 in the upper layers (0.69–0.74 at the input), so the span states carry the words around them.

**T6 by the rules.**
- **T6a holds, and it is small.** The prediction state adds +0.008 to +0.050 of held-out R² to a baseline that
  already explains 0.38–0.69 (AR: +0.013 / +0.050 / +0.008; diffusion: +0.010 / +0.026 / +0.021; every CI above 0).
- **T6b doesn't hold.** Adding the direction's score to a confidence-based detector of wrong words changes AUROC by
  −0.001 to +0.003 (one seed's CI above 0, B AR s44). The baseline is already at 0.885–0.907.
- **T6c doesn't hold where it can be read.** B AR s42 and s44 have 41 and 46 derailed sentences: gain −0.016
  [−0.032, −0.001] and −0.003 [−0.032, +0.024]. The other runs have 3–26 (descriptive; gains −0.05 to +0.01).

**T6, descriptive.**
- **Confidence alone flags errors well:** wrong-word AUROC 0.89–0.92 in every run; derailed-sentence AUROC
  0.82–0.85 for B AR s42 / s44 and 0.93–0.98 for diffusion (12–17 derailed sentences, so loose).
- **Almost every word is strongly brain-dependent under teacher forcing:** mean Δ 12 nats (AR), 20–22 (diffusion,
  fair layout; not comparable across types). Words with Δ < 0.5 nats: 7–9% for AR arms A, B s42 / s44 and C, 0%
  for B AR s43 and for every diffusion run.
- **State-only R² rises towards the upper layers** (B AR s42 0.39 → 0.51, B diffusion 0.16 → 0.40) except for B AR
  s43, which is flat at 0.29–0.31.

**Reading.**
- **T4:** the projector delivers something close to word tokens, and the tuning makes the LLM treat a neural word
  more and more like the text word through the middle layers, most strongly under diffusion. "Where they meet" has
  no sharp answer on this score: they start half met.
- **T6:** there is no useful grounding signal beyond the model's own confidence. What the state knows about brain
  dependence, the output probabilities mostly say already.

**Limits.** Top-1 wasn't a claim under the rules, and its candidates include words at other sentence positions.
Text states come from the reference sentence in context, and the neighbour results show that context is in the
span states too, so part of every match can be sentence-level. Δ is measured under teacher forcing. Val only.

## 7. Paper shape

Working title: *What do LLM brain-to-text decoders read?*

- **Core:** Part II, plus the objective contrasts (A / B / C, AR / diffusion) that explain the behavioural
  findings in §2.
- **Support:** Part I, with articulatory geometry and SAEs.
- **Relevance for aphasia:** Part III.

The alternative is a neuroscience-first paper with Part III as the core and the decoders as instruments. That
needs I2 and B2 to work, which is riskier.

## 8. Decisions for the user

1. Run Phase 0 (≤ 3 GPU-h, off the main queue)?
2. Framing: decoder-mechanism paper (Part II core) or neuroscience-first (Part III core). Can wait for
   Phase 0.
3. Does this replace phoneme-free decoding as the project's aim (DESIGN.md §0), or run beside it? The queued
   B diffusion seeds and arm C runs are useful either way, because they give seed-stability checks.
4. Keep it in BIT-Experiments, or start a sibling project as with Fogg and Wairagkar?
