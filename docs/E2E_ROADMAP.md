# Phoneme-Free End-to-End Roadmap: Closing the Gap to Cascaded Decoders

**Goal.** Match or beat cascaded speech-BCI decoders on BIT-test (**Fogg cascade: 8.95% WER**; **B2T ’25 RNN + 5-gram: 7.0%**) using a **phoneme-free, bottleneck-free end-to-end (E2E) decoder**, where continuous neural representations flow directly from the neural encoder into the block-diffusion LLM without passing through a discrete phoneme or character bottleneck at inference.

**Starting point (BIT-test greedy WER, T15):**

| Reference | WER | Notes |
|---|---:|---|
| Arm B E2E (SSL → Aero block diffusion, 3 seeds) | **21.36%** | SD 0.40 pp; threshold 1.0 on s42: 20.99% |
| Arm A (SSL → phoneme CTC → Aero block diffusion, 1 seed) | **~15.5%** | 5.8 pp encoder gap; novel words 19–27% vs B’s 5% |
| BIT paper E2E (BIT-All 366.8 h, phoneme-first, nucleus, holdout) | **11.06%** | Different split, decoding, and pretraining scale |
| BrainWhisperer (Whisper E2E + joint phoneme CTC, T15 / cross-dataset) | **10.2% / 8.7%** | arXiv:2603.13321 |
| **Target: Fogg cascade on exact BIT-test** (Arm A + 5-gram + Qwen) | **8.95%** | Cascaded reference on our exact split |

**Why encoder work first (not decoder swaps or looped LLMs):**
- Decode-side refinement on a fixed Arm B encoder is near its ceiling: decoding order (+1.2 pp), re-masking (≈0), editing (−1.1 pp), threshold 1.0 (−0.75 pp), OPT rescoring (−0.67 pp), n-best oracle (19.8% vs 21.7%).
- Decoder LLM identity under block diffusion spans only 3.5 pp (Aero 21.8%, Qwen2.5-Instruct 23.7%, Fast-dLLM v2 25.2%).
- Sentence-pooled contrastive alignment (Arm C) is capped on cued-sentence data: pooling over ~17 s destroys temporal alignment and lowers frame-level separability (linear probe 49.2% vs SSL 54.7%, B 63.2%, A 81.2%; `docs/ARM_C.md`).
- The large remaining headroom is on the **encoder**: (1) dense sub-word temporal supervision without phonemes, (2) cross-day manifold drift (`day_idx` is loaded and ignored), (3) neural data augmentation (currently turned off in Stage 2), (4) local temporal inductive bias, and (5) multi-participant E2E scaling (T15 + T12).

---

## Pre-registered principles

1. **Zero phoneme labels and no phonetic dictionaries / G2P** in any arm of this roadmap.
2. **No discrete bottleneck in the E2E forward pass:** auxiliary text/subword heads (E3) are training-time supervision branches only; the LLM always consumes continuous encoder embeddings.
3. **BIT-test stays locked for selection:** all hyperparameter, architecture, and go/no-go choices are made on **BIT-val** (and T12 BIT-val for fast bench ablations). BIT-test is scored only once a variant passes its val gate.
4. **No edits to `external/bit`:** every experiment installs cleanly via additive modules in `src/bit_experiments/` and opt-in flags on `scripts/train_stage2.py` (default off = bit-identical to baseline).

---

## Phase 1 — Pure-E2E input & regularization fixes (no architecture change)

### E1. Stage 2 neural data augmentation
- **Gap in current code:** `BCI_AudioLLM.disable_masking()` (`external/bit/models/bci.py:154-159`) sets `smooth_and_noise.noise = False` and `mask_active = False`, so Stage 2 trains 150 epochs on 8,072 trials with zero input noise, offset jitter, or masking.
- **Implementation (`src/bit_experiments/encoder_augment.py`, flag `--encoder-augment`):**
  - Applied on valid (non-padded) bins during `model.training` only (eval is untouched):
    1. Gaussian white noise (`white_noise_sd`, default `0.6`) + per-trial constant channel offset (`constant_offset_sd`, default `0.15`), matching speech-BCI drift simulation.
    2. SpecAugment-style **time-span masking** (1–3 random spans of 5–15 bins = 100–300 ms zeroed) and **channel dropout** (`p = 0.10–0.15`), forcing cross-array redundancy across v6v / 55b / a4.
    3. Optional mild random **time-warping / speed perturbation** (±10–15% linear resampling before patching).
- **Control:** Arm B block diffusion (`B_ssl_aero-1-audio-diffusion`, val ~20.8% / test 21.36%).
- **Go/No-Go gate:** Adopt if BIT-val greedy WER improves by ≥ 1.0 pp (and unseen-sentence val WER improves).
- **Expected gain:** −1.5 to −3.0 pp.

### E2. Plato’s-Key-inspired Day-Specific Orthogonal Adapters
- **Gap in current code:** `day_idx` is already extracted by BIT’s data loaders (`external/bit/data/brandman_2024_text/prepare_data.py:116`) and passed to `prepare_neural_embeds(..., day_idx=day_idx)` (`external/bit/models/bci.py:245-251`), then discarded across 41–45 T15 sessions (~20 months of array drift).
- **Motivation from *Plato’s Key* (Hazy Research, Nov 2026) & our `procrustes_swap` check:** Unconstrained per-day `512 × 512` matrices add ~11M parameters on ~180 trials/day and risk overfitting or norm distortion. Rigid geometry-preserving transforms (**centering + orthogonal rotation + scale**) preserve downstream manifold geometry while absorbing cross-day array drift (and align naturally with intracortical neural-manifold stability).
- **Implementation (`src/bit_experiments/day_adapter.py`, flag `--day-adapter`):**
  - **E2a (`orthogonal`, primary):** Per-day learned shift `μ_d`, **orthogonal rotation `Q_d ∈ O(D)`** parameterized via Cayley map / matrix exponential (`torch.nn.utils.parametrizations.orthogonal`, initialized at `I`), and per-day scalar or channel-wise scale `s_d` (initialized at `1`). Applied either on raw 512-ch bins before `ReadIn` or on the 384-d post-`ReadIn` latent (test post-`ReadIn` 384-d first: 1.8× fewer parameters, preserves `ReadIn` norms, works uniformly across TX+SBP). Any unseen day falls back to identity (`I`).
  - **E2b (`affine`, B2T baseline):** Per-day `Linear(D, D)` initialized at `I` with L2 penalty toward `I` + Softsign, for direct comparison against E2a.
  - **E2c (unseen-day unsupervised alignment, follow-up):** Hold out 3–5 sessions from day-adapter training and test closed-form Procrustes / covariance alignment of unlabeled day-$d$ trials onto the training manifold.
- **Go/No-Go gate:** Keep E2a or E2b if BIT-val greedy WER improves by ≥ 1.0 pp over baseline (prefer E2a if within 0.3 pp of E2b for generalization and lower overfitting).
- **Expected gain:** −2.0 to −4.0 pp.

---

## Phase 2 — Bottleneck-free temporal supervision & multi-participant E2E scaling

### E3. Character & Compact-BPE CTC (Stage 1 encoder pre-finetune + optional joint Stage 2 auxiliary loss)
- **Why:** Arm A’s 5.8 pp lead (and 4–5× higher novel-word recall) comes from dense, monotonic frame supervision over a small compositional unit inventory. Raw text characters (28 units) and compact BPE (128–256 subwords) provide that exact inventory coverage and monotonic temporal alignment **with zero phoneme labels and zero G2P**. At inference, the CTC head is discarded—no discrete bottleneck.
- **Implementation (`src/bit_experiments/subword_ctc.py`, `scripts/train_stage1_ctc.py`):**
  - **Stage 1 (runs on 12 GB PC GPU — no LLM!):** Starts from `checkpoints/ssl_human/BEST_core` (exact parity with Arm A’s phoneme stage, matching BIT’s CTC optimizer/augmentation/schedule, with `PadMaskedSmoothing` and optional E2 day adapters). Saves standard BIT `encoder.bin` + `encoder_config.pth` so `train_stage2.py --init <dir>` loads it unchanged.
    - **E3a:** Character CTC (`blank + a–z + space`, vocab 28, text normalized identically to `textmetrics.normalize`).
    - **E3b:** Compact BPE CTC (128 or 256 pieces trained on English training sentences / general text, vocab 129/257).
  - **Stage 2 joint auxiliary CTC (`--aux-ctc`):** Add `λ · L_ctc(encoder_out, subword_targets)` alongside `block_diffusion_ce` during Stage 2 so the LLM cannot overwrite the encoder’s frame alignment.
- **Fast PC gate (before any Stage 2 GPU spend):**
  1. Stage 1 greedy CTC val CER / WER (must be well below chance and generalize to unseen sentences).
  2. Linear phoneme-probe accuracy on Stage 1’s frozen encoder (`scripts/run_probes_foils.py --parts probe`): proceed to Stage 2 if E3 lifts the encoder meaningfully above SSL (54.7%) toward Arm A (81.2%) — target ≥ 68% before Stage 2.
- **Expected gain:** −2.5 to −4.5 pp (largest gain on unseen words).

### E4. Joint Multi-Participant E2E Training (T15 + T12)
- **Why:** BrainWhisperer gained −1.5 pp on T15 from cross-dataset joint training (10.2% → 8.7%). T12 (`willett_2023_text`) adds 8,800 mostly-unseen sentence trials, more than doubling labeled E2E sentence data (8,072 → 16,872).
- **Implementation:** Per-participant `ReadIn` + per-day orthogonal adapters (E2a), shared NDT encoder core, shared MLP projector, shared Aero block-diffusion decoder, single-dataset mini-batches via `GroupBatchSampler` (already built into BIT).
- **Go/No-Go gate:** Keep if T15 BIT-val WER improves by ≥ 0.8 pp over T15-only with identical E1+E2(+E3) settings.
- **Expected gain:** −1.5 to −2.5 pp on T15 (larger on T12).

---

## Phase 3 — Encoder architecture & upgraded unlabeled SSL

### E5. Shift-invariant Conv1d stem + Conformer / BiGRU temporal blocks
- **Gap:** Non-overlapping stride-5 patching (`Linear(2560 → 384)`) loses shift invariance and puts ~1M unregularized parameters in one layer; vanilla global attention lacks local temporal inductive bias for fusing cross-area lags (e.g., 55b leading v6v by ~150 ms).
- **Variants:**
  - **E5a (SSL-compatible):** Overlapping multi-scale Conv1d stem + **zero-initialized depthwise-separable Conformer conv sub-layers** inside the 7 NDT blocks (loads `BEST_core` cleanly).
  - **E5b (from-scratch / Stage-1 shoot-out):** 8–12 layer Conformer or 2-layer BiGRU stem + 6-layer Transformer.
- **Expected gain:** −1.5 to −3.0 pp.

### E6. Upgraded Unlabeled SSL (TX+SBP + Latent JEPA / data2vec)
- **Gap:** Current `BEST_core` is TX-only (so Stage 2’s 512-ch read-in starts from scratch) and uses raw-spike MSE (R² = 0.042, dominated by Poisson noise).
- **Change:** Additive split read-in (`ReadIn_TX + ReadIn_SBP`) so TX-only corpora (Kunz, Willett ’21, Fan ’23 CORP in `docs/PRETRAIN_DATA.md`) pretrain TX + core while B2T ’25/’24 pretrain both TX and SBP; switch objective from raw-spike MSE to EMA-teacher latent masked prediction (data2vec / I-JEPA).
- **Expected gain:** −1.0 to −2.5 pp.

---

## Phase 4 — Final push to < 9% (still strictly E2E, zero cascade)

- **E7. Diffusion self-correction on the upgraded encoder:** Re-evaluate `align_sentence_block` + T2T/SCOPE (`docs/REVISION_RUN.md`) + `threshold = 1.0` once encoder SNR is high enough for iterative revision to pay off.
- **E8. Stronger diffusion backbone / Plato’s Key mid-layer transfer:** Test a 3B–8B block-diffusion backbone (e.g., Qwen3-4B/8B or `ALoDLM-1.7B`/`8B`), plus a cheap zero-shot Procrustes check mapping mid-layer states into a larger frozen LLM.
- **E9. Multi-seed E2E logit-averaged diffusion ensemble:** Average per-pass token distributions across 3–5 seeds inside `_denoise` (continuous distribution fusion, no discrete cascade bottleneck; fair comparison to multi-seed cascaded ensembles).

---

## Execution order & compute mapping

| Step | Experiment | Hardware | Wall time (est.) | Deliverable |
|---:|---|---|---|---|
| **1** | **E3a / E3b Stage 1** (Char & 256-BPE CTC on T15 + T12, with E1 aug + E2a day adapters) | Local PC (RTX 4070 12 GB, via `gq`) | ~1–2 h / run | Encoder checkpoints (`BEST`) + val CER/WER + phoneme probe |
| **2** | **E1 + E2 code & unit tests** wired into `train_stage2.py` (`--encoder-augment`, `--day-adapter`, `--aux-ctc`) | Mac CPU | minutes | Verified additive hooks + pytest suite |
| **3** | **Fast Stage 2 ablations** (E1, E2a vs E2b, E3 Stage 1 vs joint) on **T12** | Colab L4 / A100 | ~3–5 h / run | Fast go/no-go before full T15 runs |
| **4** | **Full T15 stacked E2E run** (E1 + E2 + E3 + E4 joint T15+T12) | Colab A100 / RTX 6000 | ~12–24 h / run | Headline phoneme-free E2E vs 8.95% Fogg cascade |
| **5** | **E5 (Conformer) → E6 (JEPA SSL) → E7–E9** | PC (Stage 1) + A100 / RTX 6000 | staged | Push below 10% → < 9% WER |

---

## Addendum — Stage-2 Prior-Distortion & Encoder-Efficiency Queue (Nov 2026)

**Core diagnosis (closing the 6.5 pp Arm A cascade 8.95% vs. E2E 15.5% gap):** On frequent words (`>10` train hits), Arm B diffusion already hits **89.7%** recall (Arm A **93.7%**), but on novel words absent from the 3,744-word train vocab it drops to **5.3%** (Arm A **19.4–26.8%**), with **62–81%** of errors snapping to a *known training word* (`results/stage2/novel_words.md`). Over 150 epochs on 7,307 sentences, LoRA learns both neural reading and a heavily distorted 3,744-word output prior $P(Y)$.

| Priority | Idea | Mechanism | Hardware / Cost |
|---:|---|---|---|
| **P1** | **Diffusion Prior-Swap / ILME** | Inside `_denoise` at every step: $\tilde{\ell}_t = \ell_{\text{LoRA}}(y_t \mid x) - \alpha\,\ell_{\text{LoRA}}(y_t \mid \varnothing) + \beta\,\ell_{\text{base}}(y_t)$ (`disable_adapter()`, zero extra VRAM). Optionally pair with 10–15% neural-prefix dropout during Stage 2. | **Zero retraining** — test first on local `T12_B_ssl_aero-diff_s42` BIT-val (Mac MPS), then T15 Arm A & Arm B diffusion |
| **P2** | **Low-Rank / Shared Lie-Manifold & Array-Block-Diagonal Day Adapters** | Fixes T15 `ortho_pre`'s 11.8M-param CTC-loss overfitting (`1.082` vs `0.874`) using our proven **Shared 4-D Lie-Algebra Drift Manifold** (`scripts/shared_lie_manifold.py`, 8,288× compression) and/or `4 × SO(128)` array-block-diagonal adapters + chronological smoothness $\|c_d - c_{d-1}\|^2$. | Mac MPS (T15 20-month replication + Stage-1 ablation) → Stage 2 |
| **P3** | **Early/Mid-Only LoRA + KL Text Anchor + Warmup Projector** | Freeze top-third LLM layers (lowest diffusion causal cost in `MECH_INTERP.md` T1d), add $\lambda_{\text{KL}} D_{\text{KL}}(P_{\text{LoRA}} \| P_{\text{base}})$ on text-only passes, and warm up an upgraded temporal/resampler projector before enabling LoRA. | Colab G4 / A100 Stage 2 |
| **P4** | **Latent-Space Synthetic Co-Training** | Fit `Text/Char -> 384-d Stage-1 CTC latent` forward model + empirical noise on 8,072 real trials; co-train Stage 2 with 100k–500k diverse open-vocab English sentences in latent space (zero phonemes, no spike sim-to-real gap). | PC / Colab G4 |
| **P5** | **TTS Audio-Manifold Distillation** | Synthesize TTS for the 8,072 training sentences → extract Aero audio-encoder continuous frame features → frame-align neural encoder (Soft-DTW / CTC-guided) & co-train Stage 2 with 100k TTS audio embeddings. | Colab G4 / A100 |
| **P6** | **Blank/Silence Soft Compression (CIF)** | Use E3 char-CTC `(1 - p_blank)` weights to softly pool silence/blank frames before the projector (100% continuous, shorter speech-dense token stream). | Stage 2 ablation |
| **P7** | **Multi-Scale Conv1d Frontend (E5)** | Replace fixed 40 ms Gaussian smooth + stride-5 patching with overlapping multi-scale Conv1d to recover 20–50 ms consonant burst / VOT cues. | Stage 1 → Stage 2 |
