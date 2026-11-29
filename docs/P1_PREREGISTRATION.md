# Pre-Registration: Locked P1 Diffusion Prior-Swap Evaluation (`BIT-test` + T12 Replication)

**Frozen prior to any `BIT-test` or T12 P1 evaluation** (approved by independent science review [Astra] and code audit [Fable] after audited `BIT-val` controls in `results/stage2/p1_controls/{A,B}_t{09,10}_bv1/`).

## 1. Frozen Single Cross-Arm Decoding Configuration

One single hyperparameter configuration is locked identically across **all** checkpoints, arms, thresholds, and participants (zero per-arm tuning):

- **Prior subtraction:** `prior_mode = unigram_b2t` (`α = 0.5`), computed strictly from the run's **own** training split (`dataset["train"]`, verified against `run.json["n"]["train"]`).
- **Base LM restoration:** `base_mode = base_causal` (`β = 0.35`), using the model's own frozen base weights via `disable_adapter()` (`block_size = 1`, exact lower-triangular causal mask).
- **Candidate gating & protections:** `top_k_cond = 32`, `apply_only_on_base_valid = True` (`bv1`), `eos_protect = True`, `conf_gate = None`, `renorm_temp = False`.
- **Comparator:** raw baseline `(α = 0, β = 0, force_topk = False)` at the exact same threshold and trial set.
- **Evaluated trials:** 100% of trials in the target split (`n = 713` for T15 `BIT-test`; `n = 440` for T12 `BIT-test`).

## 2. Pre-Registered Evaluation Matrix

### Primary T15 Locked Evaluation (`brandman_2024_text`, `split = test`, `n = 713`)
1. `A_ssl_aero-1-audio-diffusion_s42` at `threshold = 1.0`: `baseline` vs `unigram_b2t (0.5, 0.35)`.
2. `B_ssl_aero-1-audio-diffusion_s42` at `threshold = 1.0`: `baseline` vs `unigram_b2t (0.5, 0.35)`.

### Secondary T15 Speed–Accuracy Evaluation (`split = test`, `n = 713`, with Mandatory Rule 1 Gate)
3. `A_ssl_aero-1-audio-diffusion_s42` at `threshold = 0.9` (own threshold; must pass Rule 1 against `decodes/test_greedy_real.csv`, exit code 3 on failure): `baseline` vs `unigram_b2t (0.5, 0.35)`.
4. `B_ssl_aero-1-audio-diffusion_s42` at `threshold = 0.9` (own threshold; must pass Rule 1 against `decodes/test_greedy_real.csv`, exit code 3 on failure): `baseline` vs `unigram_b2t (0.5, 0.35)`.

**Rule 1 Gating & Sanity Anchor:** Each arm's `t = 1.0` primary job is submitted with a hard queue dependency (`--after`) on that arm's `t = 0.9` job. If the `t = 0.9` Rule 1 reproduction gate fails (`rc = 3`, `< 90%` exact match or `> 0.5 pp` WER drift vs `decodes/test_greedy_real.csv`), that arm's `t = 1.0` primary job MUST NOT execute until the environment discrepancy is diagnosed and resolved. As an additional sanity anchor, Arm B's `BIT-test` baseline should match the prior threshold sweep (`pc:659`, ~21.74% at `t = 0.9`, ~20.99% at `t = 1.0`).

*(Exploratory validation-only settings — Arm A `seen_b2t (3.5, 0.6)` and Arm B `unigram_b2t (0.8, 0.5)` — are explicitly EXCLUDED from `BIT-test`.)*

### Pre-Registered Independent Participant Replication (T12, `willett_2023_text`)
5. `T12_B_ssl_aero-diff_s42` on T12 `split = test` (`n = 440`) at `threshold = 1.0` (plus `t = 0.9` Rule 1 check against `decodes/test_greedy_real.csv`), deriving **both** the unigram BPE token prior and novelty word counts strictly from T12's own 8,800 training sentences.

## 3. Primary Endpoint & Decision Rule

- **Primary metric:** Corpus WER difference (`P1 - baseline`, percentage points) with paired 10,000-trial bootstrap 95% CI (`seed = 0`).
- **Joint claim rule ("P1 improves WER in both T15 arms at `t = 1.0`"):** Both Arm A and Arm B 95% CIs must lie strictly below `0.00 pp`. Both arms will be reported verbatim regardless of outcome.
- **Secondary metrics (reported with denominators):** Non-novel-trial WER, exact match, novel-word recall (split by exact-tokenizer `1-BPE` vs `m-BPE`), novel-word precision, rare-word (`1–2×` train count) recall, `Snap→Known`, `S/D/I` edits, wall time, and peak CUDA VRAM.
- **Note on provenance:** Earlier project sweeps already reported Arm B `BIT-test` threshold numbers (`CLAUDE.md`); this run is strictly the **first locked P1 prior-swap evaluation** on `BIT-test`.
