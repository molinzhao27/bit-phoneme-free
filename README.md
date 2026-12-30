# Phoneme-Free Speech BCI Decoding & Interpretability

End-to-end intracortical speech decoding on Brain-to-Text '25 (participant T15) and Brain-to-Text '24 (T12) without an intermediate phoneme stage—built around **BIT** ([Zhang et al., ICLR 2026](https://arxiv.org/abs/2511.21740), [`yzhang511/bit`](https://github.com/yzhang511/bit)).

**Central question.** BIT trains a neural transformer encoder on phoneme labels before connecting it to a language model. Can we remove phoneme supervision altogether using self-supervised pretraining, contrastive sentence alignment, and block-diffusion decoding—and what representations do the resulting decoders actually rely on?

---

## Key Findings

All sentence results below use **free generation** (greedy decoding, zero teacher forcing) on T15 `BIT-test` (713 trials) or `BIT-val` (713 trials), with seen and unseen sentences tracked separately. Full audit: [`results/SUMMARY.md`](results/SUMMARY.md).

### 1. Upstream BIT Audit & Leak-Free SSL Pretraining
- **Phoneme reproduction:** `8.91%` PER on `BIT-val` (paper: `8.87%`).
- **Two upstream caveats:** BIT's released sentence stage writes the phoneme checkpoint to an unread config key (training from random init), and its default evaluator is teacher-forced. Every run here loads checkpoints explicitly and scores free generation.
- **60 h human SSL pretraining** (T15 + T12 + Kunz sentence sessions, threshold crossings only): after removing a Gaussian-smoothing mask leak, masked-bin validation $R^2$ is **0.042** (T15) and **0.033** (T12) vs. $\le 0$ for no-learning baselines.

### 2. Contrastive Alignment (Arm C, Stage 1 — No LLM, No Phonemes)
Aligning the SSL encoder directly to frozen LLM sentence embeddings retrieves the exact sentence among 704 candidates **32.3%** of the time on `BIT-test` (**61.2%** top-5; chance `0.14%`), with identical accuracy on unseen sentences (`32.3%`).

### 3. Block-Diffusion Decoding (Arm B, Stage 2 — No Phoneme Stage)

| Decoder (LLM + training objective) | BIT-test WER | Seen / Unseen |
| :--- | :---: | :---: |
| **Aero-1-Audio, block diffusion** | **21.76%** | 10.4% / 23.2% |
| Qwen2.5-1.5B-Instruct, block diffusion | 23.65% | 15.4% / 24.7% |
| Fast-dLLM v2 1.5B, block diffusion | 25.22% | 15.2% / 26.5% |
| BIT released checkpoint (re-evaluated free-gen) | 33.6% | 11.5% / 36.4% |
| Aero-1-Audio, autoregressive | 34.23% | 19.7% / 36.1% |
| Qwen2.5-1.5B-Instruct, autoregressive | 55.66% | 26.7% / 59.3% |

- Switching the same LLM (Aero-1-Audio) from autoregressive to **block-diffusion training** drops WER by **−12.47 pp** (`[−14.52, −10.54]`). Strict left-to-right decoding of the diffusion model costs only `+1.2 pp`, so the gain comes from the training objective rather than generation order.
- Adding a conformer-conv temporal frontend and physical-array block-orthogonal alignment (`T15_E5a_confconv_ortho4x128_diff_s42`) reaches **14.25% `BIT-val` WER**.

### 4. What the Decoders Rely On (Mech-Interp, Probes & Phoneme Erasure)
- **Sound-alike errors:** Diffusion substitutions are far more phonetically similar to the target word (`25.9%` vs. `16.1%` for autoregressive; chance `~2.7%`), indicating stronger reliance on speech-motor cortex input and less on the language prior.
- **Cortical ablations:** Dropping ventral area 6v or area 55b costs `~20–25 pp`, while dorsal 6v costs only `1–2 pp`; v6v carries the largest share of phonetic detail.
- **Probes, foils, and erasure:** Includes LEACE / adversarial phoneme-erasure controls ([`docs/ANTI_PHONEME.md`](docs/ANTI_PHONEME.md)), articulation residuals ([`docs/ARTICULATION_RESIDUAL.md`](docs/ARTICULATION_RESIDUAL.md)), linguistic probes/foils ([`docs/PROBES_FOILS.md`](docs/PROBES_FOILS.md)), and Phase 0–2 hidden-state / LoRA mechanistic interpretability ([`docs/MECH_INTERP.md`](docs/MECH_INTERP.md)).

---

## Repository Layout

```text
src/bit_experiments/   SSL, contrastive alignment, block-diffusion Stage 2, probes & mech-interp
scripts/               Entry points for pretraining, training, decoding, ablations & analysis
configs/               Experiment configs and BIT baseline overrides
docs/                  Design notes, audit logs, and analysis writeups
results/               Summary metrics, CSVs, and lightweight analysis outputs
figures/               Training and analysis plots
tests/                 Unit and regression tests (CPU)
external/bit           Pinned upstream BIT submodule (f107ae9)
```

---

## Quickstart

```bash
git clone --recurse-submodules https://github.com/molinzhao27/bit-phoneme-free.git
cd bit-phoneme-free
uv sync --extra dev          # or: pip install -e ".[dev]"
pytest -q                    # fast CPU test suite
```

Raw datasets (Brain-to-Text '25, Brain-to-Text '24, and Kunz sentence sessions) are gitignored under `data/raw/`; see [`docs/PRETRAIN_DATA.md`](docs/PRETRAIN_DATA.md) for sources and checksums.

```bash
# 1. Human SSL pretraining
python scripts/build_ssl_corpus.py
python scripts/pretrain_ssl.py
python scripts/export_finetune_core.py

# 2. Contrastive sentence alignment (Arm C, Stage 1)
python scripts/cache_text_targets.py
python scripts/train_stage1.py --out checkpoints/stage1/C_l14_b1024_s42

# 3. Free-generation Stage 2 training & evaluation
python scripts/train_stage2.py --name B_ssl_aero-diff_s42 --arm B \
    --init checkpoints/ssl_human/BEST_core
python scripts/evaluate_decodes.py summarize
```

---

## Related Repositories

| Repository | Focus |
| :--- | :--- |
| **`bit-phoneme-free`** *(this repo)* | BIT audit, SSL pretraining, contrastive alignment, block-diffusion LLM decoding, and mechanistic interpretability |
| [`chronic-bci-drift`](https://github.com/molinzhao27/chronic-bci-drift) | Multi-timescale chronic drift geometry and low-shot physical-array orthogonal recalibration |
| [`causal-speech-bci`](https://github.com/molinzhao27/causal-speech-bci) | Strictly causal streaming neural-to-text decoding + on-device iOS/Apple Silicon & Android Speech BCI Studio |
| [`KunzInnerSpeechReproduction`](https://github.com/molinzhao27/KunzInnerSpeechReproduction) | Isolated-word inner-speech reproduction & extension of Kunz et al. 2025 (*Cell*) |
