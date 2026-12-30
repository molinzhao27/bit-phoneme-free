# Phoneme-Free Speech BCI Decoding & Interpretability

End-to-end intracortical speech decoding on **Brain-to-Text '25** (participant T15) and **Brain-to-Text '24** (participant T12) without an intermediate phoneme stage—built around **BIT** (*BraIn-to-Text*, Zhang et al., ICLR 2026).

**Central question.** BIT trains a neural transformer encoder on phoneme labels before connecting it to a language model, and reports that skipping the phoneme stage fails. Can we replace phoneme supervision with self-supervised pretraining, contrastive sentence alignment, and **block-diffusion LLM decoding**—and what neural features do the resulting decoders actually rely on?

![Method overview: three arms and autoregressive vs. block-diffusion training](figures/method_overview.png)

---

## Experimental Design

Every arm starts from the same 60-hour self-supervised neural encoder (`BEST_core`) and finishes with sentence-level LLM fine-tuning (LoRA) evaluated by **free generation** (greedy decoding, never teacher-forced):

- **Arm A (phoneme-first):** BIT's intended recipe—SSL encoder fine-tuned with phoneme CTC before Stage-2 sentence training.
- **Arm B (direct, phoneme-free):** skips the middle stage completely and trains the SSL encoder directly with a Stage-2 LLM using either **autoregressive** or **block-diffusion** training.
- **Arm C (contrastive-first, phoneme-free):** aligns the SSL encoder to frozen LLM sentence embeddings via in-batch contrastive learning (no LLM generation, no phoneme labels) before Stage 2.

Data splits follow BIT's protocol on T15: the official validation set is split in half into **BIT-val** (713 trials, used for checkpoint selection) and **BIT-test** (713 trials, held out for reporting); the unlabelled Kaggle competition holdout is never used. Because `11.4%` of `BIT-test` trials repeat a training sentence, **seen** and **unseen** sentences are always scored separately. Full audit: [`results/SUMMARY.md`](results/SUMMARY.md).

---

## Key Findings

### 1. Upstream BIT Audit & Leak-Free SSL Pretraining
- **Phoneme reproduction:** `8.91%` PER on `BIT-val` (paper: `8.87%`).
- **Two upstream code caveats:** in BIT's released repository (`yzhang511/bit@f107ae9`), (1) the sentence stage writes `--ft_ckpt` to an unread config key, leaving the neural encoder randomly initialized, and (2) the default sentence evaluator (`eval_llm.py`) is teacher-forced. Every experiment here loads checkpoints explicitly (verified tensor by tensor) and evaluates free generation.
- **60 h human SSL pretraining** (39.2 h T15 + 15.4 h T12 + 5.4 h Kunz sentence sessions; threshold crossings only): after auditing and removing a Gaussian-smoothing leak across mask boundaries, held-out masked-bin validation $R^2$ is **0.042** (T15) and **0.033** (T12), compared to $\le 0$ for no-learning baselines.

![Human SSL pretraining loss and validation R2 curve](figures/ssl_human_curve.png)

### 2. Contrastive Alignment (Arm C, Stage 1 — No LLM, No Phonemes)

Arm C tests whether aligning the SSL neural encoder directly to frozen LLM sentence representations can replace phoneme pretraining. Stage 1 mean-pools the encoder's patch outputs across each trial and trains with an in-batch InfoNCE contrastive loss (effective batch size 1024 via GradCache) against frozen layer-14 `Aero-1-Audio` sentence embeddings—using neither phoneme labels nor LLM text generation. Full analysis: [`docs/ARM_C.md`](docs/ARM_C.md).

- **Standalone retrieval generalizes to unseen sentences:** on `BIT-test` (704 unique sentences, chance `0.14%`), Stage 1 retrieves the exact sentence **32.3%** of the time (**61.2%** top-5), with identical accuracy on sentences never seen during training (**32.3%** top-1 / **61.4%** top-5). *(Auditing batch-padded evaluation uncovered a `+3.5 pp` smoothing leak at sequence ends that had inflated an earlier unmasked score to `35.8%`; all figures here use single-trial / pad-masked evaluation.)*
- **What Stage 1 encodes (matched-distractor controls):** in a 6-way forced-choice test against corpus distractors (chance `16.7%`), Stage 1 scores **92.1%** on random distractors, **88.9%** with same-word-count distractors, and **86.5%** with matched word count and character length—showing trial length explains little of its retrieval. Accuracy drops far more when distractors share surface wording (**59.6%** for the same opening two words; **72.2%** for top word overlap) than when they share meaning (**81.1%** for nearest `all-mpnet-base-v2` semantic neighbors).
- **Phoneme-light before Stage 2, rewritten by Stage 2:** a linear frame-level phoneme probe on the Stage-1 encoder actually drops below the raw input (`49.2%` vs. `54.8%` raw / `54.7%` SSL / `81.2%` Arm A). Once Stage-2 word-loss training runs, the encoder recovers frame-level phoneme information (`61.5–63.1%`), moves mostly out of Stage 1's coordinates (fixed-head retrieval drops from `32.3%` to `17.3%` AR / `13.5%` diffusion), and ends up matching direct Arm B rather than beating it (`29.2%` AR vs. B's `28.3–34.2%` across seeds; `22.7%` diffusion vs. B's `21.76%`).
- **Direct embedding decoding vs. decode-then-embed:** across the full 8,565-sentence corpus, Stage-1 neural embeddings retrieve the exact sentence **9.1%** of the time (BERTScore F1 `0.305`; 6-category k-means accuracy `26.8%` vs. `23.3%` majority), whereas decoding words first with Arm B diffusion and embedding the text reaches **81.2%** exact retrieval (`0.851` BERTScore F1; `72.7%` 6-category accuracy).

### 3. Block-Diffusion Decoding (Arm B, Stage 2 — No Phoneme Stage)

| Decoder (LLM + training objective) | BIT-test WER | Seen / Unseen |
| :--- | :---: | :---: |
| **Aero-1-Audio, block diffusion** | **21.76%** | 10.4% / 23.2% |
| Qwen2.5-1.5B-Instruct, block diffusion | 23.65% | 15.4% / 24.7% |
| Fast-dLLM v2 1.5B, block diffusion | 25.22% | 15.2% / 26.5% |
| BIT released checkpoint (re-evaluated free-gen) | 33.6% | 11.5% / 36.4% |
| Aero-1-Audio, autoregressive | 34.23% | 19.7% / 36.1% |
| Qwen2.5-1.5B base, no prompt, autoregressive | 43.75% | 21.3% / 46.6% |
| Qwen2.5-1.5B-Instruct, autoregressive | 55.66% | 26.7% / 59.3% |

- **Training objective is the largest lever:** switching the exact same LLM (`Aero-1-Audio`) from autoregressive to **block-diffusion training** drops `BIT-test` WER by **−12.47 pp** (`95% CI [−14.52, −10.54]`). Under diffusion, `Aero-1-Audio`'s audio post-training advantage shrinks from `~21 pp` to `1.9 pp`.
- **Training, not decoding order:** forcing strict left-to-right decoding on the block-diffusion model costs only `+1.2 pp`, showing the gain comes from the masked-denoising training signal rather than non-autoregressive inference order.
- **Null controls:** shuffled-input, noise, and prompt-only controls yield `99–142%` WER across every run.
- **Temporal frontend & array alignment (`E5a`):** adding a conformer-conv frontend and physical-array block-orthogonal alignment (`T15_E5a_confconv_ortho4x128_diff_s42`) reaches **14.25% `BIT-val` WER**.

### 4. Interpretability, Linguistic Probes & Phoneme Erasure
- **Sound-alike errors:** block-diffusion substitutions are much more phonemically similar to the ground-truth word (`25.9%` vs. `16.1%` for autoregressive; chance `~2.7%`), indicating stronger grounding in speech-motor cortex activity and less hallucination from the LM prior ([`results/stage2/phonetic_errors.md`](results/stage2/phonetic_errors.md)).
- **Cortical array ablations:** zeroing ventral area 6v or area 55b costs `~20–25 pp`, whereas dorsal 6v costs only `1–2 pp`; dropping v6v reduces phonetic sound-alike excess more strongly than dropping 55b ([`docs/EVAL_ABLATIONS.md`](docs/EVAL_ABLATIONS.md)).
- **Probes, foils & concept erasure:** includes closed-form LEACE and adversarial phoneme-eraser retraining ([`docs/ANTI_PHONEME.md`](docs/ANTI_PHONEME.md)), articulation-residual checks ([`docs/ARTICULATION_RESIDUAL.md`](docs/ARTICULATION_RESIDUAL.md)), minimal-pair linguistic foils ([`docs/PROBES_FOILS.md`](docs/PROBES_FOILS.md)), mouth-map analyses ([`docs/MOUTH_MAP.md`](docs/MOUTH_MAP.md)), and Phase 0–2 LoRA / hidden-state / Procrustes mechanistic interpretability ([`docs/MECH_INTERP.md`](docs/MECH_INTERP.md)).

---

## Repository Layout

```text
src/bit_experiments/   SSL, contrastive alignment, block-diffusion Stage 2, probes & mech-interp
scripts/               Entry points for pretraining, training, decoding, ablations & analysis
configs/               Experiment configs and BIT baseline overrides
docs/                  Design notes, audit logs, and analysis writeups
results/               Summary metrics, CSVs, and lightweight analysis outputs
figures/               Method overview and SSL training curves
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

Training uses BIT's environment (`configs/bit_requirements.txt`). Raw datasets (Brain-to-Text '25, Brain-to-Text '24, and Kunz sentence sessions) are gitignored under `data/raw/`; see [`docs/PRETRAIN_DATA.md`](docs/PRETRAIN_DATA.md) for sources and checksums.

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

---

## References

- **BIT:** Zhang et al., *A cross-species neural foundation model for end-to-end speech decoding*, ICLR 2026 ([arXiv:2511.21740](https://arxiv.org/abs/2511.21740), [`yzhang511/bit`](https://github.com/yzhang511/bit)).
- **Brain-to-Text '25 (T15):** Card et al., *An accurate and rapidly calibrating speech neuroprosthesis*, *NEJM* 391(7):609–618, 2024 ([doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132); Dryad [10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85)).
- **Brain-to-Text '24 (T12):** Willett et al., *A high-performance speech neuroprosthesis*, *Nature* 620:1031–1036, 2023 ([doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x); Dryad [10.5061/dryad.x69p8czpq](https://doi.org/10.5061/dryad.x69p8czpq)).
- **Inner Speech / Sentence Sessions:** Kunz et al., *Inner speech in motor cortex and implications for speech neuroprostheses*, *Cell*, 2025 ([doi:10.1016/j.cell.2025.06.015](https://doi.org/10.1016/j.cell.2025.06.015); Dryad [10.5061/dryad.gf1vhhn1j](https://doi.org/10.5061/dryad.gf1vhhn1j)).
- **Neural Data Transformers:** Ye & Pandarinath, *Representation learning for neural population activity with Neural Data Transformers*, *NBDT*, 2021.
- **Block & Masked Diffusion LMs:** Arriola et al., *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models*, ICLR 2025 ([arXiv:2503.09573](https://arxiv.org/abs/2503.09573)); Sahoo et al., *Simple and Effective Masked Diffusion Language Models*, NeurIPS 2024 ([arXiv:2406.07524](https://arxiv.org/abs/2406.07524)); Nie et al., *Large Language Diffusion Models*, 2025 ([arXiv:2502.09992](https://arxiv.org/abs/2502.09992)); Wu et al., *Fast-dLLM v2: Efficient Block-Diffusion LLM*, 2025 ([arXiv:2509.26328](https://arxiv.org/abs/2509.26328)).
- **Backbone LLMs & Methods:** Qwen Team, *Qwen2.5 Technical Report*, 2024 ([arXiv:2412.15115](https://arxiv.org/abs/2412.15115)); LMMs-Lab, [*Aero-1-Audio*](https://huggingface.co/lmms-lab/Aero-1-Audio) (2025); Hu et al., *LoRA*, ICLR 2022; Graves et al., *CTC*, ICML 2006; Belrose et al., *LEACE: Perfect linear concept erasure in closed form*, NeurIPS 2023; Zhang et al., *BERTScore*, ICLR 2020.
