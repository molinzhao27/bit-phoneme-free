# Master Research & Paper Pipeline (Main Conference + Drift Workshop)

**Owner:** Autonomous research & writing pipeline with mandatory **Astra** (science/design) and **Fable** (code/audit/hygiene) review gates at every stage.
**Compute Budget:**
- **Local `pc` (RTX 4070 12 GB, via `gq`):** Free / always-on. Runs ALL Stage-1 encoder experiments (`E5` frontend shootouts, `4×SO(128)` ablations), ALL inference/decoding evaluations (`P1`, `E9`), and ALL Paper 2 workshop controls.
- **Colab (`850.50 CU` balance as of 2026-11-29):** Reserved strictly for pre-gated Stage-2 Diffusion training runs (`G4/L4/A100` via headless `colab_supervisor.py` with `--slim-checkpoints --save-last-every-eval --resume`).
- **`vast3`:** OFF LIMITS until user clears power-rack issue (future RTX 5090).

---

## Track 1 — Main Conference Paper
**Working Title:** *Phoneme-Free End-to-End Block-Diffusion Neural Speech Decoding* (reserve "Closing the Cascade Gap" until the same-split interval vs. Fogg 8.95% earns it)
**Target:** Main ML / NeuroAI conference (NeurIPS / ICLR / ICML).
**Core Thesis (Astra-calibrated):** Does block diffusion compensate for weak temporal supervision, and how much of its advantage survives once transcripts supply phoneme-free character-level alignment (`E3a`)? Combines (1) multi-participant T15+T12 block-diffusion win & stability over AR (`-10.31 / -11.33 pp`), (2) phoneme-free character-CTC + augmentation + geometry-preserving `SO(D)` day adaptation closing the `5.8 pp` gap to phoneme-supervised Arm A (plus matched AR run from the winning char encoder to complete the 2×2 interaction), (3) `P1` inference-time shared-weight Prior-Swap (locked across T15 + T12), and (4) Stage-B upgrades (`E5` frontend → `E4` joint T15+T12 → `P3` KL anchor → gated `P4` synthetic latents) pushing toward `<10%` and the same-split `8.95%` Fogg cascade.

### Execution Stages & Mandatory Review Gates (Astra + Fable Audited)

| Stage | Goal | Experiments | Host / Est. CU | Gate (strictly on `BIT-val`) |
|---|---|---|---|---|
| **0** | Lock P1 decoding result across 2 participants | T15 Arm A + Arm B + T12 Arm B (`t=0.9` Rule-1 + `t=1.0` primary) | `pc` (`0 CU`) | Astra + Fable audit of `pc:689–694` |
| **A0 (FREE)** | Match Stage-1 baselines & screen `4×SO(128)` | `E3a_t15_char_aug_ortho4x128_ep300_s42` (`4×SO(128)` wire-paired) + `E3a_t15_char_base_ep300_s42` (300-ep plain control), `--val-only` | `pc` (`0 CU`) | Promote `4×SO(128)` if CER ≤ `11.38%` & WER within `0.3 pp` of `29.84%`; else keep full `ortho_pre` |
| **A (FIRST PAID)** | **Close the `5.8 pp` Arm B → Arm A gap (phoneme-free)** | Minimal 3-run T15 Stage-2 ladder (`--val-only`): **Row 2 FIRST** (`E3a_aug_E2` → Diff + `E1` + restored `E2`, joint CTC *off*), then Row 1 (plain 300-ep char-CTC → plain Diff), Row 3 (Row 2 + scaled `--aux-ctc` with loaded `ctc_head.bin`), + **matched AR run** from winning char encoder | Colab (`~150–220 CU`) | Spending gate `≥ 4 pp` over Arm B (`20.90% → ≤ 16.9%` val); parity claim requires upper 95% CI of `new - A` inside predeclared margin |
| **B1 (FREE)** | **Frontend shootout (`E5`)** | Overlapping multi-scale Conv1d stem + Conformer conv blocks on T15 Stage-1 Char-CTC (fixed adapter, `--val-only`) | `pc` (`0 CU`) | Advance to Stage 2 only if `≥ 1.5 pp` raw val WER gain + lower CER + 2-seed repeat |
| **B2** | **Cross-participant real data (`E4`)** | Joint T15+T12 Stage-2 E2E on winning Stage-A(+B1) recipe (per-participant read-ins & day IDs, matched total updates, overlap audit) | Colab (`~100–150 CU`) | Beat T15-only val WER on matched updates & report both participants |
| **B3** | **Text-prior anchor (`P3`) & gated synthetic latents (`P4`)** | `P3`: bounded KL anchor at fixed LoRA placement (if Stage A still shows lexical bias). `P4`: real-only vs real+shuffled-latent-same-text vs real+paired-synthetic (`≥ 1.0 pp` real-speech val gain + multi-BPE novel lift) | Colab (`~100–180 CU`) | Hard promotion gates before scaling; stop if synthetic doesn't transfer to real speech |
| **B4 / C** | **Reproducibility seeds, `E9` ensemble & manuscript** | 2nd/3rd seeds on winning endpoint → `E9` logit-averaged diffusion on `pc` (`0 CU`) → single locked `BIT-test` → `writeup/paper/` + Astra/Fable audit | Colab + `pc` | 100% macro-verified `make_facts.py` + `make_figs.py` |

---

## Track 2 — Companion Workshop Paper
**Working Title:** *The Geometry of Chronic Intracortical Drift on $SO(D)$: Diffusion-Like Dynamics, Anatomical Array Structure, and 5-Shot Recalibration*
**Target:** NeurIPS / ICLR NeuroAI / BCI / Geometric ML Workshop (4–8 pages).

### Already Completed (~80%)
1. **Longitudinal Drift Dynamics (T12, 119d):** Regularized low-rank shared Lie manifold ($r=4..8$) yields $\beta_{\text{geo}} = 0.92\text{–}1.25$ and explains why geodesic interpolation cuts CER by `-9.4 pp` while zero-shot extrapolation overshoots.
2. **Anatomical Array-Boundary Structure (T15, 20m):** Full-day `4×SO(128)` beats 3 wire-preserving random shuffles by `-1.98 pp` LM WER (day-clustered CI `[-4.39, -0.07]`) and `-1.54 pp` CER (`[-2.70, -0.34]`).
3. **3–5 Shot Recalibration + 20-Shot Crossover (T12 + T15):** `-10 to -11 pp` CER on T12 (3–5 shots, $r=4$ Lie vs full `SO(256)`); `-7.15 pp` LM WER vs rolling B2T affine (`[-9.70, -4.94]`) and `-3.13 pp` vs matched AffineTrack (`[-5.42, -1.12]`) on T15 at 5 shots, crossing over to affine at `N=20` (`+1.40 pp`).

### Remaining Must-Have Controls (~1.5h on `pc`, `0 CU`, Astra + Fable Audited)
- **W1:** Equalize Adam effective Frobenius update & L2 penalty (`SO(512)` `raw - raw^T` vs unconstrained `delta_w`) verified on matched minibatches for T15 `N=5`.
- **W2:** Lag-binned MSD + within-day split-half noise floor + session-block bootstrap & shuffled-date null across BOTH T12 (119d) and T15 (20m).
- **W3 (Astra must-have):** Re-run T15 anatomical `4×SO(128)` vs wire-shuffled control using **strictly causal calibration blocks** (excluding future blocks on days 31, 41, 43) with day-clustered CIs.
- **W4:** Draft workshop manuscript in `writeup/drift_workshop/` with Astra + Fable audit.
