# Anti-phoneme training: a decoder trained not to use the sound code

Rules fixed 2026-11-05, before any code ran on data. Asked by the user on 2026-11-05: "can we train *against* the
phoneme labels? … can we train specifically to *not* use it?" ("we can build it"). The context: show whether these
speech-motor arrays carry any word information beyond the speech-sound code, as groundwork for placing future
arrays in the temporal lobe.

## 1. What is trained against, and where

- **Recipe:** arm B AR exactly (B_ssl_s42: SSL init, Aero AR, BIT's sentence stage, 150 epochs, val greedy WER
  picks BEST), plus an adversary on the encoder's **read-in output** (layer 0).
- **Why the read-in.** It's a per-frame linear map of the raw arrays (one 100 ms patch, 2,560 → 384), before the
  encoder mixes anything over time.
  - An adversary on the encoder *output* can be beaten by repackaging: the encoder reads the sound code inside and
    hands the LLM a whole-word code.
  - At the read-in, the encoder can only drop input directions. It can't integrate over time, and it can't hide
    information nonlinearly. Later layers can only use what the read-in keeps.
- **What the adversary may not read: which sound of the current word is happening now.**
  - It is told the word: its target is the frame's phoneme among the current word's phonemes (a softmax restricted
    to them).
  - Its input is a ±500 ms window of read-in frames.
  - Its baseline knows the word token's own phoneme frequencies (the word and how long each sound lasts), but not
    their order or timing.
  - Speech frames inside words only; words with one distinct phoneme are skipped.
- **What is allowed:** anything about which word is being said (lexical, semantic, planning), whether sustained over
  the word or before it; silence frames; whether speech is happening.
- **Penalty.** Per frame, the encoder gets −λ · min(CE_adv, CE_base). It pushes the adversary down to the baseline,
  never below it, so the adversary can't be driven into an informative anti-code.
- **Adversary training.**
  - Architecture: conv1d, kernel 11, hidden 256, three layers.
  - Its own Adam (lr 1e-3), one step per training batch on detached features.
  - Re-initialised every 2,000 steps (~2 epochs).
  - λ ramps up linearly over the first 2,000 steps.
- **Labels:** arm A's frame alignment (the label cache), train split only. Trials are aligned by order, verified by
  sentence and frame count for every trial.
- **Default off.** Without `--anti-phoneme`, train_stage2.py and run.json are unchanged; tests prove it.

## 2. The gate: a fresh, stronger probe (the main measure)

- **Probe:** a new conv probe trained after training on the frozen read-in output: ±1 s window, hidden 512, same
  restricted target and baseline.
  - It trains on train-split frames with early stopping on held-out train trials.
  - It is scored on BIT-val as information beyond the word baseline, in bits per speech frame, with a trial-cluster
    bootstrap (2,000 draws).
- **Positive control, first:** the same probe on B_ssl_s42's read-in output must show ≥ 0.10 bits with the CI's
  lower bound > 0.05. If it doesn't, the probe can't see the code, and we stop.
- **Pass:** the CI's upper bound is ≤ 0.05 bits per frame.

## 3. Choosing λ (short checks, AR, 10 epochs)

- **Checks:** λ = 0 (plumbing control: the adversary trains, no penalty), then 0.3, 1 and 3. Each stops after the
  epoch-10 eval. The gate runs on the read-in of its BEST at that point (epoch 5 or 10, whichever has the lower val
  WER, as BIT keeps it).
- **λ = 0** must land within 6 pp of B_ssl_s42's epoch-10 val WER (about 2 seed SDs). Otherwise the plumbing changed
  training: stop.
- **Pick** the smallest λ > 0 that passes the gate.
- **If none passes,** run one check at λ = 10. If that also fails, stop and report that the sound code couldn't be
  trained out of the read-in, as with the erasers.

### 3a. Amendment, 2026-11-06 (user: "go"), after the λ ≤ 3 checks and before any λ ≥ 10 result

The λ ≤ 3 checks didn't push on the read-in: the penalty's gradient there was ~1.5–5% of the word loss's (§6). So
the grid is rescaled by gradient, not by loss.

- **Checks:** λ = 10, 30, 100, 300 (penalty roughly 0.15, 0.5, 1.5 and 5× the word loss's gradient at the read-in).
  Same recipe, same epoch-10 stop, same gate on the BEST read-in.
- **Plumbing:** the λ = 0 rule is replaced by the zero-gradient check (§6: at λ = 0 the penalty's gradient is exactly
  0, and the adversary draws no random numbers from the main stream). The 6 pp window around one seed was too tight:
  the B seeds alone span 38.5–44.3% at epoch 10. The λ = 0 check stays as the λ curve's zero point.
- **Pick:** the smallest of 10 / 30 / 100 / 300 that passes the gate; then the full run of §4 at that λ.
- **If none passes,** stop and report that the sound code couldn't be trained out of the read-in, even with the
  penalty dominating the read-in's gradient.
- **Descriptive, for every λ:**
  - the online adversary's CE at evals 1 and 2 (did the penalty push it toward the baseline, 1.01?);
  - epoch-10 val WER;
  - the read-in output's participation ratio on val, against λ = 0's (did the read-in drop a few directions or
    nearly everything?).

## 4. The full run and its reading

- **Run:** `B_ssl_antiphon_s42`, 150 epochs at the chosen λ, BEST by val WER as always. Its BEST read-in must also
  pass the gate; if it doesn't, the WER is reported but not read as "without the sound code".
- **Readout:** test greedy WER and BERTScore against B AR's three seeds (mean 31.68%, SD 3.05) and the nulls.
- **Retained share:** R = (null − WER_anti) / (null − mean WER_B), with null = the run's own shuffled-brain WER and a
  paired trial bootstrap against B_ssl_s42.
- **Reading, fixed now:**
  - **R ≤ 0.2:** "with the sound-by-sound code removed at the input stage, word decoding fails". No separable
    non-sound word signal was found.
  - **R ≥ 0.8:** "word decoding survives without it". These arrays carry word information beyond the sound code.
  - **In between:** partial, read together with the λ curve.
- **Descriptive:**
  - the λ curve (epoch-10 val WER against probe bits);
  - the fresh probes on the encoder output (word-conditioned, and the plain 40-class phoneme probe);
  - the subspace transplant of §6i on the final model, if useful.
- **Diffusion:** the same λ (~30 GPU-h), only after the AR result and with the user's OK.

## 5. Limits

- **A linear read-in can only drop directions.** If a whole-word signal shares input directions with the sound
  code, it is dropped too. So a collapse shows that no *separable* non-sound word signal exists, not that none
  exists at all.
- **Probe-limited:** information a ±1 s conv probe can't read isn't measured.
- **Labels:** arm A's alignment leads the microphone by ~0.5 s on day 25. It is consistent with the neural data
  (arm B's phoneme code peaks at lag 0), so the adversary's window covers it.
- **Copy task:** reading, planning and speaking are locked together, so "word information" here can't be split
  into those parts.
- **One seed;** AR first.

## 6. Status and results

- **Positive control (host-2 job 418, 2026-11-05):** the fresh probe reads 0.827 bits per speech frame beyond the word
  [0.789, 0.864] from B_ssl_s42's read-in, and 0.843 [0.808, 0.879] from B diffusion s42's (accuracy 0.83 among the
  word's own phonemes). The control passes, so the probe sees the sound code the adversary has to remove.
- **Training smoke (host-2 job 419, `--limit 24 --epochs 2`, lam1):** ran end to end in BIT's training loop: labels
  aligned for every trial, the adversary trained and logged its stats, the penalty ramped, BEST was saved and
  slimmed. Not read as a result.
- **λ checks (2026-11-06, run ahead of arm C's seed runs at the user's request; 32 min each; records
  `results/anti_phoneme/checks/`, gates `results/anti_phoneme/probe/<entry>/layer_0/`). Outcome by §3: stop.**

  | λ | Val WER, epoch 5 / 10 | Online adversary CE, evals 1 / 2 (base 1.01) | Fresh probe, bits beyond the word [CI] | Gate |
  |---|---|---|---|---|
  | 0 | 53.5 / 46.6% | 0.435 / 0.382 | 0.820 [0.782, 0.862] | fails |
  | 0.3 | 49.9 / 43.0% | 0.424 / 0.380 | 0.836 [0.797, 0.873] | fails |
  | 1 | 52.8 / 44.6% | 0.425 / 0.382 | 0.825 [0.787, 0.864] | fails |
  | 3 | 45.0 / 39.0% | 0.429 / 0.392 | 0.803 [0.769, 0.838] | fails |

  - **Plumbing rule fails by 0.8 pp:** λ = 0 ends epoch 10 at 46.6%, against B_ssl_s42's 39.8% (window 6 pp). λ = 0
    gives exactly no gradient (checked below) and the adversary draws no random numbers from the main stream, so
    the run is the B_ssl_s42 recipe; the gap is run-to-run nondeterminism on the GPU. The B seeds' own epoch-10 values
    are 39.8 / 44.3 / 38.5% (s43 was 72.4% at epoch 5), so the 6 pp window around one seed was too tight. By the rule
    as written, the line stops here.
  - **No λ passes the gate**, and nothing moved: the fresh probe reads the same as the control (0.827), and the
    training-time adversary's loss is the same at every λ. Per §3 the next step would have been λ = 10.
  - **Why (diagnostic, not a result; `ops/anti-phoneme/grad_check.py`, `results/anti_phoneme/grad_check.json`):** one
    short training run (24 trials, λ fixed at 1) with the gradients of the penalty and of the word loss on the read-in
    measured separately.
    - The path works: the hooked read-in output carries gradient, and at λ = 0 the penalty's gradient is exactly 0.
    - It is tiny: on the read-in's linear weight, the penalty's gradient is 5 × 10⁻⁴ of the word loss's (norm 0.27–0.43
      vs 570–600 while the adversary still had to learn; median per-weight ratio the same, 90th percentile 3 × 10⁻³).
      After ~20 batches the adversary memorises the 24 trials and its gradient collapses, so later rows understate it.
    - Rough scale for the real checks: an adversary at CE ~0.4 gives a read-in gradient of ~0.3, and the word loss at
      train loss ~1.4 gives ~20, so λ = 1 is ~1.5% of the read-in's gradient and λ = 3 ~5%. The grid assumed equal
      loss scales mean equal gradients; the LLM path makes the word loss's gradient on the read-in ~100× larger. So
      these checks didn't test the question, and λ = 10 (~15%) probably wouldn't either.
  - **Amendment adopted (user, 2026-11-06: "go"):** checks at λ = 10 / 30 / 100 / 300, rules in §3a. Run on the GPU
    host after the arm C seed run in progress and before the next one.
- **λ checks, amended grid (2026-11-06, 32 min each; readout `results/anti_phoneme/lambda_curve.{md,json}` via
  `ops/anti-phoneme/readout.py`). Outcome by §3a: no λ passes, so the line stops:** the sound code couldn't be
  trained out of the read-in, even with the penalty dominating the read-in's gradient.

  | λ | Val WER, epoch 5 / 10 | Online adversary CE, evals 1 / 2 (base 1.01) | Fresh probe, bits beyond the word [CI] | Read-in participation ratio |
  |---|---|---|---|---|
  | 0 | 53.5 / 46.6% | 0.435 / 0.382 | 0.820 [0.782, 0.862] | 30.1 |
  | 0.3 / 1 / 3 | 39.0–44.6% at 10 | 0.38–0.39 at 2 | 0.80–0.84 | 31.0–34.7 |
  | 10 | 47.3 / 43.6% | 0.472 / 0.457 | 0.746 [0.710, 0.783] | 26.4 |
  | 30 | 55.7 / 52.6% | 0.621 / 0.652 | 0.560 [0.526, 0.594] | 11.3 |
  | 100 | 74.4 / 67.9% | 0.848 / 0.908 | 0.527 [0.486, 0.570] | 6.5 |
  | 300 | 81.5 / 74.3% | 0.949 / 1.016 | 0.546 [0.508, 0.583] | 4.9 |

  - **The penalty now works on its own adversary and still fails the gate.** At λ 300 the online adversary is at the
    baseline (0.00 bits at eval 2), yet a fresh probe reads 0.55 bits, two-thirds of λ 0's. The fresh probe's bits
    stop falling after λ 30 (0.56 → 0.53 → 0.55), while word decoding keeps getting worse (52.6 → 74.3%).
  - **The read-in collapses:** its participation ratio falls from ~30 to 4.9, so the read-in squeezes into a few
    high-variance directions, and the sound code is still readable from it.
- **Diagnostic, rules fixed before it ran (2026-11-06; not a result, the stop stands):** why the fresh probe still
  reads what the online adversary can't. Two fresh probes on λ 0 and λ 300's read-in, otherwise as the gate:
  - **D1, the adversary's view:** per-frame LayerNorm input instead of per-feature z-scoring (`--input-norm layer`).
    If λ 300 reads ≤ 0.1 bits here while λ 0 still reads ≥ 0.5, the encoder hid the code by scale: it shrank the
    sound directions, which the adversary's normalisation leaves small and the gate's z-scoring restores.
  - **D2, the adversary's window:** ±500 ms instead of ±1 s (`--window 5`). If λ 300 reads ≤ 0.1 bits here, the code
    left over lies beyond the adversary's window.
  - **Neither:** the online adversary lost a moving-target race (it trains one step per batch on a changing encoder;
    a fresh probe trains to convergence on a frozen one).
  - A redesign that would follow from D1 or D2 (an adversary on whitened input, or with a wider window) is the user's
    call, not part of this line.
- **Diagnostic result (GPU host 1 CPU, 2026-11-06, 21 min; `results/anti_phoneme/probe_diag/`): neither, so the online
  adversary lost a moving-target race.**

  | Fresh probe on the read-in | λ 0 | λ 300 |
  |---|---|---|
  | Gate (z-scored, ±1 s) | 0.820 [0.782, 0.862] | 0.546 [0.508, 0.583] |
  | D1, the adversary's view (per-frame LayerNorm, ±1 s) | 0.828 [0.787, 0.871] | 0.515 [0.473, 0.556] |
  | D2, the adversary's window (z-scored, ±500 ms) | 0.810 [0.770, 0.851] | 0.559 [0.522, 0.596] |

  - The code isn't hidden by scale (D1) or outside the adversary's window (D2): a fresh probe with the adversary's
    own view or window still reads 0.52–0.56 bits from λ 300's read-in, where the online adversary read 0.00.
  - What's left: the online adversary trains one step per batch and is reset every ~2 epochs, while the encoder keeps
    changing under it; a fresh probe trains to convergence on the frozen read-in (6–7 epochs) and finds the code.
    Its hidden size (512 vs 256) also differs and wasn't isolated.
  - So, as with LEACE + the adversarial eraser and the articulation residual, training against the sound code
    shrinks what a given reader sees without removing it from the signal.
