# Paired Locked-Test Comparison: Diffusion Threshold `t=1.0` vs. `t=0.9` (Baseline)

Paired 10,000-trial bootstrap 95% CIs (`seed=0`) computed directly from the locked `BIT-test` baseline CSVs (`pc:689–694`).

| Checkpoint | Split (`n`) | `t=0.9` WER (passes) | `t=1.0` WER (passes) | **ΔWER (`t=1.0 - t=0.9`)** | 95% CI | Sig |
|---|---:|---:|---:|---:|---|---|
| T15 Arm A (`s42`) | `test` (713) | 15.68% (2.73) | 15.37% (10.76) | **-0.31 pp** | `[-0.53, -0.13]` | `True` |
| T15 Arm B (`s42`) | `test` (713) | 21.74% (3.36) | 20.99% (10.84) | **-0.75 pp** | `[-1.12, -0.40]` | `True` |
| T12 Arm B (`s42`) | `test` (440) | 30.93% (3.75) | 29.91% (10.60) | **-1.02 pp** | `[-1.59, -0.51]` | `True` |
