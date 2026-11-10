# B1a: when each array carries phoneme information

Rules: docs/MECH_INTERP.md §6f.

62334 frames, 713 BIT-val trials. Lag = window start relative to the frame (arm A's alignment).

**Primary (55b − v6v, half-max centroid): -148 ms [-166, -116] → 55b earlier.**

| Array | Peak bits | Peak lag (ms) [CI] | Centroid (ms) [CI] | Bits at 0 ms |
|---|---|---|---|---|
| v6v | 1.001 | 40 [40.0, 40.0] | -11 [-41, -8] | 0.987 |
| a4 | 0.729 | 0 [0.0, 0.0] | -11 [-29, 5] | 0.729 |
| 55b | 0.638 | 0 [-40.0, 0.0] | -159 [-179, -140] | 0.638 |
| d6v | 0.235 | 0 [0.0, 0.0] | 33 [13, 52] | 0.235 |

Centroid differences (ms): v6v - a4 -0 [-30, +18]; v6v - 55b +148 [+116, +166]; v6v - d6v -44 [-77, -25]; a4 - 55b +148 [+116, +170]; a4 - d6v -44 [-75, -24]; 55b - d6v -192 [-225, -159]
