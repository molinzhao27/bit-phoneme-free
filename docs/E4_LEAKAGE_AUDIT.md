# E4 joint T15 and T12 leakage audit

Both test sets retain every original trial in cache order. Validation excludes every prompt in either test set. Training excludes every occurrence of every prompt in either original validation or test set. Matching uses `textmetrics.normalize` on the sentence presented to the model.

| Participant | Split | Original trials | Retained | Excluded |
|---|---|---:|---:|---:|
| T15 | train | 8,072 | 7,608 | 464 |
| T15 | val | 713 | 677 | 36 |
| T15 | test | 713 | 713 | 0 |
| T12 | train | 8,800 | 8,291 | 509 |
| T12 | val | 440 | 431 | 9 |
| T12 | test | 440 | 440 | 0 |
| JOINT | train | 16,872 | 15,899 | 973 |
| JOINT | val | 1,153 | 1,108 | 45 |
| JOINT | test | 1,153 | 1,153 | 0 |

## Distinct shared prompts across the participant union

| Split pair | Before | After |
|---|---:|---:|
| train × val | 426 | 0 |
| train × test | 456 | 0 |
| val × test | 39 | 0 |

The two test sets share 13 distinct prompts. Keep both participants’ recordings in their respective evaluations. Shared training-only prompts also remain eligible.

## Using the manifest

The JSON lists zero-based original cache indices for each participant and split. Split fingerprints use SHA-256 over ordered UTF-8 JSON arrays of raw references and normalized keys. The loader verifies the fingerprints and exclusions before reading neural features. Retain the participant, source split and returned `trial_id` when joining predictions to references.

Use the retained training rows for every supervised stage and single-participant control, including character CTC, tokenizer fitting and prior estimation. Use the cleaned validation rows for checkpoint selection and tuning. Earlier full-train supervised checkpoints require retraining for this protocol. This audit measures exact prompt overlap. Near duplicates, SSL exposure and LM pretraining require separate analyses.

## Stage-2 batching and day adapters

Pass the joint training rows to BIT’s `GroupBatchSampler` to form single-participant batches. When using `SpikingDatasetForDecoding` after `create_llm_labels`, wrap each participant’s rows separately with its string dataset name and `targets_name="labels"`, then join the wrappers using `torch.utils.data.ConcatDataset` before constructing the sampler. A single decoding wrapper assigns one read-in ID to all its rows.

T15 uses `dataset_name=0` (512 channels) and T12 uses `dataset_name=1` (256 channels). Dispatch raw-channel adapters by dataset and use the original `day_idx` within each. For an adapter shared after the read-in, pass `joint_day_idx` as the adapter day ID. T15 keeps its local indices. T12 adds one plus the largest original T15 day index across all three splits. Negative sentinel IDs are preserved.

Run from the repository root to regenerate both files.

```sh
python scripts/build_e4_manifest.py --t15-cache data/processed/t15_b2t25_cache.h5 --t12-cache data/processed/t12_b2t24_cache.h5
```
