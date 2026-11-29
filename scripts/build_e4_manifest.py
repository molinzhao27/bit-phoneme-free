#!/usr/bin/env python
"""Build the E4 decontamination manifest and Markdown audit from two BIT HDF5 caches."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments.joint_data import DATASETS, manifest_from_caches  # noqa: E402
from bit_experiments.t12_data import SPLITS  # noqa: E402


def audit_report(manifest):
    audit = manifest["audit"]
    counts = audit["counts"]
    lines = [
        "# E4 joint T15 and T12 leakage audit", "",
        "Both test sets retain every original trial in cache order. Validation excludes every prompt in either "
        "test set. Training excludes every occurrence of every prompt in either original validation or test set. "
        "Matching uses `textmetrics.normalize` on the sentence presented to the model.", "",
        "| Participant | Split | Original trials | Retained | Excluded |",
        "|---|---|---:|---:|---:|",
    ]
    for p in (*DATASETS, "joint"):
        for split in SPLITS:
            row = counts[p][split] if p != "joint" else {
                k: sum(counts[q][split][k] for q in DATASETS) for k in ("original", "kept", "removed")
            }
            lines.append(f"| {p.upper()} | {split} | {row['original']:,} | {row['kept']:,} | {row['removed']:,} |")
    lines.extend([
        "", "## Distinct shared prompts across the participant union", "",
        "| Split pair | Before | After |", "|---|---:|---:|",
    ])
    for pair, before in audit["union_intersections_before"].items():
        lines.append(f"| {pair.replace('_x_', ' × ')} | {before:,} | {audit['union_intersections_after'][pair]:,} |")
    lines.extend([
        "", f"The two test sets share {audit['shared_test_prompts']} distinct prompts. Keep both participants’ "
        "recordings in their respective evaluations. Shared training-only prompts also remain eligible.", "",
        "## Using the manifest", "",
        "The JSON lists zero-based original cache indices for each participant and split. Split fingerprints "
        "use SHA-256 over ordered UTF-8 JSON arrays of raw references and normalized keys. The loader verifies "
        "the fingerprints and exclusions before reading neural features. Retain the participant, source split "
        "and returned `trial_id` when joining predictions to references.", "",
        "Use the retained training rows for every supervised stage and single-participant control, including "
        "character CTC, tokenizer fitting and prior estimation. Use the cleaned validation rows for checkpoint "
        "selection and tuning. Earlier full-train supervised checkpoints require retraining for this protocol. "
        "This audit measures exact prompt overlap. Near duplicates, SSL exposure and LM pretraining require "
        "separate analyses.", "",
        "## Stage-2 batching and day adapters", "",
        "Pass the joint training rows to BIT’s `GroupBatchSampler` to form single-participant batches. "
        "When using `SpikingDatasetForDecoding` after `create_llm_labels`, wrap each participant’s rows "
        "separately with its string dataset name and `targets_name=\"labels\"`, then join the wrappers using "
        "`torch.utils.data.ConcatDataset` before constructing the sampler. A single decoding wrapper assigns "
        "one read-in ID to all its rows.", "",
        "T15 uses `dataset_name=0` (512 channels) and T12 uses `dataset_name=1` (256 channels). "
        "Dispatch raw-channel adapters by dataset and use the original `day_idx` within each. For an adapter "
        "shared after the read-in, pass `joint_day_idx` as the adapter day ID. T15 keeps its local indices. "
        "T12 adds one plus the largest original T15 day index across all three splits. Negative sentinel IDs "
        "are preserved.", "",
        "Run from the repository root to regenerate both files.", "",
        "```sh",
        "python scripts/build_e4_manifest.py --t15-cache data/processed/t15_b2t25_cache.h5 "
        "--t12-cache data/processed/t12_b2t24_cache.h5",
        "```", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t15-cache", required=True, type=Path)
    parser.add_argument("--t12-cache", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/e4_joint_manifest.json")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/E4_LEAKAGE_AUDIT.md")
    args = parser.parse_args()
    manifest = manifest_from_caches(args.t15_cache, args.t12_cache)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(audit_report(manifest), encoding="utf-8")


if __name__ == "__main__":
    main()
