"""CPU tests for the E4 prompt boundary, frozen row identities and BIT grouping."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import joint_data, t12_data
from bit_experiments.textmetrics import normalize
from utils.datasets import DATASET_TO_IDX, GroupBatchSampler, SpikingDatasetForDecoding
from torch.utils.data import ConcatDataset


def records(participant, prompts):
    data = {}
    channels = 512 if participant == "t15" else 256
    for split_number, (split, sentences) in enumerate(prompts.items()):
        rows = []
        for i, sentence in enumerate(sentences):
            # The largest T15 day occurs exclusively on an excluded trial.
            day = 10 if (participant, split, i) == ("t15", "train", 1) else (i % 3)
            if (participant, split, i) == ("t12", "test", 1):
                day = -1
            rows.append(dict(sentence=sentence, spikes=np.full((2 + i, channels), split_number * 10 + i,
                                                               dtype=np.float32),
                             block=i + 1, block_idx=np.asarray(i), day=("day", str(day)), day_idx=np.asarray(day)))
        data[split] = rows
    return data


@pytest.fixture
def datasets():
    t15 = records("t15", {
        "train": ["Train twin", "on Alpha!", " ON  beta", "alpha test", "beta test",
                  "ON BETA!!", "train twin?", "alpha test soon"],
        "val": ["alpha test", "on alpha", "BETA TEST!", "common val", "alpha test!"],
        "test": ["alpha test", "Shared test", "shared test!"],
    })
    t12 = records("t12", {
        "train": ["on beta", "on alpha", "beta test", "alpha test", "TRAIN TWIN", "alt"],
        "val": ["beta test", "on beta", "alpha test", "common val"],
        "test": ["beta test", "Shared test"],
    })
    return t15, t12


KEEP = {
    "t15": {"train": [0, 6, 7], "val": [1, 3], "test": [0, 1, 2]},
    "t12": {"train": [4, 5], "val": [1, 3], "test": [0, 1]},
}


@pytest.fixture
def frozen(tmp_path, datasets):
    paths = []
    for (p, name), data in zip(joint_data.DATASETS.items(), datasets, strict=True):
        cache_path = tmp_path / f"{p}.h5"
        t12_data.save_cache(data, cache_path, dataset=name)
        paths.append(cache_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(joint_data.build_decontamination_manifest(*datasets)))
    return paths[0], paths[1], manifest_path


def test_exact_exclusions_and_repeated_prompts(datasets):
    manifest = joint_data.build_decontamination_manifest(*datasets)
    assert manifest["kept_indices"] == KEEP
    audit = manifest["audit"]
    assert audit["counts"]["t15"]["train"] == {"original": 8, "kept": 3, "removed": 5}
    assert audit["shared_test_prompts"] == 1
    assert audit["union_intersections_before"] == {"train_x_val": 4, "train_x_test": 2, "val_x_test": 2}
    assert audit["union_intersections_after"] == dict.fromkeys(audit["union_intersections_before"], 0)


def test_empty_retained_training_and_validation(datasets):
    for ds in datasets:
        ds["train"] = ds["test"] * 2
        ds["val"] = ds["test"]
    manifest = joint_data.build_decontamination_manifest(*datasets)
    for p, ds in zip(joint_data.DATASETS, datasets, strict=True):
        assert manifest["kept_indices"][p] == {"train": [], "val": [], "test": list(range(len(ds["test"])))}


def test_cache_selection_preserves_rows_ids_and_adapter_namespaces(frozen, datasets):
    joint = joint_data.load_joint_t15_t12(*frozen)
    assert set(joint) == {"train", "val_t15", "val_t12", "test_t15", "test_t12"}
    keys = {s: set() for s in t12_data.SPLITS}
    for p, ds in zip(joint_data.DATASETS, datasets, strict=True):
        dataset_idx = DATASET_TO_IDX[joint_data.DATASETS[p]]
        for split in t12_data.SPLITS:
            rows = ([r for r in joint["train"] if r["dataset_name"] == dataset_idx]
                    if split == "train" else joint[f"{split}_{p}"])
            assert [r["trial_id"] for r in rows] == KEEP[p][split]
            for i, row in zip(KEEP[p][split], rows, strict=True):
                original = ds[split][i]
                for field in original:
                    np.testing.assert_array_equal(row[field], original[field])
                assert row["dataset_name"].item() == dataset_idx
                day = int(original["day_idx"])
                assert row["joint_day_idx"].item() == (day + 11 if p == "t12" and day >= 0 else day)
                keys[split].add(normalize(row["sentence"]))
    assert keys["train"].isdisjoint(keys["val"] | keys["test"])
    assert keys["val"].isdisjoint(keys["test"])


def test_bit_sampler_separates_read_ins_before_and_after_decoding_wrapper(frozen):
    rows = joint_data.load_joint_t15_t12(*frozen)["train"]
    wrappers = []
    for idx, name in enumerate(joint_data.DATASETS.values()):
        subset = [r for r in rows if r["dataset_name"] == idx]
        for row in subset:
            row["labels"] = np.array([1, 2])
        wrappers.append(SpikingDatasetForDecoding({"train": subset}, "train", targets_name="labels", dataset_name=name))
    for dataset in (rows, ConcatDataset(wrappers)):
        batches = list(GroupBatchSampler(dataset, batch_size=2, shuffle=True, seed=8))
        assert sorted(i for batch in batches for i in batch) == list(range(5))
        for batch in batches:
            groups = {dataset[i]["dataset_name"].item() for i in batch}
            assert len(groups) == 1
            assert {dataset[i]["spikes"].shape[1] for i in batch} == {512 if groups == {0} else 256}


@pytest.mark.parametrize("corruption", ["add_leak", "remove_test", "reorder", "reference", "swap_caches"])
def test_refuse_stale_or_modified_manifest(frozen, corruption):
    t15, t12, path = frozen
    if corruption in ("add_leak", "remove_test"):
        manifest = json.loads(path.read_text())
        if corruption == "add_leak":
            manifest["kept_indices"]["t12"]["train"].append(0)
        else:
            manifest["kept_indices"]["t15"]["test"].pop()
        path.write_text(json.dumps(manifest))
    elif corruption == "swap_caches":
        t15, t12 = t12, t15
    else:
        with h5py.File(t12, "r+") as f:
            refs = f["test"]["sentence"]
            if corruption == "reference":
                refs[1] = "SHARED test!!"  # same normalized key, different frozen reference
            else:
                refs[0], refs[1] = refs[1], refs[0]
    with pytest.raises(ValueError, match="manifest|cache"):
        joint_data.load_joint_t15_t12(t15, t12, path)


def test_cli_uses_same_manifest_and_reports_measured_counts(tmp_path, frozen):
    t15, t12, original = frozen
    manifest, report = tmp_path / "configs/e4.json", tmp_path / "docs/audit.md"
    subprocess.run([sys.executable, str(ROOT / "scripts/build_e4_manifest.py"), "--t15-cache", str(t15),
                    "--t12-cache", str(t12), "--manifest", str(manifest), "--report", str(report)],
                   cwd=tmp_path, check=True)
    assert json.loads(manifest.read_text()) == json.loads(original.read_text())
    assert "| JOINT | train | 14 | 5 | 9 |" in report.read_text()
    assert "| val × test | 2 | 0 |" in report.read_text()


def test_frozen_release_matches_astra_section_one():
    manifest = json.loads((ROOT / "configs/e4_joint_manifest.json").read_text())
    expected = {"t15": [(8072, 7608), (713, 677), (713, 713)], "t12": [(8800, 8291), (440, 431), (440, 440)]}
    for participant, splits in expected.items():
        for split, (original, kept) in zip(t12_data.SPLITS, splits, strict=True):
            indices = manifest["kept_indices"][participant][split]
            assert len(indices) == kept
            assert indices == sorted(set(indices))
            assert 0 <= min(indices) <= max(indices) < original
            assert manifest["audit"]["counts"][participant][split] == {
                "original": original, "kept": kept, "removed": original - kept,
            }
    assert manifest["audit"]["shared_test_prompts"] == 13
    assert manifest["audit"]["union_intersections_after"] == {"train_x_val": 0, "train_x_test": 0, "val_x_test": 0}


def test_e4_init_requires_positive_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(joint_data, "ROOT", tmp_path)
    init = tmp_path / "checkpoints/ssl_human/BEST_core"
    init.mkdir(parents=True)
    (init / "encoder.bin").touch()
    assert joint_data.check_ctc_init(None, "digest") is False
    assert joint_data.check_ctc_init(init, "digest", require_joint=True) is False
    (init / "projector.bin").touch()
    with pytest.raises(ValueError, match="SSL-only"):
        joint_data.check_ctc_init(init, "digest")
    (init / "projector.bin").unlink()
    init = init.rename(tmp_path / "BEST_core")
    with pytest.raises(ValueError, match="SSL-only"):
        joint_data.check_ctc_init(init, "digest")
    (init / "core.json").write_text(json.dumps({"removed": {"encoder.bin": [], "decoder.bin": [],
                                                            "model.safetensors": []}}))
    (init / "metrics.json").write_text(json.dumps({"r2_masked": 0.5}))
    assert joint_data.check_ctc_init(init, "digest") is False
    init = init.rename(tmp_path / "arbitrary")
    with pytest.raises(ValueError, match="SSL-only"):
        joint_data.check_ctc_init(init, "digest")
    meta = init / "meta.json"
    def record(**run):
        meta.write_text(json.dumps({"run": run}))
    record(stage="ssl_pretraining", supervised_labels=0)
    assert joint_data.check_ctc_init(init, "digest") is False
    for labels in [2, None, False]:
        record(stage="ssl_pretraining", supervised_labels=labels)
        with pytest.raises(ValueError, match="SSL-only"):
            joint_data.check_ctc_init(init, "digest")
    record(e4_decontaminated=True, manifest_sha256="digest", dataset=joint_data.JOINT)
    assert joint_data.check_ctc_init(init, "digest", require_joint=True) is True
    with pytest.raises(ValueError, match="same frozen E4"):
        joint_data.check_ctc_init(init, "another")
