"""Arm A target identity, pooled phoneme scoring and matched Stage-1 transfer."""

import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "external/bit")]

import train_stage1_ctc as ctc
import train_stage2 as stage2_cli
from bit_experiments import day_adapter, stage1, stage2, subword_ctc, t12_data, temporal_frontend
from test_e4_joint_training import run_cli, tiny_config


def test_phoneme_targets_and_vocab_roundtrip(tmp_path):
    tok = subword_ctc.build_tokenizer("phoneme")
    tok.prepare(["hello world", "hello world"])
    assert tok.vocab_size == 41 and tok.id_to_piece[0] == "BLANK" and tok.id_to_piece[40] == "SIL"
    assert tok.encode("hello world") == [16, 3, 21, 25, 40, 36, 12, 21, 9, 40]
    assert tok.decode(tok.encode("hello world")) == "HH AH L OW SIL W ER L D SIL"
    path = tmp_path / "subword_vocab.json"
    subword_ctc.save_tokenizer(tok, path)
    assert subword_ctc.load_tokenizer(path).encode("hello world") == tok.encode("hello world")
    metrics = subword_ctc.score_phonemes(["HH AH SIL", "W SIL"], ["HH SIL", "SIL Z"], np.array([True, False]))
    assert metrics["per"] == 3/5 and metrics["per_seen"] == 1/3 and metrics["per_unseen"] == 1.


def test_phoneme_stage1_val_only_and_sidecars(tmp_path, tiny_config, monkeypatch):
    raw = tmp_path / "raw/brandman_2024_text/hdf5_data_final/t15.2024.01.01"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(4)
    source = {}
    for split, words in (("train", ["Hi!", "Red."]), ("val", ["one", "two", "three", "four"])):
        rows = []
        with h5py.File(raw / f"data_{split}.hdf5", "w") as f:
            for i, word in enumerate(words):
                spike = rng.normal(size=(60+i, 512)).astype("f")
                trial = f.create_group(str(i))
                trial.attrs["sentence_label"] = word
                trial["input_features"] = spike
                # Raw labels can differ from BIT's G2P; the upstream Arm A uses the sentence.
                trial["seq_class_ids"] = [99]
                rows.append(dict(sentence=word.lower().strip("!."), spikes=spike, day_idx=0, block_idx=0, block=0, day=("d",)))
        source[split] = rows
    order = np.random.RandomState(42).permutation(4)
    source["test"] = [source["val"][i] for i in order[2:]]
    source["val"] = [source["val"][i] for i in order[:2]]
    cache = tmp_path / "t15.h5"
    t12_data.save_cache(source, cache, dataset="brandman_2024_text")
    with h5py.File(cache, "r+") as f:
        del f["test"]
    with h5py.File(raw / "data_val.hdf5", "r+") as f:
        for i in order[2:]:
            del f[str(i)]["input_features"]
    ds, _ = ctc.load_splits("brandman_2024_text", tmp_path / "raw", None, None, val_only=True)
    for split in ds:
        assert [r["sentence"] for r in ds[split]] == [r["sentence"] for r in source[split]]
        for a, b in zip(ds[split], source[split], strict=True):
            np.testing.assert_array_equal(a["spikes"], b["spikes"])
    out = tmp_path / "stage1"
    run_cli(ctc, ["--out", out, "--dataset-cache", cache, "--device", "cpu", "--val-only", "--tokenizer", "phoneme",
                  "--encoder-augment", "b2t_default", "--day-adapter", "ortho_pre_4x128", "--temporal-frontend",
                  "conformer_conv", "--init", "none", "--epochs", 1, "--batch-size", 2], monkeypatch)
    best = out / "BEST"
    summary = json.loads((out / "summary.json").read_text())
    assert json.loads((best / "meta.json").read_text())["val"]["per"] == summary["val"]["per"]
    assert json.loads((out / "log.jsonl").read_text())["val"]["per"] == summary["val"]["per"]
    assert summary["test"] is None and not (out / "test_decodes.csv").exists()
    with (out / "val_decodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(row["reference"].endswith("SIL") for row in rows)
    assert subword_ctc.score_phonemes([r["reference"] for r in rows], [r["decoded"] for r in rows],
                                      np.zeros(len(rows), bool))["per"] == summary["val"]["per"]
    assert torch.load(best / "ctc_head.bin", weights_only=True)["1.weight"].shape[0] == 41
    # Stage 2's actual transfer path reads the encoder and both independently trained sidecars.
    sidecars = stage2_cli.init_sidecars(best, dict(day_adapter="ortho_pre_4x128", temporal_frontend="conformer_conv"))
    assert set(sidecars) == {"day_adapter", "temporal_frontend"}
    model = torch.nn.Module()
    model.neural_encoder, _ = stage1.build_encoder(tiny_config())
    report = stage2.load_init(model, best, load_projector=False)
    assert report["encoder"]["loaded"] == len(torch.load(best / "encoder.bin", weights_only=True))
    day_adapter.install_day_adapter(model.neural_encoder, "ortho_pre_4x128", num_days=1)
    adapter = day_adapter.find_day_adapter(model.neural_encoder)
    assert stage2_cli.load_init_day_adapter(adapter, best / "day_adapter.bin", allow_drop=False)
    assert temporal_frontend.install_from_init(model.neural_encoder, "conformer_conv", 0, best)["loaded_from_init"]
