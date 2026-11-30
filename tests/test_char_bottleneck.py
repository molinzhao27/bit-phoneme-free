"""Synthetic CPU checks through the same checkpoint, cache and trainer entry points as the controls."""

import csv
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "external/bit")]
pytest.importorskip("peft")
import train_char_bottleneck_llm as cascade
import train_stage1_ctc as ctc
import train_stage2 as sentence
from bit_experiments import char_bottleneck as cb
from bit_experiments import day_adapter, paper_metrics, stage1, stage2, subword_ctc, t12_data, temporal_frontend, text_llm
from test_aero_diffusion import EOS, TINY_MASK, write_aero_snapshot
from test_e4_joint_training import tiny_config  # shared fixture for the real BIT model at CPU scale


class Tokenizer:
    eos_token, eos_token_id, vocab_size = "~", EOS, 88

    def encode(self, s, **kwargs):
        return [EOS if c == "~" else ord(c) % 26 + 1 for c in s]

    def __call__(self, s, **kwargs):
        return {"input_ids": np.array([self.encode(s)])}

    def decode(self, ids, **kwargs):
        return "".join(chr(97 + int(i) % 26) for i in ids if i != EOS)


@pytest.fixture
def cache(tmp_path):
    rng = np.random.default_rng(21)
    ds = {}
    for split, refs in {"train": ["red", "blue", "green"], "val": ["second", "first"], "test": ["private"]}.items():
        ds[split] = [dict(sentence=ref, spikes=rng.normal(size=(50+i, 512)).astype("f"),
                          block=0, block_idx=0, day=("d",), day_idx=0) for i, ref in enumerate(refs)]
    path = tmp_path / "t15.h5"
    t12_data.save_cache(ds, path, dataset="brandman_2024_text")
    return path


@pytest.fixture
def checkpoint(tiny_config, tmp_path):
    torch.manual_seed(32)
    ndt, _ = stage1.build_encoder(tiny_config())
    tok = subword_ctc.CharTokenizer()
    ndt.encoder.smooth_and_noise = stage2.PadMaskedSmoothing(ndt.encoder.smooth_and_noise)
    day = day_adapter.install_day_adapter(ndt, "ortho_pre_4x128", 1)
    front = temporal_frontend.install_temporal_frontend(ndt, "conformer_conv")
    head = torch.nn.Sequential(torch.nn.LayerNorm(16), torch.nn.Linear(16, tok.vocab_size))
    directory = tmp_path / "BEST"
    ctc.save_stage1_ctc_checkpoint(directory, ndt, head, tok, ndt.config, {"run": dict(
        dataset="brandman_2024_text", num_days=1, day_adapter=day, temporal_frontend=front)})
    return directory


@pytest.fixture
def aero(tmp_path, monkeypatch):
    from transformers import AutoTokenizer
    path = tmp_path / text_llm.llm_entry(cb.AR)["local_dir"]
    write_aero_snapshot(path)
    monkeypatch.setattr(text_llm, "ROOT", tmp_path)
    monkeypatch.setattr(cascade, "llm_entry", lambda name: text_llm.llm_entry(name) | {"mask_id": TINY_MASK})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setitem(stage2.GREEDY, "max_new_tokens", 2)
    return path


def options(tmp_path, cache, init, *extra):
    return list(map(str, ["--name", "control", "--init", init, "--dataset-cache", cache, "--out-dir", tmp_path / "out",
                          "--checkpoint-dir", tmp_path / "ckpt", "--device", "cpu", "--ctc-batch-size", 2,
                          "--train-draws", 3, *extra]))


def test_csv_parity(tmp_path):
    rows = [cb.Transcript(8, 'say "hello", again', ""), cb.Transcript(2, "a\nb", "NA")]
    path = tmp_path / "val_greedy_real.csv"
    cb.write_csv(path, rows)
    with path.open(newline="") as f:
        assert next(csv.reader(f)) == ["trial_id", "ref", "hyp"]
    pred = paper_metrics.load_predictions_csv(path)
    assert pred.trial_ids == (8, 2) and pred.refs == tuple(r.ref for r in rows) and pred.hyps == ("", "NA")


@pytest.mark.parametrize("flags,unlocked", [([], False), (["--val-only"], False), (["--allow-test"], True)])
def test_split_lock(tmp_path, checkpoint, cache, flags, unlocked):
    if not unlocked:
        with h5py.File(cache, "r+") as f:
            del f["test"]
    argv = options(tmp_path, cache, checkpoint, "--dump-only", *flags)
    assert cascade.main(argv) == 0
    out = tmp_path / "out/control"
    assert (out / "decodes/test_greedy_real.csv").exists() == unlocked
    val = paper_metrics.load_predictions_csv(out / "decodes/val_greedy_real.csv")
    assert val.trial_ids == (0, 1) and val.refs == ("second", "first")
    assert json.loads((out / "summary.json").read_text())["val_only"] == (not unlocked)
    with pytest.raises(SystemExit):
        cascade.parse_args(argv + ["--allow-test", "--val-only"])


def test_train_draws_seed_and_calibration(tmp_path, cache, checkpoint):
    args = cascade.parse_args(options(tmp_path, cache, checkpoint, "--dump-only", "--target-train-cer", .3))
    def draw():
        return cascade.stage1_transcripts(args, torch.device("cpu"), tmp_path / "raw")
    draws, splits, report = draw()
    assert (draws, splits, report) == draw()
    assert [[r.trial_id for r in rows] for rows in draws] == [[0, 1, 2]] * 3
    assert len({tuple(r.hyp for r in sample) for sample in draws}) > 1
    assert report["train_decode_cer"] == cb.decode_cer(r for sample in draws for r in sample)
    assert report["val_decode_cer"] == cb.decode_cer(splits["val"])
    assert report["noise_scale_used"] == min(report["calibration"], key=lambda x: abs(x["train_cer"] - .3))["scale"]
    args.seed += 1
    other, held, _ = draw()
    assert draws != other and splits == held
    args.seed -= 1
    with h5py.File(cache, "r+") as cache_file:
        cache_file["val/sentence"][0] = "changed reference"
    changed_draws, changed_val, changed_report = draw()
    assert draws == changed_draws and report["calibration"] == changed_report["calibration"]
    assert [r.hyp for r in changed_val["val"]] == [r.hyp for r in splits["val"]]


@pytest.mark.parametrize("llm", [cb.AR, cb.DIFFUSION])
def test_frozen_correction_and_answer_mask(aero, llm):
    device = torch.device("cpu")
    model = cb.build_corrector(cascade.llm_entry(llm), stage1.bit_sentence_config(), device, trainable=False)
    assert not any(p.requires_grad for p in model.parameters())
    row = cb.Transcript(4, "a secret answer", "wrong")
    tokenizer = Tokenizer()
    a, b = cb.correct(model, tokenizer, [row, replace(row, ref="a different target")], device)
    assert a.hyp == b.hyp
    prefix = cb.prompt_ids(tokenizer, row.hyp)
    ids, labels = cb.training_batch([(prefix, [4, EOS]), ([1], [2, EOS])], EOS, getattr(model, "block_size", 1))
    assert labels[0, :len(prefix)].eq(-100).all()
    assert ids[0, len(prefix):len(prefix)+2].tolist() == [4, EOS]
    assert labels[0, len(prefix):len(prefix)+2].tolist() == [4, EOS]
    assert labels[1, max(getattr(model, "block_size", 1), 3):].eq(-100).all()


@pytest.mark.parametrize("llm", [cb.AR, cb.DIFFUSION])
def test_cascade_training_and_interrupted_resume(tmp_path, cache, checkpoint, aero, monkeypatch, llm):
    argv = options(tmp_path, cache, checkpoint, "--llm", llm, "--zero-shot", "--epochs", 2, "--eval-every", 1,
                   "--grad-accum", 2, "--slim-checkpoints", "--val-only")
    cascade.main(argv)
    out = tmp_path / "out/control"
    expected = (out / "decodes/val_greedy_real.csv").read_bytes()
    expected_history = (out / "log.jsonl").read_bytes()
    assert paper_metrics.load_predictions_csv(out / "zero_shot/decodes/val_greedy_real.csv").refs == ("second", "first")
    best = torch.load(tmp_path / "ckpt/control/BEST.pt", weights_only=True)
    assert all("lora_" in k for k in best["weights"])
    assert any("lora_B" in k and t.abs().sum() > 0 for k, t in best["weights"].items())
    run = json.loads((out / "run.json").read_text())
    assert run["train_decode_cer"] >= 0 and len(run["train_cer_by_draw"]) == 3
    argv[1] = "interrupted"
    save = cascade.save_weights
    def interrupt(path, state):
        if path.name == "LAST.pt" and state["epoch"] == 2:
            raise InterruptedError
        save(path, state)
    with monkeypatch.context() as patch:
        patch.setattr(cascade, "save_weights", interrupt)
        with pytest.raises(InterruptedError):
            cascade.main(argv)
    cascade.main(argv + ["--resume"])
    resumed = tmp_path / "out/interrupted"
    assert (resumed / "log.jsonl").read_bytes() == expected_history
    assert (resumed / "decodes/val_greedy_real.csv").read_bytes() == expected
    with pytest.raises(ValueError, match="same recipe"):
        cascade.main(argv + ["--resume", "--seed", "9"])


@pytest.mark.parametrize("aux", [False, True])
@pytest.mark.parametrize("llm", [cb.AR, cb.DIFFUSION])
def test_ssl_only_stage2_cli(tmp_path, tiny_config, cache, aero, monkeypatch, aux, llm):
    entry = text_llm.llm_entry
    monkeypatch.setattr(text_llm, "llm_entry", lambda name: entry(name) | {"mask_id": TINY_MASK})
    for name in ("wandb", "deepspeed", "utils.eval_spike"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["utils.eval_spike"].plot_gt_pred = sys.modules["utils.eval_spike"].plot_neurons_r2 = None
    from models import trainer  # load with the optional logging backend stubs above
    monkeypatch.delitem(sys.modules, "deepspeed")
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setattr(sentence, "ROOT", tmp_path)
    init = tmp_path / "checkpoints/ssl_human/BEST_core"
    init.mkdir(parents=True)
    encoder = stage1.build_encoder(tiny_config())[0].encoder
    torch.save({k: t for k, t in encoder.state_dict().items() if not k.startswith("embedder.read_in")}, init / "encoder.bin")
    with h5py.File(cache, "r+") as f:
        del f["test"]
    for k, dec in stage2.DECODINGS.items():
        monkeypatch.setitem(stage2.DECODINGS, k, dict(dec, max_new_tokens=2))
    argv = ["--name", "ssl", "--arm", "E", "--llm", llm, "--init", "BEST_core", "--dataset-cache", cache, "--out-dir",
            tmp_path / "out", "--checkpoint-dir", tmp_path / "check", "--encoder-augment", "b2t_default",
            "--day-adapter", "ortho_pre_4x128", "--temporal-frontend", "conformer_conv",
            "--epochs", 1, "--eval-every", 1, "--slim-checkpoints", "--val-only"]
    monkeypatch.setattr(sys, "argv", [sentence.__file__, *map(str, argv), *(["--aux-ctc", "char"] if aux else [])])
    monkeypatch.chdir(ROOT)
    assert sentence.main() == 0
    report = json.loads((tmp_path / "out/ssl/run.json").read_text())
    assert report["config"]["model"]["model_class"] == ("BCI_AudioLLM" if llm == cb.AR else "BCI_DiffusionLLM")
    assert report["n"] == {"train": 3, "val": 2}
    init_report = report["init_report"]
    assert init_report["encoder"]["loaded"] > 0 and not init_report["read_in_loaded"]
    assert init_report["encoder_augment"]["preset"] == "b2t_default"
    assert not init_report["day_adapter"]["loaded_from_init"] and not init_report["temporal_frontend"]["loaded_from_init"]
    if aux:
        assert not init_report["aux_ctc"]["head_loaded_from_init"]
    else:
        assert "aux_ctc" not in init_report


@pytest.mark.skipif(not (ROOT / "ops/t12/colab_ctl.sh").exists(), reason="local Colab controller unavailable")
def test_colab_controller_and_warm_stage2_command(tmp_path, monkeypatch):
    import importlib.util
    import shlex
    import shutil
    import subprocess
    from types import SimpleNamespace

    # Run the real shell controller in an isolated directory with a local argv recorder as its child.
    ops = ROOT / "ops/t12"
    sandbox = tmp_path / "ops/t12"
    sandbox.mkdir(parents=True)
    shutil.copy(ops / "colab_ctl.sh", sandbox)
    (sandbox / "colab_supervisor.py").write_text(
        "import sys, time, json\nfrom pathlib import Path\n"
        "Path(__file__).with_name('argv.json').write_text(json.dumps(sys.argv[1:]))\ntime.sleep(1.5)\n")
    args = ["--mode", "stage2", "--run-name", "dry run", "--llm", cb.AR, "--init", "BEST_core",
            "--aux-ctc", "char", "--val-only", "--gpus", "G4", "--cache", "data/processed/t15_b2t25_cache.h5"]
    subprocess.run(["bash", sandbox / "colab_ctl.sh", "start", *args], check=True)
    forwarded = json.loads((sandbox / "argv.json").read_text())
    assert forwarded[-len(args):] == args
    spec = importlib.util.spec_from_file_location("control_supervisor", ops / "colab_supervisor.py")
    sup = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "colab_cli.common", SimpleNamespace(state=None))
    spec.loader.exec_module(sup)
    command = []
    def dry_launch(self):
        assert self.args.init == "checkpoints/ssl_human/BEST_core"
        self.state["gpu"] = "G4"
        def verify_overlay(directory, remote, **kwargs):
            assert (directory / "scripts/train_stage2.py").read_bytes() == (ROOT / "scripts/train_stage2.py").read_bytes()
        self.upload_tar_dir = verify_overlay
        self.kernel_exec = lambda *a, **kw: SimpleNamespace(returncode=0, stdout="LAUNCHED pid=1")
        self.log = lambda line: command.extend(shlex.split(line.split(" cmd=", 1)[1]))
        self.start_remote_training()
        return 0
    monkeypatch.setattr(sup, "REPO_ROOT", ROOT)
    monkeypatch.setattr(sup.Supervisor, "run", dry_launch)
    monkeypatch.setattr(sup.shutil, "which", lambda name: name)
    monkeypatch.setattr(sup.signal, "signal", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["supervisor", *forwarded, "--state-file", str(tmp_path / "state"),
                                      "--log-file", str(tmp_path / "log")])
    assert sup.main() == 0
    assert command[command.index("--llm") + 1] == cb.AR and command[command.index("--aux-ctc") + 1] == "char"
    assert command[command.index("--init") + 1].endswith("/ssl_human_BEST_core")
    assert command[command.index("--name") + 1] == "dry run" and "--val-only" in command
