"""Temporal-smoothing ablation (docs/TEMPORAL_SMOOTHING.md), CPU only.

    python -m pytest tests/test_temporal_smoothing.py              # project venv: all but the BIT-env tests
    <bit env>/python -m pytest tests/test_temporal_smoothing.py    # everything

- The transform: window means (boxcar) blind to any reordering inside a window, window counts and edges, partial
  windows, the hold filling one NDT patch per window, the identity setting returning the input bytes, the Gaussian
  variant's normalization, seeded per-trial phases independent of the dataset's order, registry validation, the
  report's digests.
- Default off (BIT's env): without --temporal-smoothing, train_stage2.py's args have no new key, its config is
  identical, and the data reaching BIT's Trainer are the same arrays; with it, exactly apply_to_dataset's output.
  Every temporal_smoothing use in train_stage2.py sits under `if smoothing:`.
- The launcher: run names and arguments from the baselines, the diff's verdicts and path normalization, the
  estimate's calibration, the run guard (a fake train_stage2.py: a good run.json passes, a changed config stops the
  run), and (BIT's env) the dry run itself on the real baselines.
- The window probe: targets, nested features, and on synthetic trials: a code carried only by the order inside a
  window is invisible after smoothing but read from the unsmoothed features, while a "bag" code survives.
- The readout: costs, grounding kept, both differences-in-differences on planted decodes; missing runs; mismatched
  trials refused; probe windows matched to run.json digests.
"""

from __future__ import annotations

import ast
import copy
import importlib.machinery
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import temporal_smoothing as ts  # noqa: E402
from bit_experiments import window_probe as wp  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LAUNCHER = ROOT / "ops" / "temporal-smoothing" / "launch.py"  # ops/ is not in the public repo
launch = _load("smoothing_launch", LAUNCHER) if LAUNCHER.exists() else None
needs_launcher = pytest.mark.skipif(launch is None, reason="ops/temporal-smoothing/launch.py is not in this checkout")
report = _load("smoothing_report", ROOT / "scripts" / "smoothing_report.py")
bit_env = pytest.mark.skipif(importlib.util.find_spec("peft") is None, reason="needs BIT's environment (peft)")


def registry(tmp_path, entries: dict) -> Path:
    p = tmp_path / "reg.yaml"
    p.write_text(yaml.safe_dump(entries))
    return p


def rec(t, c=4, seed=0, sentence="a b", day=("2023", "08", "11"), block=3):
    return {"spikes": np.random.default_rng(seed).standard_normal((t, c)).astype(np.float32), "sentence": sentence,
            "day": day, "block": block, "block_idx": np.asarray(0), "day_idx": np.asarray(0)}


# ---------------------------------------------------------------- the transform

def test_boxcar_is_the_window_mean_and_blind_to_order_inside_a_window():
    x = np.random.default_rng(0).standard_normal((47, 3)).astype(np.float32)
    w, o = 15, 4
    edges = ts.window_edges(47, w, o)
    assert edges.tolist() == [0, 11, 26, 41, 47] and ts.n_windows(47, w, o) == 4  # partial first and last windows
    y = ts.smooth(x, w, o)
    assert y.dtype == np.float32 and y.shape == (4, 3)
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        assert np.allclose(y[j], x[a:b].astype(np.float64).mean(0), atol=1e-6)
    shuffled = x.copy()
    rng = np.random.default_rng(1)
    for a, b in zip(edges[:-1], edges[1:]):
        shuffled[a:b] = shuffled[a:b][rng.permutation(b - a)]
    assert not np.array_equal(shuffled, x)
    assert np.array_equal(ts.smooth(shuffled, w, o), y)  # timing and order inside a window are gone, bit for bit
    assert np.allclose(ts.lowpass_matrix(47, w, o) @ x.astype(np.float64), y, atol=1e-6)


def test_identity_setting_returns_the_input_bytes():
    x = np.random.default_rng(0).standard_normal((33, 7)).astype(np.float32)
    assert ts.smooth(x, 1, 0, "boxcar", 1).tobytes() == x.tobytes()


def test_hold_fills_one_patch_per_window():
    x = np.random.default_rng(0).standard_normal((100, 6)).astype(np.float32)
    y = ts.smooth(x, 15, 7, hold=ts.PATCH)
    j = ts.n_windows(100, 15, 7)
    assert y.shape == (j * ts.PATCH, 6) and len(y) % ts.PATCH == 0  # no padding for patching
    patches = y.reshape(j, ts.PATCH, 6)
    assert (patches == patches[:, :1]).all()  # one patch token = one window
    assert np.array_equal(patches[:, 0], ts.smooth(x, 15, 7))


def test_gaussian_rows_are_normalized_and_centred():
    m = ts.lowpass_matrix(200, 15, 3, "gaussian")
    assert np.allclose(m.sum(1), 1)
    x = np.full((200, 2), 2.5, np.float32)
    assert np.allclose(ts.smooth(x, 15, 3, "gaussian"), 2.5)
    j = 5
    centre = j * 15 - 3 + 7
    assert int(np.argmax(m[j])) == centre
    half = m[j, centre] / 2  # FWHM = the window
    above = np.flatnonzero(m[j] >= half)
    assert 13 <= len(above) <= 16


def test_phase_is_seeded_per_trial_and_independent_of_order(tmp_path):
    e = ts.entry("smooth-300ms")
    keys = [ts.trial_key(rec(100 + i, sentence=f"s{i}")) for i in range(200)]
    p42 = [ts.phase_of(e, 42, k) for k in keys]
    assert p42 == [ts.phase_of(e, 42, k) for k in keys]
    assert p42 != [ts.phase_of(e, 43, k) for k in keys]
    assert set(p42) <= set(range(15)) and len(set(p42)) > 10
    fixed = ts.entry("x", registry(tmp_path, {"x": {"tag": "x", "window_ms": 300, "phase": 4}}))
    assert {ts.phase_of(fixed, 42, k) for k in keys} == {4}
    recs = [rec(90 + 7 * i, seed=i, sentence=f"s{i}") for i in range(12)]
    a = {"train": list(recs)}
    b = {"train": list(reversed(recs))}
    ts.apply_to_dataset(a, "smooth-300ms", 42)
    ts.apply_to_dataset(b, "smooth-300ms", 42)
    for r1, r2 in zip(a["train"], reversed(b["train"])):
        assert np.array_equal(r1["spikes"], r2["spikes"])


def test_apply_to_dataset_report_and_new_records():
    recs = {"train": [rec(140 + i, seed=i, sentence=f"t{i}") for i in range(5)], "val": [rec(77, sentence="v")]}
    before = {s: [r["spikes"] for r in v] for s, v in recs.items()}
    old = recs["train"][0]
    rep = ts.apply_to_dataset(recs, "smooth-300ms", 42)
    assert "spikes" in old and old["spikes"] is before["train"][0]  # the input records are not mutated
    e = ts.entry("smooth-300ms")
    for s, v in recs.items():
        for r, x in zip(v, before[s]):
            o = ts.phase_of(e, 42, ts.trial_key({**r, "spikes": x}))
            assert np.array_equal(r["spikes"], ts.smooth(x, 15, o, hold=5))
        assert rep["splits"][s]["digest"] == ts.split_digest([{**r, "spikes": x} for r, x in zip(v, before[s])], e, 42)
    t = rep["splits"]["train"]
    assert t["n_trials"] == 5 and t["bins_before"]["min"] == 140
    assert t["encoder_tokens_after"]["max"] <= -(-(144 + 14) // 15)
    assert rep["windows_per_token"] == 1.0


def test_registry_validation(tmp_path):
    for bad, msg in (({"window_ms": 310}, "whole number"), ({"window_ms": 300, "filter": "median"}, "filter"),
                     ({"window_ms": 300, "hold": 0}, "hold"), ({"window_ms": 300, "phase": 15}, "phase"),
                     ({"window_ms": 300, "colour": 1}, "unknown")):
        with pytest.raises(ValueError, match=msg):
            ts.entry("x", registry(tmp_path, {"x": {"tag": "x"} | bad}))
    reg = registry(tmp_path, {"x": {"tag": "x", "window_ms": 300, "hold": 3}})
    with pytest.raises(ValueError, match="patch_size"):
        ts.apply_to_dataset({"train": [rec(50)]}, "x", 42, patch_size=5, registry=reg)
    with pytest.raises(KeyError):
        ts.entry("nope")


def test_shipped_entries_and_sequence_lengths():
    lengths = {"smooth-300ms": 15, "smooth-1s": 50, "smooth-2s": 100, "smooth-300ms-gauss": 15}
    for name, w in lengths.items():
        e = ts.entry(name)
        assert ts.window_bins(e) == w and e["hold"] == ts.PATCH and e["phase"] == "random"
    # an 875-bin trial (the train mean): 175 tokens unsmoothed; 59 / 18 / 9 windows (= tokens) at phase 0
    assert [ts.n_windows(875, w, 0) for w in (15, 50, 100)] == [59, 18, 9]
    assert ts.smoothed_name("B_ssl_aero-1-audio-diffusion_s42", "smooth300ms") == \
        "B_ssl_aero-1-audio-diffusion_smooth300ms_s42"


# ---------------------------------------------------------------- default off: train_stage2.py

def test_train_stage2_uses_the_module_only_under_the_flag():
    src = (ROOT / "scripts" / "train_stage2.py").read_text()
    tree = ast.parse(src)
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in ("temporal_smoothing", "smoothing_report")]
    uses += [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and any(a.name == "temporal_smoothing"
                                                                                for a in n.names)]
    assert len(uses) >= 4
    for node in uses:
        p = node
        while p in parents and not (isinstance(p, ast.If) and ast.unparse(p.test) == "smoothing"):
            p = parents[p]
        assert isinstance(p, ast.If), f"line {node.lineno}: temporal_smoothing used outside `if smoothing:`"
    assert "default=argparse.SUPPRESS" in src.split('"--temporal-smoothing"')[1].split(")")[0]


class _Captured(Exception):
    pass


_PRISTINE = {}


def _stub_missing():
    """BIT's trainer imports wandb, matplotlib and sklearn (logging and plots only); stand-ins where the env lacks them."""
    for name in ("wandb", "matplotlib", "matplotlib.pyplot", "sklearn", "sklearn.metrics"):
        if name in sys.modules or importlib.util.find_spec(name.split(".")[0]) is not None:
            continue
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        mod.__getattr__ = _stub_attr
        sys.modules[name] = mod


def _stub_attr(attr):
    if attr.startswith("__"):
        raise AttributeError(attr)
    return lambda *a, **k: None


def _drive_train_stage2(monkeypatch, tmp_path, argv, dataset):
    """train_stage2.main() with a synthetic dataset, up to BIT's Trainer (a stand-in that captures what it gets)."""
    _stub_missing()
    ts2 = _load("train_stage2_hook", ROOT / "scripts" / "train_stage2.py")
    seen = {}
    parse = __import__("argparse").ArgumentParser.parse_args

    def record(self, *a, **k):
        ns = parse(self, *a, **k)
        seen["args"] = dict(vars(ns))
        return ns

    class Trainer:
        def __init__(self, config, dataset=None, **kw):
            seen["config"] = json.loads(json.dumps(config, default=str))
            raise _Captured(dataset)

    fake = types.ModuleType("models.trainer")
    fake.Trainer = Trainer
    import models
    import registry

    # BIT's ConfigBuilder doubles registry.embedder_defaults[...]["max_channels"] in place on every build: start each
    # drive from the same state, so the two configs can be compared
    key = "brandman_2024_text"
    _PRISTINE.setdefault(key, copy.deepcopy(registry.embedder_defaults[key]))
    monkeypatch.setitem(registry.embedder_defaults, key, copy.deepcopy(_PRISTINE[key]))

    monkeypatch.setitem(sys.modules, "models.trainer", fake)
    monkeypatch.setattr(models, "trainer", fake, raising=False)
    monkeypatch.setattr(ts2, "ROOT", tmp_path)
    monkeypatch.setattr(ts2, "load_dataset", lambda config, fraction, seed, limit: (dataset, None))
    monkeypatch.setattr("argparse.ArgumentParser.parse_args", record)
    monkeypatch.setattr(sys, "argv", ["train_stage2.py", *argv])
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)  # main() moves to external/bit; restored afterwards
    with pytest.raises(_Captured) as got:
        ts2.main()
    return got.value.args[0], seen


def _toy_dataset():
    return {s: [rec(120 + 9 * i, seed=10 * k + i, sentence=f"{s}{i}") for i in range(4)]
            for k, s in enumerate(("train", "val", "test"))}


@bit_env
def test_default_off_changes_nothing(monkeypatch, tmp_path):
    ds = _toy_dataset()
    arrays = {s: [r["spikes"] for r in v] for s, v in ds.items()}
    snapshot = {s: [x.tobytes() for x in v] for s, v in arrays.items()}
    base = ["--name", "toy_s42", "--arm", "B", "--init", "none", "--seed", "42"]
    got, seen = _drive_train_stage2(monkeypatch, tmp_path, base, ds)
    assert "temporal_smoothing" not in seen["args"]  # run.json's args keep their keys
    for s in arrays:
        assert all(r["spikes"] is x for r, x in zip(got[s], arrays[s]))  # the very same arrays reach the Trainer
        assert [r["spikes"].tobytes() for r in got[s]] == snapshot[s]
    config_off = seen["config"]

    ds2 = _toy_dataset()
    expect = {s: [r["spikes"] for r in v] for s, v in ds2.items()}
    got2, seen2 = _drive_train_stage2(monkeypatch, tmp_path, base + ["--temporal-smoothing", "smooth-300ms"], ds2)
    assert seen2["args"]["temporal_smoothing"] == "smooth-300ms"
    e = ts.entry("smooth-300ms")
    for s in expect:
        for r, x in zip(got2[s], expect[s]):
            o = ts.phase_of(e, 42, ts.trial_key({**r, "spikes": x}))
            assert np.array_equal(r["spikes"], ts.smooth(x, 15, o, hold=5))
    off, on = dict(config_off), dict(seen2["config"])
    assert off == on  # the BIT config is untouched by the flag


@bit_env
@needs_launcher
def test_dry_run_on_the_real_baselines():
    needed = [ROOT / "results" / "stage2" / r / "run.json" for r in
              ("B_ssl_s42", "B_ssl_aero-1-audio-diffusion_s42", "C_ssl_l14_b1024_s42")]
    if not all(p.exists() for p in needed):
        pytest.skip("baseline run.json files are not in this checkout")
    rep, ok = launch.dry_run("smooth-300ms", out=None)
    assert ok, json.dumps({k: v["problems"] for k, v in rep["runs"].items()})
    for name, r in rep["runs"].items():
        assert not [x for x in r["self_check"]["rows"] if x["verdict"] == "DIFFERS"]
        changed = {x["path"] for x in r["diff"] if x["verdict"] != "default"}
        assert changed == {"args.name", "args.temporal_smoothing", "config.savestring"}, name


# ---------------------------------------------------------------- the launcher

def _fake_baselines(results: Path):
    for (arm, dec), name in ts.BASELINES.items():
        if name == launch.C_DIFF:
            continue
        args = {"name": name, "arm": arm, "init": "checkpoints/ssl_human/BEST_core" if arm == "B" else
                "checkpoints/stage1/C_l14_b1024_s42/best", "eval_only": None, "seed": 42, "epochs": None,
                "eval_every": 5, "label_fraction": 1.0, "limit": None, "null_decodings": ["greedy"], "no_train": False,
                "llm": "aero-1-audio-diffusion" if dec == "diffusion" else None, "prompt": None}
        config = {"seed": 42, "savestring": name, "dirs": {"checkpoint_dir": "/somewhere/copy/checkpoints/stage2"},
                  "model": {"encoder": {"encoder": {"embedder": {"patch_size": 5}}}}, "training": {"num_epochs": 150}}
        (results / name).mkdir(parents=True)
        (results / name / "run.json").write_text(json.dumps({"args": args, "config": config,
                                                             "n": {"train": 3, "val": 1, "test": 1}}))


@needs_launcher
def test_plan_names_and_arguments(tmp_path):
    _fake_baselines(tmp_path)
    runs = {r["name"]: r for r in launch.plan("smooth-300ms", tmp_path)}
    assert set(runs) == {"B_ssl_smooth300ms_s42", "B_ssl_aero-1-audio-diffusion_smooth300ms_s42",
                         "C_ssl_l14_b1024_smooth300ms_s42", "C_ssl_aero-1-audio-diffusion_smooth300ms_s42"}
    assert runs["B_ssl_smooth300ms_s42"]["cli"] == [
        "--name", "B_ssl_smooth300ms_s42", "--arm", "B", "--init", "checkpoints/ssl_human/BEST_core", "--seed", "42",
        "--temporal-smoothing", "smooth-300ms"]
    c = runs["C_ssl_aero-1-audio-diffusion_smooth300ms_s42"]
    assert c["baseline_args"] == {"name": "C_ssl_aero-1-audio-diffusion_s42", "arm": "C",
                                  "init": "checkpoints/stage1/C_l14_b1024_s42/best", "seed": 42,
                                  "llm": "aero-1-audio-diffusion"}  # ops/c-diffusion/launch.py's plain entry
    assert "--llm" in c["cli"] and c["cli"][c["cli"].index("--llm") + 1] == "aero-1-audio-diffusion"


@needs_launcher
def test_diff_verdicts_and_path_normalization():
    base = {"args": {"name": "a", "seed": 42}, "config": {"savestring": "a", "lr": 5e-5,
                                                           "path": "/copy-a/checkpoints/hf/Aero"}}
    new = {"args": {"name": "b", "seed": 42, "runtime": "reference", "temporal_smoothing": "smooth-300ms",
                    "ablation": "frozen-B"},
           "config": {"savestring": "b", "lr": 5e-5, "path": "/copy-b/repo/checkpoints/hf/Aero"}}
    rows = {r["path"]: r["verdict"] for r in launch.diff(base, new, launch.IDENTITY | launch.ABLATION)}
    assert rows == {"args.name": "allowed", "config.savestring": "allowed", "args.temporal_smoothing": "allowed",
                    "args.runtime": "default", "args.ablation": "DIFFERS"}
    new["config"]["lr"] = 1e-4
    assert {r["path"] for r in launch.diff(base, new, launch.IDENTITY | launch.ABLATION)
            if r["verdict"] == "DIFFERS"} == {"args.ablation", "config.lr"}


@needs_launcher
def test_estimate_calibration_and_fit(tmp_path):
    rng = np.random.default_rng(0)
    lengths = np.clip(rng.normal(875, 300, 8072), 138, 2475).astype(int)
    lengths[0] = 2475
    f = tmp_path / "lengths.json"
    f.write_text(json.dumps(lengths.tolist()))
    rep = launch.estimate("smooth-300ms", f, results=tmp_path)  # no timing logs: memory and ratios only
    icept, slope = rep["calibration"]["diffusion_mem_gib"].values()
    assert icept + slope * 384 == pytest.approx(51.522) and icept + slope * 640 == pytest.approx(79.67)
    ar = rep["runs"]["B_ssl_smooth300ms_s42"]
    assert ar["peak_gib"]["baseline"] == pytest.approx(35.87, abs=0.5)
    assert ar["peak_gib"]["smoothed"] < launch.GPU_SMALL[1] and ar["fits_small_gpu"]
    assert 0.3 < ar["train_ratio"] < 0.5
    dif = rep["runs"]["B_ssl_aero-1-audio-diffusion_smooth300ms_s42"]
    assert dif["max_bucket"] == {"baseline": 640.0, "smoothed": 256.0}
    assert not dif["fits_small_gpu"] and 0 < dif["batches_over_small_gpu"] < 1
    assert rep["tokens_per_trial"]["smoothed"]["max"] <= 166
    one_s = launch.estimate("smooth-1s", f, results=tmp_path)["runs"]["B_ssl_aero-1-audio-diffusion_smooth1s_s42"]
    assert one_s["max_bucket"]["smoothed"] == 128.0 and one_s["fits_small_gpu"]


FAKE_TRAIN = """
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
name = args[args.index("--name") + 1]
run = json.loads(Path({template!r}).read_text())
run["args"]["name"] = name
run["config"]["savestring"] = name
out = Path({results!r}) / name
out.mkdir(parents=True, exist_ok=True)
(out / "run.json").write_text(json.dumps(run))
time.sleep({sleep})
"""


def _run_with_fake(tmp_path, mutate, sleep):
    results, root = tmp_path / "results", tmp_path / "root"
    _fake_baselines(results)
    for d in ("checkpoints/ssl_human/BEST_core", "checkpoints/stage1/C_l14_b1024_s42/best"):
        (root / d).mkdir(parents=True)
        for f in ("encoder.bin", "projector.bin"):
            (root / d / f).write_bytes(b"x")
    base = json.loads((results / "B_ssl_s42" / "run.json").read_text())
    run = {"args": base["args"] | {"temporal_smoothing": "smooth-300ms"}, "config": base["config"], "n": base["n"],
           "init_report": {"encoder": {"loaded": 115}}, "temporal_smoothing": {"name": "smooth-300ms"}}
    mutate(run)
    template = tmp_path / "run_template.json"
    template.write_text(json.dumps(run))
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE_TRAIN.format(template=str(template), results=str(results), sleep=sleep))
    rc = launch.run_one("B_ssl_smooth300ms_s42", "smooth-300ms", script, results, root, guard_minutes=0.5, poll_s=0.05)
    return rc, json.loads((results / "B_ssl_smooth300ms_s42" / "launcher.json").read_text())


@needs_launcher
def test_run_guard_passes_a_matching_run(tmp_path):
    rc, rec_ = _run_with_fake(tmp_path, lambda r: None, sleep=0.5)
    assert rc == 0 and rec_["rc"] == 0 and rec_["guard"]["problems"] == []
    assert rec_["cli"][-2:] == ["--temporal-smoothing", "smooth-300ms"]
    assert "scripts/train_stage2.py" in rec_["files_sha256"]


@needs_launcher
def test_run_guard_stops_a_changed_config(tmp_path):
    def mutate(r):
        r["config"]["training"]["num_epochs"] = 100

    rc, rec_ = _run_with_fake(tmp_path, mutate, sleep=20)
    assert rc == 1 and any("num_epochs" in p for p in rec_["guard"]["problems"])


@needs_launcher
def test_preflight_refuses_an_existing_run_and_a_missing_init(tmp_path):
    results, root = tmp_path / "results", tmp_path / "root"
    _fake_baselines(results)
    r = next(x for x in launch.plan("smooth-300ms", results) if x["arm"] == "C" and x["decoder"] == "AR")
    problems = launch.preflight(r, results, root)
    assert any("encoder.bin" in p for p in problems) and any("projector.bin" in p for p in problems)
    (results / r["name"]).mkdir()
    (results / r["name"] / "summary.json").write_text("{}")
    assert any("already exists" in p for p in launch.preflight(r, results, root))


# ---------------------------------------------------------------- the window probe


def test_window_targets_dominant_and_bag():
    lab = np.array([-1, 3, 3, 3, 7, 7, 7, 7, 7, 9] + [-1] * 6 + [5, 5, 5, 9])
    edges = np.array([0, 10, 20])
    dom, bag, ok = wp.window_targets(lab, edges, min_labelled=0.5, bag_min_bins=3)
    assert ok.tolist() == [True, False]  # the second window has 4 of 10 bins labelled
    assert dom[0] == 6 and set(np.flatnonzero(bag[0])) == {2, 6}  # vocab 7 -> class 6 (5 bins); 9 has 1 bin
    dom, bag, ok = wp.window_targets(lab, edges, min_labelled=0.3, bag_min_bins=3)
    assert ok.tolist() == [True, True] and dom[1] == 4 and set(np.flatnonzero(bag[1])) == {4}
    assert wp.window_targets(np.array([2, 2, 4, 4]), np.array([0, 4]))[0][0] == 1  # a tie: the lower class


def test_nested_features_contain_the_smoothed_ones():
    x = np.random.default_rng(0).standard_normal((61, 3)).astype(np.float32)
    w, o, k = 15, 2, 2
    z, edges = ts.smooth(x, w, o), ts.window_edges(61, w, o)
    idx = np.arange(len(z))
    s, u = wp.context_features(z, idx, k), wp.nested_features(x, z, edges, idx, k, w)
    assert s.shape == (len(z), 5 * 3) and u.shape == (len(z), (5 + 3) * 3)
    assert np.array_equal(u[:, :15], s)
    assert np.array_equal(s[0, :6], np.zeros(6))  # context beyond the trial
    full = [j for j in idx if edges[j + 1] - edges[j] == w]
    fine = u[full, 15:].reshape(len(full), 3, 3)
    assert np.allclose(fine.mean(1), z[full], atol=1e-6)  # the centre window at 100 ms averages to its sample


def _synthetic(code: str, n_trials=240, t=150, c=6, seed=0):
    """Trials of 150 bins whose 100 ms frames carry phoneme labels. Each 300 ms window holds two classes:
    'order': the class is which of two channel patterns comes first (only the order inside the window differs);
    'bag': each class has its own sustained pattern."""
    rng = np.random.default_rng(seed)
    pats = rng.standard_normal((2, c)) * 2
    recs, labels = [], []
    for i in range(n_trials):
        x = rng.standard_normal((t, c)).astype(np.float32) * 0.5
        frames = np.full(t // 5, -1)
        for start in range(0, t, 15):
            cls = int(rng.integers(0, 2))
            first, second = (pats[0], pats[1]) if cls == 0 else (pats[1], pats[0])
            if code == "order":  # 7 + 7 bins: the window mean is the same for both classes
                x[start:start + 7] += first
                x[start + 7:start + 14] += second
            else:
                x[start:start + 15] += pats[cls]
            frames[start // 5:start // 5 + 3] = cls + 1
        recs.append({"spikes": x, "sentence": f"s{i}", "day": "d", "block": 0})
        labels.append(frames)
    return recs, labels


@pytest.mark.parametrize("code", ["order", "bag"])
def test_probe_sees_the_order_only_without_smoothing(tmp_path, code):
    e = ts.entry("x", registry(tmp_path, {"x": {"tag": "x", "window_ms": 300, "phase": 0}}))
    recs, labels = _synthetic(code)
    data = {s: wp.build_split(recs[a:b], labels[a:b], e, 42, context=1)
            for s, (a, b) in {"train": (0, 160), "val": (160, 200), "test": (200, 240)}.items()}
    assert len(data["test"]["trial"]) == 40 * 10
    res = wp.run_probes(data, seed=0, n_boot=50, hidden=32)
    d = res["dominant"]
    assert d["baselines"]["majority"] < 0.6
    if code == "order":
        assert d["smoothed"]["linear"]["accuracy"] < 0.62 and d["smoothed"]["mlp"]["accuracy"] < 0.62
        assert d["unsmoothed"]["linear"]["accuracy"] > 0.95
    else:
        assert d["smoothed"]["linear"]["accuracy"] > 0.95 and d["smoothed"]["linear"]["info_bits"] > 0.8
    assert res["bag"]["unsmoothed"]["linear"]["macro_auc"] > 0.5


def test_linear_bag_probe_reaches_the_prior_and_reads_rare_classes():
    """Rare classes (3%, like the phoneme bag): with nothing to read, the linear probe scores ~0 bits, not below the
    prior (the Adam version scored -13 to -17 bits on the real windows), and it reads a linear code well."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((30000, 32)).astype(np.float32)
    y = rng.random((30000, 20)) < 0.03
    p = wp.fit_multilabel(x[:20000], y[:20000], x[20000:25000], y[20000:25000], seed=0)
    assert abs(wp.score_multilabel(p, x[25000:], y[25000:], n_boot=0)["info_bits"]) < 0.1
    assert {g["l2"] for g in p["grid"]} == {1e-5, 1e-4, 1e-3, 1e-2} and p["l2"] in {g["l2"] for g in p["grid"]}
    y = x[:, :20] > 1.9  # ~3% each, read off one channel
    p = wp.fit_multilabel(x[:20000], y[:20000], x[20000:25000], y[20000:25000], seed=0)
    r = wp.score_multilabel(p, x[25000:], y[25000:], n_boot=0)
    assert r["info_bits"] > 1.0 and r["macro_auc"] > 0.95


def test_probe_windows_are_the_encoder_input(tmp_path):
    e = ts.entry("smooth-300ms")
    recs, labels = _synthetic("bag", n_trials=6)
    data = wp.build_split(recs, labels, e, 42, context=0, unsmoothed=False, min_labelled=0.0)
    for t, r in enumerate(recs):  # every window is labelled here, so the probe has all of them, in order
        enc, _ = ts.transform_trial(r, e, 42)
        assert np.array_equal(data["smoothed"][data["trial"] == t], enc[::ts.PATCH])  # one sample per token


def test_probe_script_end_to_end_on_synthetic_trials():
    probe_cli = _load("smoothing_probe_cli", ROOT / "scripts" / "temporal_smoothing_probe.py")
    recs, labels = _synthetic("bag", n_trials=60)
    ds = {"train": recs[:40], "val": recs[40:50], "test": recs[50:]}
    lab = {s: {"labels": labels[a:b], "sentences": [r["sentence"] for r in ds[s]]}
           for s, (a, b) in {"train": (0, 40), "val": (40, 50), "test": (50, 60)}.items()}
    probe_cli.check_labels(ds, lab)
    rep = probe_cli.probe_entry(ds, lab, "smooth-300ms", 42, 2, 200, 100, "cpu", 20, 0.5, 3)
    assert rep["splits"]["train"]["used"] <= 220 and rep["splits"]["test"]["keep_prob"] == 1.0
    assert rep["splits"]["test"]["digest"] == ts.split_digest(ds["test"], ts.entry("smooth-300ms"), 42)
    md = probe_cli.markdown(rep)
    assert "| dominant | smoothed | linear |" in md and "majority class" in md
    bad = {s: dict(v) for s, v in lab.items()}
    bad["val"] = {"labels": lab["val"]["labels"], "sentences": lab["val"]["sentences"][::-1]}
    with pytest.raises(ValueError, match="sentences differ"):
        probe_cli.check_labels(ds, bad)


def test_auc_matches_pairs():
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 5, 60).astype(float), rng.random(60) < 0.4
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert wp.auc(s, y) == pytest.approx(brute)
    assert np.isnan(wp.auc(s, np.zeros(60, bool)))


# ---------------------------------------------------------------- the readout

REFS = [f"w{i} x{i} y{i} z{i}" for i in range(200)]


def _write(root, name, wrong_real, wrong_null, refs=REFS):
    d = root / name / "decodes"
    d.mkdir(parents=True)
    for cond, wrong in (("real", wrong_real), ("null_shuffled", wrong_null), ("null_prompt_only", wrong_null)):
        hyps = [" ".join(["bad"] * k + r.split()[k:]) for r, k in zip(refs, wrong)]
        pd.DataFrame({"trial": range(len(refs)), "reference": refs, "decoded": hyps}).to_csv(
            d / f"test_greedy_{cond}.csv", index=False)


def test_readout_costs_and_differences_in_differences(tmp_path):
    g = np.random.default_rng(0)
    null = np.full(200, 4)
    p = {("B", "AR"): (0.35, 0.70), ("B", "diffusion"): (0.20, 0.30), ("C", "AR"): (0.30, 0.65),
         ("C", "diffusion"): (0.18, 0.28)}  # (baseline, smoothed) word error rates
    wrong = {}
    for cell, (pb, ps) in p.items():
        b = ts.BASELINES[cell]
        for name, q in ((b, pb), (ts.smoothed_name(b, "smooth300ms"), ps)):
            wrong[name] = g.binomial(4, q, 200)
            _write(tmp_path, name, wrong[name], null)
    probe = tmp_path / "probe.json"
    digests = {"train": {"digest": "aa"}, "test": {"digest": "bb"}}
    probe.write_text(json.dumps({"seed": 42, "context": 2, "splits": digests, "results": {
        "dominant": {"baselines": {"chance": 0.025, "majority": 0.2}}, "bag": {"baselines": {}}}}))
    good = ts.smoothed_name(ts.BASELINES[("B", "AR")], "smooth300ms")
    (tmp_path / good / "run.json").write_text(json.dumps({"temporal_smoothing": {"splits": digests}}))
    bad = ts.smoothed_name(ts.BASELINES[("C", "AR")], "smooth300ms")
    other = {"temporal_smoothing": {"splits": {"train": {"digest": "zz"}}}}
    (tmp_path / bad / "run.json").write_text(json.dumps(other))
    rep = report.report("smooth-300ms", tmp_path, {}, "test", 500, 0, probe)
    wer = {r: v.sum() / 800 for r, v in wrong.items()}
    bar = ts.BASELINES[("B", "AR")]
    assert rep["cells"]["B AR"]["cost"]["value"] == pytest.approx(wer[good] - wer[bar])
    assert rep["cells"]["B AR"]["grounding_kept"]["value"] == pytest.approx((1 - wer[good]) / (1 - wer[bar]))
    bd, bds = ts.BASELINES[("B", "diffusion")], ts.smoothed_name(ts.BASELINES[("B", "diffusion")], "smooth300ms")
    gain = rep["diffusion_gain"]["B"]
    assert gain["baseline"]["value"] == pytest.approx(wer[bar] - wer[bd])
    assert gain["change"]["value"] == pytest.approx((wer[good] - wer[bar]) - (wer[bds] - wer[bd]))
    assert gain["change"]["ci"][0] > 0  # AR loses far more than diffusion: diffusion's gain grows
    assert gain["grounding_kept_diff"]["value"] > 0
    al = rep["alignment_gain"]["AR"]
    assert al["baseline"]["value"] == pytest.approx(wer[bar] - wer[ts.BASELINES[("C", "AR")]])
    assert rep["probe"]["windows_match_runs"] == {good: True, bad: False}
    md = report.markdown(rep)
    assert "| B AR |" in md and "Probe windows" in md


def test_readout_skips_missing_runs_and_refuses_other_trials(tmp_path):
    zero, null = np.zeros(200, int), np.full(200, 4)
    _write(tmp_path, "B_ssl_s42", zero, null)
    _write(tmp_path, "B_ssl_smooth300ms_s42", zero + 1, null)
    rep = report.report("smooth-300ms", tmp_path, {}, "test", 100, 0, None)
    assert set(rep["cells"]) == {"B AR"} and "C_ssl_aero-1-audio-diffusion_s42" in rep["missing"]
    assert rep["diffusion_gain"]["B"] == {} and "change" not in rep["alignment_gain"]["AR"]
    _write(tmp_path, "C_ssl_l14_b1024_s42", zero, null, refs=REFS[::-1])
    with pytest.raises(ValueError, match="references differ"):
        report.report("smooth-300ms", tmp_path, {}, "test", 100, 0, None)
