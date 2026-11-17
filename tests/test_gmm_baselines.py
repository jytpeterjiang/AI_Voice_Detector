"""Regression tests use generated mono audio; no ASVspoof download is needed."""
import importlib.util
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ASVspoof_2021/ASVspoof 2021 Baseline CM & Evaluation Package"


def load_module(path, name, monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["LFCC", "CQCC"])
def baseline(request, monkeypatch):
    kind = request.param
    path = BASE / f"LA/Baseline-{kind}-GMM/python/gmm.py"
    return kind.lower(), load_module(path, f"gmm_{kind}", monkeypatch)


@pytest.fixture
def audio(tmp_path):
    fs = 16000
    time = np.arange(fs) / fs
    rng = np.random.default_rng(42)
    rows = []
    for i, frequency in enumerate([180, 240, 900, 1200]):
        name = f"sample_{i}"
        signal = 0.3 * np.sin(2 * np.pi * frequency * time)
        signal += 0.02 * rng.standard_normal(fs)
        sf.write(tmp_path / f"{name}.flac", signal, fs)
        rows.append(f"speaker {name} - - {'bonafide' if i < 2 else 'spoof'}")
    protocol = tmp_path / "protocol.txt"
    protocol.write_text("\n".join(rows) + "\n")
    return protocol


def test_generated_audio_training_scoring_and_eer(baseline, audio, tmp_path, monkeypatch):
    kind, module = baseline
    monkeypatch.chdir(tmp_path)
    filename = str(tmp_path / "sample_0.flac")
    features = module.extract_features(filename, kind)
    assert features.shape[0] == 60
    assert features.shape[1] > 10
    assert np.isfinite(features).all()
    if kind == "cqcc":
        # Independently check that deltas run over time, not cepstral indices.
        def reference_delta(values):
            padded = np.pad(values, ((0, 0), (2, 2)), mode="edge")
            frames = values.shape[1]
            return sum(i * (padded[:, 2+i:2+i+frames] - padded[:, 2-i:2-i+frames])
                       for i in [1, 2]) / 10
        np.testing.assert_allclose(features[20:40], reference_delta(features[:20]), atol=1e-12)
        np.testing.assert_allclose(features[40:], reference_delta(features[20:40]), atol=1e-12)
    np.testing.assert_allclose(module.extract_features(filename, kind, cached=True), features)
    np.testing.assert_allclose(module.extract_features(filename, kind, cached=True), features)
    # Real sklearn fitting and EM, using two components for a small smoke test.
    models = {}
    np.random.seed(42)
    for label, key in [("bonafide", "bona"), ("spoof", "spoof")]:
        model = module.train_gmm(label, kind, [str(audio)], [str(tmp_path) + "/"],
                                 ".flac", "training.pkl", 2, init_only=False)
        models[key] = model._get_parameters()
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(pickle.dumps(models))
    scores = tmp_path / "scores.txt"
    module.scoring(str(scores), str(model_file), kind, str(audio), str(tmp_path) + "/", ".flac")
    frame = pd.read_csv(scores, sep=" ", header=None)
    assert frame[0].tolist() == [f"sample_{i}" for i in range(4)]
    assert np.isfinite(frame[1]).all()
    assert frame[1].nunique() > 1
    metrics = load_module(BASE / "eval-package/eval_metrics.py", "eval_metrics_test", monkeypatch)
    eer, _ = metrics.compute_eer(frame[1].to_numpy()[:2], frame[1].to_numpy()[2:])
    assert 0 <= eer <= 1
    # Partial checkpoints may have string IDs rather than consecutive integer keys.
    checkpoints = {}
    for key, params in models.items():
        path = tmp_path / f"{key}.pkl"
        path.write_bytes(pickle.dumps(params))
        checkpoints[key] = str(path)
    partial = tmp_path / "partials.txt"
    module.scoring_partials(str(partial), {"checkpoint": checkpoints}, kind,
                            str(audio), str(tmp_path) + "/", ".flac")
    np.testing.assert_allclose(pd.read_csv(partial, sep=" ", header=None)[1], frame[1])
    # A missing audio file must abort, never turn into a valid zero score.
    bad_protocol = tmp_path / "missing.txt"
    bad_protocol.write_text("speaker nonexistent - - spoof\n")
    failed_output = tmp_path / "failed.txt"
    for score_fn, model_arg in [(module.scoring, str(model_file)),
                                (module.scoring_partials, {"checkpoint": checkpoints})]:
        with pytest.raises(RuntimeError, match="nonexistent"):
            score_fn(str(failed_output), model_arg, kind, str(bad_protocol),
                     str(tmp_path) + "/", ".flac")
        assert not failed_output.exists()
    monkeypatch.setattr(module.GaussianMixture, "score", lambda self, data: float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        module.scoring(str(failed_output), str(model_file), kind, str(audio),
                       str(tmp_path) + "/", ".flac")
    assert not failed_output.exists()
    # An extraction exception must also close the cache.
    cache_file = "cqcc-v2.h5" if kind == "cqcc" else "lfcc.h5"
    with h5py.File(cache_file, "a") as cache:
        cache.attrs["reopened"] = True


@pytest.mark.parametrize("track", ["LA", "PA", "DF"])
def test_eval_accepts_only_selected_track(track, tmp_path, monkeypatch):
    module = load_module(BASE / "eval-package/main.py", "evaluation_main", monkeypatch)
    scores = tmp_path / "scores.txt"
    scores.write_text("sample 1.0\n")
    keys = tmp_path / "keys"
    (keys / track).mkdir(parents=True)
    args = SimpleNamespace(cm_score_file=str(scores), metadata=str(keys), track=track, subset="eval")
    assert module.sanity_check(args)
    args.track = "invalid"
    assert not module.sanity_check(args)
    args.track = next(t for t in ["LA", "PA", "DF"] if t != track)
    assert not module.sanity_check(args)


@pytest.mark.parametrize("track", ["PA", "DF"])
@pytest.mark.parametrize("kind", ["LFCC", "CQCC"])
def test_shared_gmm_imports(track, kind):
    path = BASE / track / f"Baseline-{kind}-GMM/python"
    subprocess.run([sys.executable, "-c", "import gmm; assert callable(gmm.extract_features)"],
                   cwd=path, check=True, capture_output=True, text=True)


def test_shared_packages_and_resources():
    aliases = json.loads((ROOT / "tests/shared_aliases.json").read_text())
    for entry in aliases:
        path, target = BASE / entry["path"], BASE / entry["target"]
        if path.is_dir():
            # Check package discovery without installing optional torch models.
            code = ("import importlib.util; "
                    f"spec=importlib.util.find_spec({path.name!r}); "
                    "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
                    "from pathlib import Path; "
                    "assert all(Path(p).is_dir() for p in module.__path__); "
                    "assert any(Path(module.__path__[0]).rglob('*.py'))")
            subprocess.run([sys.executable, "-c", code], cwd=path.parent, check=True,
                           capture_output=True, text=True)
        elif path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
        else:
            def normalized(file):
                return "\n".join(line.rstrip() for line in file.read_text(encoding="utf-8").splitlines()).rstrip()
            assert normalized(path) == normalized(target)
