"""Regression tests use generated mono audio; no ASVspoof download is needed."""
import importlib.util
import json
import pickle
import runpy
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


@pytest.fixture(params=[("LA", "LFCC"), ("LA", "CQCC"), ("DF", "CQCC"), ("PA", "CQCC")],
                ids=["LA-LFCC", "LA-CQCC", "DF-CQCC", "PA-CQCC"])
def baseline(request, monkeypatch):
    track, kind = request.param
    path = BASE / f"{track}/Baseline-{kind}-GMM/python/gmm.py"
    return kind.lower(), load_module(path, f"gmm_{track}_{kind}", monkeypatch)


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
            padded = np.pad(values, ((0, 0), (3, 3)), mode="edge")
            frames = values.shape[1]
            return sum(i * (padded[:, 3+i:3+i+frames] - padded[:, 3-i:3-i+frames])
                       for i in [1, 2, 3]) / 28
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
    cache_file = module.CQCC_CACHE_FILE if kind == "cqcc" else "lfcc.h5"
    with h5py.File(cache_file, "a") as cache:
        cache.attrs["reopened"] = True


@pytest.mark.parametrize("track", ["LA", "DF"])
def test_lfcc_entry_exports_and_scores_full_em(track, audio, tmp_path, monkeypatch):
    directory = BASE / track / "Baseline-LFCC-GMM/python"
    gmm = load_module(directory / "gmm.py", f"{track}_lfcc_export_test", monkeypatch)
    monkeypatch.chdir(tmp_path)
    # Exercise LA's upgrade path and DF's first run in a clean model directory.
    if track == "LA":
        for name in ("gmm_LA_lfcc.pkl", "gmm_LA_lfcc.pkl_bonafide_init_partial.pkl",
                     "gmm_LA_lfcc.pkl_spoof_init_partial.pkl", "gmm_lfcc_asvspoof21_la.pkl"):
            Path(name).write_bytes(pickle.dumps("legacy initialization"))

    models = {}

    def train(**kwargs):
        assert kwargs["ncomp"] == 512 and kwargs["init_only"] is False
        # Exercise real initialization and EM, scaling only the fixture paths and size.
        kwargs.update(train_keys=[str(audio)], train_folders=[str(tmp_path) + "/"], ncomp=2)
        label = kwargs["data_label"]
        model = gmm.train_gmm(**kwargs)
        init_path = Path(f"{kwargs['dict_file']}_{label}_init_partial.pkl")
        init_weights, init_means, *_ = pickle.loads(init_path.read_bytes())
        assert not (np.allclose(init_weights, model.weights_) and np.allclose(init_means, model.means_))
        models[label] = model
        return model

    def score(**kwargs):
        kwargs.update(eval_ndx=str(audio), eval_folder=str(tmp_path) + "/")
        gmm.scoring(**kwargs)

    monkeypatch.setitem(sys.modules, "gmm", SimpleNamespace(train_gmm=train, scoring=score))
    runpy.run_path(str(directory / "asvspoof2021_baseline.py"), run_name="__main__")
    assert set(models) == {"bonafide", "spoof"}
    exported = pickle.loads(Path("gmm_lfcc_asvspoof21_la.pkl").read_bytes())
    assert set(exported) == {"bona", "spoof"}
    for key, label in (("bona", "bonafide"), ("spoof", "spoof")):
        for saved, expected in zip(exported[key], models[label]._get_parameters(), strict=True):
            np.testing.assert_array_equal(saved, expected)

    runpy.run_path(str(directory / "gmm_scoring_asvspoof21.py"), run_name="__main__")
    scores = pd.read_csv(f"scores-lfcc-asvspoof21-{track}.txt", sep=" ", header=None)
    assert scores[0].tolist() == [f"sample_{i}" for i in range(4)]
    for audio_id, saved_score in scores.itertuples(index=False, name=None):
        frames = gmm.extract_lfcc(str(tmp_path / (audio_id + ".flac"))).T
        assert saved_score == pytest.approx(models["bonafide"].score(frames) - models["spoof"].score(frames))

    # A repeat invocation can restore the scoring file from the completed EM cache.
    model_file = Path("gmm_lfcc_asvspoof21_la.pkl")
    first_export = model_file.read_bytes()
    model_file.unlink()
    monkeypatch.setattr(sys.modules["gmm"], "train_gmm", lambda **kw: pytest.fail("unexpected retraining"))
    runpy.run_path(str(directory / "asvspoof2021_baseline.py"), run_name="__main__")
    assert model_file.read_bytes() == first_export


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


# Expected values are from each official MATLAB baseline, both training and
# pretrained configurations: <track>/Baseline-CQCC-GMM/matlab/
# CQCC_GMM_ASVspoof_2021_baseline.m in asvspoof-challenge/2021.
@pytest.mark.parametrize("track,fmax,cache_name", [
    ("LA", 4000, "cqcc-la-df-v3.h5"),
    ("DF", 4000, "cqcc-la-df-v3.h5"),
    ("PA", 8000, "cqcc-pa-v3.h5"),
])
def test_official_cqcc_parameters_and_cache_isolation(track, fmax, cache_name,
                                                     audio, tmp_path, monkeypatch):
    module = load_module(BASE / f"{track}/Baseline-CQCC-GMM/python/gmm.py",
                         f"official_cqcc_{track}", monkeypatch)
    monkeypatch.chdir(tmp_path)
    filename = str(tmp_path / "sample_0.flac")
    for old_name in ["cqcc.h5", "cqcc-v2.h5"]:
        with h5py.File(old_name, "w") as cache:
            cache.create_dataset(filename, data=np.full((60, 20), np.nan))
    calls = []
    real_extract = module.extract_cqcc

    def record_parameters(sig, fs, **kwargs):
        calls.append((fs, kwargs))
        return real_extract(sig, fs, **kwargs)

    monkeypatch.setattr(module, "extract_cqcc", record_parameters)
    features = module.extract_features(filename, "cqcc", cached=True)
    assert calls == [(16000, dict(B=12, fmin=62.5, fmax=fmax, d=16, cf=19))]
    assert features.shape[0] == 60 and np.isfinite(features).all()
    assert Path(cache_name).is_file()
    np.testing.assert_allclose(module.extract_features(filename, "cqcc", cached=True), features)
    assert len(calls) == 1  # Correctly configured features were cached.
    low_rate = tmp_path / "low_rate.wav"
    sf.write(low_rate, np.zeros(6000), 6000)
    with pytest.raises(ValueError, match="sample rate is too low"):
        module.extract_features(str(low_rate), "cqcc")


@pytest.mark.parametrize("track,model_track", [("LA", "la"), ("DF", "la"), ("PA", "pa")])
def test_cqcc_entries_do_not_reuse_old_models(track, model_track, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def train(**kwargs):
        calls.append(kwargs)
        checkpoint = Path(kwargs['dict_file'] + '_' + kwargs['data_label'] + '_init_partial.pkl')
        checkpoint.write_bytes(pickle.dumps(kwargs['data_label']))
        return SimpleNamespace(_get_parameters=lambda: kwargs['data_label'])

    scores = []
    monkeypatch.setitem(sys.modules, "gmm", SimpleNamespace(train_gmm=train,
                                                          scoring=lambda **kwargs: scores.append(kwargs)))
    # Deliberately invalid old checkpoints/models: none may be read or reused.
    old_prefix = f"gmm_{model_track.upper()}_cqcc.pkl"
    for name in [old_prefix, old_prefix + '_bonafide_init_partial.pkl',
                 old_prefix + '_spoof_init_partial.pkl', f"gmm_cqcc_asvspoof21_{model_track}.pkl"]:
        Path(name).write_bytes(b'old incompatible model')
    directory = BASE / f"{track}/Baseline-CQCC-GMM/python"
    runpy.run_path(str(directory / 'asvspoof2021_baseline.py'), run_name='__main__')
    runpy.run_path(str(directory / 'gmm_scoring_asvspoof21.py'), run_name='__main__')
    assert len(calls) == 2
    assert all(call['dict_file'] == f"gmm_{model_track.upper()}_cqcc_v3.pkl" for call in calls)
    model_path = f"gmm_cqcc_asvspoof21_{model_track}_v3.pkl"
    assert scores[0]['dict_file'] == model_path
    assert pickle.loads(Path(model_path).read_bytes()) == {'bona': 'bonafide', 'spoof': 'spoof'}


@pytest.mark.parametrize("fmax,samples", [(4000, 1009), (8000, 2033)])
def test_cqcc_frequency_resampling_and_dct_definition(fmax, samples, monkeypatch):
    """An analytic log spectrum tests the frequency grid without a MATLAB oracle."""
    module = load_module(BASE / "LA/Baseline-CQCC-GMM/python/gmm.py", "cqcc_math", monkeypatch)
    frequencies = 62.5 * 2 ** (np.arange(round(12 * np.log2(fmax / 62.5)) + 1) / 12)
    # A cubic spline must reproduce this quadratic in frequency independently
    # for each frame. Time is deliberately non-polynomial and has only 3 frames.
    time_offsets = np.array([0.1, -0.2, 0.4])
    spectrum = (frequencies[:, None] / fmax) ** 2 + time_offsets
    coefficients = np.sqrt(np.exp(spectrum) - np.finfo(float).eps)
    monkeypatch.setattr(module, "cqt", lambda *args: {"c": coefficients})
    features = module.extract_cqcc(np.zeros(16), 16000, 62.5, fmax)
    uniform = 62.5 + np.arange(samples) * 3.90625  # fmin/d, not a demo ratio
    expected_spectrum = (uniform[:, None] / fmax) ** 2 + time_offsets
    # Definition of the orthonormal DCT-II, independent of scipy.fft.dct.
    basis = np.cos(np.pi * np.arange(20)[:, None] * (np.arange(samples) + 0.5) / samples)
    basis *= np.sqrt(2 / samples)
    basis[0] /= np.sqrt(2)
    np.testing.assert_allclose(features[:20], basis @ expected_spectrum, atol=1e-11)
    assert features.shape == (60, 3)
