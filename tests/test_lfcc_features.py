"""LFCC front ends and per-utterance normalisation, using generated audio only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from full_grid import features
from full_grid.train import inputs
from full_grid.verify import result_name
import LFCC_pipeline
from spafe.fbanks.linear_fbanks import linear_filter_banks

FS, NFFT, NFILTS = 16000, 1024, 70


def spafe_bank(high_freq):
    bank, _ = linear_filter_banks(nfilts=NFILTS, nfft=NFFT, fs=FS, low_freq=0,
                                  high_freq=high_freq, scale="constant")
    return bank


def tone_power(frequency):
    window = np.hamming(480)  # one 30 ms frame at 16 kHz
    signal = np.sin(2 * np.pi * frequency * np.arange(480) / FS)
    return np.abs(np.fft.rfft(window * signal, NFFT)) ** 2


def test_true_band_matches_spafe_when_axes_coincide():
    # On 0 to fs/2, spafe's bin labels are the real frequencies.
    np.testing.assert_array_equal(
        LFCC_pipeline.true_band_filter_banks(NFILTS, NFFT, FS, 0, FS / 2), spafe_bank(FS / 2))


def test_true_band_filters_cover_only_real_0_to_4khz():
    bank = LFCC_pipeline.true_band_filter_banks(NFILTS, NFFT, FS, 0, 4000)
    real = np.arange(NFFT // 2 + 1) * FS / NFFT
    assert not bank[:, real > 4000].any()
    # Interior bins are covered with unit total weight, as in spafe's constant scale.
    np.testing.assert_allclose(bank[:, (real > 60) & (real < 3940)].sum(axis=0), 1, atol=1e-12)
    power = tone_power(3000)
    assert (bank @ power).sum() / power.sum() > 0.999
    power = tone_power(6000)
    assert (bank @ power).sum() / power.sum() < 1e-4


def test_archived_spafe_filters_reach_real_8khz():
    # The archived front end asks for 0-4000 Hz but spafe stretches it over 0-8000 Hz.
    bank = spafe_bank(4000)
    real = np.arange(NFFT // 2 + 1) * FS / NFFT
    assert bank[:, real > 7800].any()
    power = tone_power(6000)
    assert (bank @ power).sum() / power.sum() > 0.999


def test_named_front_ends(tmp_path):
    time = np.arange(FS) / FS
    rng = np.random.default_rng(0)
    base = 0.3 * np.sin(2 * np.pi * 500 * time) + 0.01 * rng.standard_normal(FS)
    paths = {}
    for name, signal in (("base", base), ("tone", base + 0.3 * np.sin(2 * np.pi * 6000 * time))):
        paths[name] = tmp_path / f"{name}.flac"
        sf.write(paths[name], signal, FS, subtype="PCM_16")
    default = features.extract(str(paths["base"]))
    np.testing.assert_array_equal(default, features.baseline.gmm.extract_lfcc(str(paths["base"])).T)
    change = {}
    for name in features.FEATURES:
        a, b = (features.extract(str(paths[key]), name) for key in ("base", "tone"))
        assert a.shape == default.shape and np.isfinite(a).all()
        change[name] = np.abs(a[:, :20] - b[:, :20]).max()
    # A 6 kHz tone moves the archived cepstra, but barely touches the 0-4 kHz ones.
    assert change["lfcc-spafe"] > 1 and change["lfcc-4k"] < 0.1 * change["lfcc-spafe"]


@pytest.fixture
def utterances():
    rng = np.random.default_rng(7)
    lengths = [5, 1, 40, 13]
    x = rng.normal(3, 2, (sum(lengths), 60)) * np.linspace(0.1, 10, 60)
    x[:5, 7] = 4.25  # constant column inside one utterance
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return x, starts, lengths


def test_cmvn_definition(utterances):
    x, starts, lengths = utterances
    out = features.normalize(x, "cmvn", starts)
    for a, n in zip(starts, lengths):
        seg = x[a:a + n]
        expected = (seg - seg.mean(axis=0)) / (seg.std(axis=0, ddof=0) + 1e-8)
        np.testing.assert_allclose(out[a:a + n], expected, rtol=1e-12, atol=1e-12)
    assert np.isfinite(out).all() and not out[:5, 7].any() and not out[5].any()
    np.testing.assert_allclose(out[6:46].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(out[6:46].std(axis=0), 1, atol=1e-8)
    # Normalising utterances one at a time gives the same values.
    for a, n in zip(starts, lengths):
        np.testing.assert_array_equal(features.normalize(x[a:a + n], "cmvn"), out[a:a + n])


def test_cms_definition(utterances):
    x, starts, lengths = utterances
    out = features.normalize(x, "cms", starts)
    for a, n in zip(starts, lengths):
        seg = x[a:a + n]
        np.testing.assert_allclose(out[a:a + n, :20], seg[:, :20] - seg[:, :20].mean(axis=0),
                                   rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(out[:, 20:], x[:, 20:])
    assert features.normalize(x, "none", starts) is x
    with pytest.raises(ValueError, match="Unknown normalization"):
        features.normalize(x, "mvn", starts)


@pytest.mark.parametrize("normalization", features.NORMALIZATIONS)
def test_training_inputs_normalize_each_utterance(normalization, utterances, tmp_path):
    x, starts, lengths = utterances
    (tmp_path / "cache").mkdir()
    (tmp_path / "results").mkdir()
    x.tofile(tmp_path / "cache/dev.bin")
    (tmp_path / "results/cache.json").write_text(json.dumps({"dev": {"frames": len(x)}}))
    with (tmp_path / "results/dev-frames.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "label", "start", "stop"))
        for i, (a, n) in enumerate(zip(starts, lengths)):
            writer.writerow((f"u{i}", "bonafide", a, a + n))
    feat, rows = inputs(tmp_path, "dev", normalization)
    expected = features.normalize(x, normalization, starts)
    assert [r["id"] for r in rows] == ["u0", "u1", "u2", "u3"]
    np.testing.assert_array_equal(feat[:, 0], 1)
    np.testing.assert_array_equal(feat[:, 1:61], expected)
    np.testing.assert_array_equal(feat[:, 61:121], expected ** 2)
    assert not feat[:, 121:].any()


def test_result_names_and_cli_choices_keep_archived_defaults():
    import la_full_grid

    assert result_name(512) == "k-512"
    assert result_name(512, 43) == "k-512-seed-43"
    # The CLI lists the choices without importing the feature code; keep them in step.
    assert la_full_grid.FEATURES == tuple(features.FEATURES)
    assert la_full_grid.NORMALIZATIONS == features.NORMALIZATIONS
    assert (la_full_grid.FEATURES[0], la_full_grid.NORMALIZATIONS[0]) == ("lfcc-spafe", "none")


@pytest.mark.parametrize("config", [{}, {"features": "lfcc-4k", "normalization": "cmvn"}])
def test_2021_scoring_follows_model_summary(config, tmp_path):
    from sklearn.mixture import GaussianMixture
    import la2021_score

    path = tmp_path / "LA_E_0000001.flac"
    rng = np.random.default_rng(3)
    signal = 0.2 * np.sin(2 * np.pi * 700 * np.arange(FS) / FS) + 0.05 * rng.standard_normal(FS)
    sf.write(path, signal, FS, subtype="PCM_16")
    name, mode = config.get("features", "lfcc-spafe"), config.get("normalization", "none")
    frames = features.normalize(features.extract(str(path), name), mode)
    models = [GaussianMixture(2, covariance_type="diag", random_state=i).fit(frames[i::2]) for i in (0, 1)]
    np.savez(tmp_path / "params.npz", **{
        f"{label}_{key}": getattr(model, attr) for label, model in zip(("bonafide", "spoof"), models)
        for key, attr in (("weights", "weights_"), ("means", "means_"), ("variances", "covariances_"))})
    (tmp_path / "summary.json").write_text(json.dumps({"k": 2, "seed": 42, **config}))
    la2021_score.load_models(None, tmp_path)
    assert la2021_score.CONFIG == {"features": name, "normalization": mode}
    trial, value = la2021_score.score(path)
    assert trial == path.stem
    assert value == pytest.approx(models[0].score(frames) - models[1].score(frames), abs=1e-10)
