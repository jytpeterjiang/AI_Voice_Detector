"""Exercise the standalone command, split validation and run artifact isolation."""
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import h5py
import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/gmm_smoke.py"
spec = importlib.util.spec_from_file_location("smoke_pipeline", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def invoke(output, *arguments):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run([sys.executable, str(SCRIPT), "--output", str(output),
                           "--train-per-class", "2", "--dev-per-class", "2", *arguments],
                          cwd=output.parent, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("features,mode", [("lfcc", "synthetic"), ("cqcc", "synthetic"),
                                          ("lfcc", "data-root")])
def test_cli_training_and_artifacts(features, mode, tmp_path):
    output = tmp_path / "run"
    if mode == "data-root":
        # Generated fixture exercises real-data path handling, not real ASVspoof performance.
        root = tmp_path / "data with spaces"
        smoke.synthetic_data(root, 4, 4, 7)
        args = ["--data-root", str(root)]
    else:
        args = ["--synthetic"]
    result = invoke(output, "--features", features, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest) == 8
    train_ids = {row["id"] for row in manifest if row["split"] == "train"}
    dev_ids = {row["id"] for row in manifest if row["split"] == "dev"}
    assert train_ids.isdisjoint(dev_ids)
    assert {row.split()[0] for row in (output / "scores.txt").read_text().splitlines()} == dev_ids
    metrics = json.loads((output / "metrics.json").read_text())
    assert 0 <= metrics["eer_fraction"] <= 1 and metrics["scored"] == 4
    assert metrics["eer_percent"] == metrics["eer_fraction"] * 100
    config = json.loads((output / "config.json").read_text())
    assert config["init_only"] is False and config["features"] == features
    assert config["mode"] == ("synthetic" if mode == "synthetic" else "asvspoof2019-la")
    models = pickle.loads((output / "model.pkl").read_bytes())
    for label, key in [("bonafide", "bona"), ("spoof", "spoof")]:
        # The saved model must be the final EM checkpoint, never init_partial.
        checkpoints = sorted(output.glob(f"training.pkl_{label}_[0-9]_partial.pkl"))
        assert checkpoints
        final = pickle.loads(checkpoints[-1].read_bytes())
        for actual, expected in zip(models[key], final):
            np.testing.assert_array_equal(actual, expected)
    cache_name = "lfcc.h5" if features == "lfcc" else "cqcc-la-df-v3.h5"
    with h5py.File(output / cache_name) as cache:
        datasets = []
        cache.visititems(lambda name, obj: datasets.append(name) if isinstance(obj, h5py.Dataset) else None)
        assert len(datasets) == 4  # Only train audio; dev features are streamed.
        assert all(any(name.endswith(utterance + ".flac") for utterance in train_ids) for name in datasets)
    before = (output / "model.pkl").read_bytes()
    repeated = invoke(output, "--features", features, *args)
    assert repeated.returncode != 0
    assert (output / "model.pkl").read_bytes() == before
    assert json.loads((output / "status.json").read_text())["status"] == "complete"


def test_sampling_and_protocol_validation(tmp_path):
    rows = [dict(id=f"{label}_{i}", label=label, speaker="s")
            for label in smoke.LABELS for i in range(10)]
    selected = smoke.select_rows(rows, 3, 42)
    assert selected == smoke.select_rows(list(reversed(rows)), 3, 42)
    assert selected != smoke.select_rows(rows, 3, 43)
    assert [row["label"] for row in selected].count("bonafide") == 3
    with pytest.raises(ValueError, match="found"):
        smoke.select_rows(rows, 11, 42)
    protocol = tmp_path / "bad.txt"
    for content in ["s id - - unknown", "s ../escape - - spoof", "s id - - spoof\ns id - - bonafide"]:
        protocol.write_text(content)
        with pytest.raises(ValueError):
            smoke.read_protocol(protocol)


@pytest.mark.parametrize("problem", ["speaker_overlap", "low_sample_rate", "duplicate_audio"])
def test_invalid_dataset_fails_without_success_metrics(problem, tmp_path):
    root, output = tmp_path / "data", tmp_path / "run"
    smoke.synthetic_data(root, 2, 2, 42)
    if problem == "speaker_overlap":
        protocol = root / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
        protocol.write_text(protocol.read_text().replace("toy_dev_speaker", "toy_train_speaker"))
    elif problem == "low_sample_rate":
        path = next((root / "ASVspoof2019_LA_train/flac").glob("*.flac"))
        sf.write(path, np.zeros(8000), 8000)
    else:
        train = next((root / "ASVspoof2019_LA_train/flac").glob("*.flac"))
        dev = next((root / "ASVspoof2019_LA_dev/flac").glob("*.flac"))
        dev.write_bytes(train.read_bytes())
    result = invoke(output, "--data-root", str(root))
    assert result.returncode != 0
    assert json.loads((output / "status.json").read_text())["status"] == "failed"
    assert not (output / "metrics.json").exists()
    assert not (output / "model.pkl").exists()
