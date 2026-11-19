"""Exercise the small-run CLI with generated FLACs in the official protocol layout."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/la_small_run.py"


def invoke(stage, data, run, *, success=True):
    result = subprocess.run(
        [sys.executable, str(CLI), stage, "--data-root", str(data), "--run-dir", str(run)],
        capture_output=True, text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result.stderr


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "LA"
    protocols = root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    rng = np.random.default_rng(10)
    for split, suffix, quota in (("train", "trn", 10), ("dev", "trl", 5)):
        folder = root / f"ASVspoof2019_LA_{split}/flac"
        folder.mkdir(parents=True)
        rows = []
        for group in range(7):
            label = "spoof" if group else "bonafide"
            attack = f"A{group:02}" if group else "-"
            for i in range((quota if group else 6 * quota) + 2):
                audio_id = f"LA_{split}_{group}_{i}"
                rows.append(f"{split}_spk{i % 3} {audio_id} - {attack} {label}")
                signal = rng.normal(0, 0.02, 8000)
                signal += 0.1 * np.sin(np.arange(8000) * (0.04 + group * 0.03))
                sf.write(folder / (audio_id + ".flac"), signal, 16000)
        (protocols / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt").write_text("\n".join(rows))
    return root


def test_small_run_stages(tmp_path, data):
    run = tmp_path / "run"
    invoke("prepare", data, run)
    for protocol in (data / "ASVspoof2019_LA_cm_protocols").glob("*.txt"):
        rows = protocol.read_text().splitlines()
        protocol.write_text("\n".join(reversed(rows)))
    second = tmp_path / "repeat"
    invoke("prepare", data, second)
    for split, per_attack in (("train", 10), ("dev", 5)):
        content = (run / f"prepare/{split}.txt").read_text()
        assert content == (second / f"prepare/{split}.txt").read_text()
        sampled = [line.split() for line in content.splitlines()]
        assert len({row[1] for row in sampled}) == 12 * per_attack
        counts = Counter(row[3] for row in sampled)
        assert counts == {"-": 6 * per_attack, **{f"A{i:02}": per_attack for i in range(1, 7)}}
        for attack in counts:
            speakers = Counter(row[0] for row in sampled if row[3] == attack)
            assert len(speakers) == 3 and max(speakers.values()) - min(speakers.values()) <= 1
    preview = json.loads((run / "prepare/feature-example.json").read_text())
    assert np.shape(preview["first_two_frames"]) == (2, 60)
    invoke("train", data, run)
    assert "already exists" in invoke("train", data, run, success=False)
    invoke("score", data, run)
    metrics = json.loads((run / "score/metrics.json").read_text())
    assert metrics["dev_trials"] == 60 and 0 <= metrics["eer_percent"] <= 100
    scores = dict(line.split() for line in (run / "score/scores.txt").read_text().splitlines())
    dev = [line.split() for line in (run / "prepare/dev.txt").read_text().splitlines()]
    assert list(scores) == [row[1] for row in dev]
    examples = json.loads((run / "score/score-examples.json").read_text())
    assert {item["label"] for item in examples} == {"bonafide", "spoof"}
    for item in examples:
        difference = item["bona_log_likelihood"] - item["spoof_log_likelihood"]
        assert difference == pytest.approx(float(scores[item["audio_id"]]))


def test_failed_prepare_can_retry(tmp_path, data):
    run = tmp_path / "run"
    protocol = next((data / "ASVspoof2019_LA_cm_protocols").glob("*dev*"))
    original = protocol.read_text()
    protocol.write_text(original.replace("dev_spk0", "train_spk0"))
    assert "speaker overlap" in invoke("prepare", data, run, success=False)
    assert not (run / "prepare").exists()
    protocol.write_text(original)
    invoke("prepare", data, run)
