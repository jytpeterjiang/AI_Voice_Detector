"""LCNN model, training, checkpoint resume and export; skipped when torch is not installed."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
from lcnn import data, train as trainer
from lcnn.model import LCNN, load_arrays, parameter_count, state_arrays
from test_lcnn_data import write_group

HYPER = dict(frames=32, batch_size=8, lr=1e-3, lr_step=1, lr_gamma=0.5, epochs=3, patience=10,
             select="dev", class_weight="balanced", dropout=0.7, eval_batch_frames=256, train_limit=None)


def test_official_structure_and_any_length():
    model = LCNN().eval()
    # Same layer sizes as the official LA LFCC-LCNN with 60-dimensional input.
    assert parameter_count(model) == 269729
    with torch.no_grad():
        for frames in (16, 37, 400):
            assert model(torch.randn(3, frames, 60)).shape == (3,)


def test_scores_do_not_depend_on_batch_neighbours():
    torch.manual_seed(0)
    model = LCNN().eval()
    x = torch.randn(4, 48, 60)
    with torch.no_grad():
        together = model(x)
        alone = torch.stack([model(x[i:i + 1])[0] for i in range(4)])
    torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-5)


def test_params_npz_round_trip(tmp_path):
    torch.manual_seed(1)
    model = LCNN().eval()
    np.savez(tmp_path / "params.npz", **state_arrays(model))
    with np.load(tmp_path / "params.npz", allow_pickle=False) as arrays:
        copy = load_arrays(LCNN(), arrays).eval()
    x = torch.randn(2, 64, 60)
    with torch.no_grad():
        assert torch.equal(model(x), copy(x))


def make_inputs(root):
    """Tiny 2019 layout: protocols plus a cache; bonafide frames are shifted so it is learnable."""
    rng = np.random.default_rng(0)
    protocols = root / "LA/ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    groups = {}
    rows = {"train": [], "dev": []}
    for split, n_bona, n_spoof in (("train", 6, 18), ("dev", 4, 12)):
        utterances = []
        for i in range(n_bona + n_spoof):
            label = "bonafide" if i < n_bona else "spoof"
            uid = f"LA_{split[0].upper()}_{i:04d}"
            rows[split].append(("LA_0001", uid, "-", "-" if label == "bonafide" else "A01", label))
            x = rng.normal(0, 1, (int(rng.integers(20, 70)), 60))
            x[:, :20] += np.sin(np.arange(len(x)) / (2 if label == "bonafide" else 6))[:, None]
            utterances.append(((uid, label, rows[split][-1][3], "none"), x))
        suffix = {"train": "trn", "dev": "trl"}[split]
        (protocols / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt").write_text(
            "".join(" ".join(r) + "\n" for r in rows[split]))
        columns = ("id", "label", "attack", "codec")
        if split == "train":
            groups["bonafide"] = write_group(root / "cache", "bonafide", utterances[:n_bona], columns)
            groups["spoof"] = write_group(root / "cache", "spoof", utterances[n_bona:], columns)
        else:
            groups["dev"] = write_group(root / "cache", "dev", utterances, columns)
    (root / "cache/cache.json").write_text(json.dumps({"features": "lfcc-4k", "groups": groups}))
    return trainer.Inputs(root / "LA", root / "cache", root / "cache")


class Interrupt(Exception):
    pass


def test_training_resume_export_and_rescoring(tmp_path):
    inputs = make_inputs(tmp_path)
    device = torch.device("cpu")
    straight = trainer.run(tmp_path / "straight", 42, inputs, HYPER, device)

    def stop_after_first_epoch(*args):
        if len(args) > 1 and str(args[1]).startswith("epoch 1 "):  # logged after the checkpoint
            raise Interrupt
    with pytest.raises(Interrupt):
        trainer.run(tmp_path / "resumed", 42, inputs, HYPER, device, log=stop_after_first_epoch)
    with pytest.raises(FileExistsError, match="--resume"):
        trainer.run(tmp_path / "resumed", 42, inputs, HYPER, device)
    with pytest.raises(ValueError, match="different configuration"):
        trainer.run(tmp_path / "resumed", 42, inputs, {**HYPER, "lr": 2e-3}, device, resume=True)
    resumed = trainer.run(tmp_path / "resumed", 42, inputs, HYPER, device, resume=True)

    with np.load(straight / "params.npz") as a, np.load(resumed / "params.npz") as b:
        assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
    summary = json.loads((straight / "summary.json").read_text())
    assert summary == {**json.loads((resumed / "summary.json").read_text()), "training_seconds": summary["training_seconds"],
                       "selected_row": summary["selected_row"]}
    assert (summary["classifier"], summary["features"], summary["normalization"]) == ("lcnn", "lfcc-4k", "cmvn")
    assert summary["epochs_run"] == 3 and summary["pos_weight"] == 3.0
    assert summary["params_sha256"] == data.sha256(straight / "params.npz")
    assert (straight.parent / "dev.txt").read_bytes() == (tmp_path / "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt").read_bytes()
    with (straight / "history.csv").open() as f:
        history = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in history] == [1, 2, 3]
    assert float(history[summary["selected_epoch"] - 1]["dev_eer_percent"]) == summary["selection_value"]

    # Dev scores of the exported model: written once by training, reproduced by load_model.
    saved = dict(line.split() for line in (straight / "scores.txt").read_text().splitlines())
    model, loaded = trainer.load_model(straight, device)
    again = trainer.score_group(model, inputs.dev, loaded["frames"], loaded["eval_batch_frames"], device)
    assert list(saved) == inputs.dev.ids
    np.testing.assert_array_equal(np.array([float(v) for v in saved.values()]), again)
    assert data.eer(again, inputs.dev.labels)[0] == summary["eer_percent"]
    # A finished seed is skipped instead of retrained.
    assert trainer.run(tmp_path / "straight", 42, inputs, HYPER, device) == straight


def test_device_choice():
    assert trainer.pick_device("cpu").type == "cpu"
    assert trainer.pick_device("auto").type in ("cuda", "mps", "cpu")
