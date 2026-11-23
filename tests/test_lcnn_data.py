"""LCNN feature caches, fixed-length batches and score files; no torch needed."""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from full_grid import normalization
from lcnn import data


def write_group(folder, name, utterances, columns):
    """Write utterances (list of (row values, frames)) in the cache layout; return its info."""
    folder.mkdir(parents=True, exist_ok=True)
    offset = 0
    with (folder / f"{name}.bin").open("wb") as out, (folder / f"{name}-index.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow((*columns, "start", "stop"))
        for values, frames in utterances:
            np.asarray(frames, dtype=np.float32).tofile(out)
            writer.writerow((*values, offset, offset + len(frames)))
            offset += len(frames)
    return {"data_file": f"{name}.bin", "index_file": f"{name}-index.csv", "dtype": "float32",
            "dim": 60, "trials": len(utterances), "frames": offset}


def synthetic(rng, lengths, scale=3.0):
    return [rng.normal(1, scale, (n, 60)).astype(np.float32) for n in lengths]


@pytest.fixture
def cache(tmp_path):
    rng = np.random.default_rng(5)
    frames = synthetic(rng, [7, 30, 12, 45, 3])
    rows = [((f"LA_T_{i}", "bonafide" if i < 2 else "spoof", "-" if i < 2 else "A01", "none"), x)
            for i, x in enumerate(frames)]
    groups = {"bonafide": write_group(tmp_path, "bonafide", rows[:2], ("id", "label", "attack", "codec")),
              "spoof": write_group(tmp_path, "spoof", rows[2:], ("id", "label", "attack", "codec"))}
    (tmp_path / "cache.json").write_text(json.dumps({"feature_set": "lfcc60-4k", "groups": groups}))
    return tmp_path, frames


def test_grouped_cache_reads_whole_utterances(cache):
    folder, frames = cache
    bona, spoof = data.open_group(folder, "bonafide"), data.open_group(folder, "spoof")
    assert bona.ids == ["LA_T_0", "LA_T_1"] and spoof.labels == ["spoof"] * 3
    assert list(spoof.lengths) == [12, 45, 3] and spoof.codecs == ["none"] * 3
    for group, expected in ((bona, frames[:2]), (spoof, frames[2:])):
        for i, x in enumerate(expected):
            np.testing.assert_array_equal(group.raw(i), x)
            # CMVN of the whole utterance in float64, exactly as the GMM route, then float32.
            out = group.normalized(i)
            assert out.dtype == np.float32
            np.testing.assert_array_equal(out, normalization.normalize(x, "cmvn").astype(np.float32))
    sub = spoof.subset([2, 0])
    assert sub.ids == ["LA_T_4", "LA_T_2"] and list(sub.lengths) == [3, 12]
    np.testing.assert_array_equal(sub.raw(0), frames[4])


def test_gmm_features_reexport_the_shared_normalization():
    pytest.importorskip("spafe")
    from full_grid import features

    assert features.normalize is normalization.normalize
    assert features.NORMALIZATIONS == normalization.NORMALIZATIONS


def test_flat_cache_and_rejections(tmp_path):
    rng = np.random.default_rng(1)
    info = write_group(tmp_path, "la2021", [((f"LA_E_{i}",), x) for i, x in
                                           enumerate(synthetic(rng, [4, 9]))], ("trial_id",))
    (tmp_path / "cache.json").write_text(json.dumps({"features": "lfcc-4k", **info}))
    group = data.open_group(tmp_path)
    assert group.ids == ["LA_E_0", "LA_E_1"] and group.labels is None
    with pytest.raises(ValueError, match="flat cache"):
        data.open_group(tmp_path, "dev")
    for change, message in (({"features": "lfcc-spafe"}, "are not lfcc-4k"),
                            ({"dtype": "float64"}, "expected float32"),
                            ({"frames": 14}, "bytes, expected 14 frames"),
                            ({"trials": 3}, "does not tile")):
        (tmp_path / "cache.json").write_text(json.dumps({"features": "lfcc-4k", **info, **change}))
        with pytest.raises(ValueError, match=message):
            data.open_group(tmp_path)


def test_protocol_checks(cache, tmp_path):
    folder, _ = cache
    rows = [["LA_0079", f"LA_T_{i}", "-", "-" if i < 2 else "A01", "bonafide" if i < 2 else "spoof"]
            for i in range(5)]
    assert data.check_2019(data.open_group(folder, "spoof"), rows, "spoof").ids == ["LA_T_2", "LA_T_3", "LA_T_4"]
    with pytest.raises(ValueError, match="protocol order"):
        data.check_2019(data.open_group(folder, "spoof"), rows[::-1], "spoof")
    rows[3][4] = "bonafide"
    with pytest.raises(ValueError):
        data.check_2019(data.open_group(folder, "spoof"), rows, "spoof")
    protocol = tmp_path / "protocol.txt"
    protocol.write_text("LA_0079 LA_T_0 - - bonafide\nLA_0079 LA_T_1 - A01 fake\n")
    with pytest.raises(ValueError, match="five-column"):
        data.read_protocol_2019(protocol)


def test_fit_length_repeats_short_and_crops_long():
    x = np.arange(5 * 60, dtype=np.float32).reshape(5, 60)
    tiled = data.fit_length(x, 12)
    np.testing.assert_array_equal(tiled, np.concatenate([x, x, x[:2]]))
    assert data.fit_length(x, 5) is x
    np.testing.assert_array_equal(data.fit_length(x, 3, 2), x[2:5])
    assert data.fit_length(x, 3) is x  # scoring keeps long utterances whole


def test_train_batches_are_reproducible_random_crops(cache):
    folder, _ = cache
    bona, spoof = data.open_group(folder, "bonafide"), data.open_group(folder, "spoof")
    frames = np.concatenate([np.asarray(g.raw(i)) for g in (bona, spoof) for i in range(len(g))])
    lengths = np.r_[bona.lengths, spoof.lengths]
    group = data.Group(frames, bona.ids + spoof.ids, np.r_[0, np.cumsum(lengths)[:-1]], lengths,
                       bona.labels + spoof.labels)
    targets = np.array([label == "bonafide" for label in group.labels])

    def epoch(seed, number, size=2):
        return list(data.train_batches(group, targets, 10, size, seed, number))

    first = epoch(42, 1)
    assert [x.shape for x, _ in first] == [(2, 10, 60), (2, 10, 60)]  # last single dropped
    for (x, y), (x2, y2) in zip(first, epoch(42, 1)):
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2)
    assert any(not np.array_equal(a[0], b[0]) for a, b in zip(first, epoch(42, 2)))
    # Every row is a crop of one normalised utterance (or that utterance repeated).
    seen = []
    for x, y in epoch(7, 3, size=5):
        for row, label in zip(x, y):
            matches = []
            for i in range(len(group)):
                u = group.normalized(i)
                options = ([data.fit_length(u, 10)] if len(u) < 10
                           else [u[a:a + 10] for a in range(len(u) - 9)])
                if any(np.array_equal(row, o) for o in options):
                    matches.append(i)
            assert len(matches) == 1 and label == targets[matches[0]]
            seen.append(matches[0])
    assert sorted(seen) == list(range(len(group)))


def test_eval_batches_cover_each_utterance_once_without_padding():
    lengths = [9, 30, 9, 60, 9, 31, 64]
    rng = np.random.default_rng(3)
    frames = synthetic(rng, lengths)
    group = data.Group(np.concatenate(frames), [f"u{i}" for i in range(7)],
                       np.r_[0, np.cumsum(lengths)[:-1]], np.array(lengths))
    assert [data.scoring_length(n, 20) for n in lengths] == [20, 32, 20, 64, 20, 32, 64]
    seen = []
    for indices, x in data.eval_batches(group, 20, max_frames=64):
        t = data.scoring_length(lengths[indices[0]], 20)
        assert x.shape == (len(indices), t, 60) and len(indices) * t <= 64
        for i, row in zip(indices, x):
            u = group.normalized(i)
            np.testing.assert_array_equal(row, data.fit_length(u, t))
            np.testing.assert_array_equal(row[:len(u)], u[:t])  # whole utterance, then repeated
        seen.extend(indices.tolist())
    assert sorted(seen) == list(range(7))


def test_eer_uses_the_official_convention():
    sys.path.insert(0, str(data.PACKAGE))
    from eval_metrics import compute_eer

    rng = np.random.default_rng(0)
    scores = np.r_[rng.normal(1, 1, 50), rng.normal(-1, 1, 400)]
    labels = np.array(["bonafide"] * 50 + ["spoof"] * 400)
    value, threshold = compute_eer(scores[:50], scores[50:])
    assert data.eer(scores, labels) == (100 * value, threshold)


def test_score_files_round_trip_for_the_metric_scripts(tmp_path):
    pd = pytest.importorskip("pandas")
    values = np.array([0.1, -3.25e-7, 12345.678901234567, 1 / 3])
    ids = [f"LA_D_{i}" for i in range(4)]
    data.write_dev_scores(tmp_path / "scores.txt", ids, values)
    frame = pd.read_csv(tmp_path / "scores.txt", sep=" ", names=["trial", "score"], float_precision="round_trip")
    assert list(frame.trial) == ids and (frame.score.to_numpy() == values).all()
    with pytest.raises(ValueError, match="181,566"):
        data.write_2021_scores(tmp_path / "x.txt.gz", ids, values)
    trials = [f"LA_E_{i}" for i in range(data.LA2021_TRIALS)]
    many = np.resize(values, data.LA2021_TRIALS)
    data.write_2021_scores(tmp_path / "la2021/scores.txt.gz", trials, many)
    with gzip.open(tmp_path / "la2021/scores.txt.gz", "rt") as stream:
        lines = stream.read().splitlines()
    assert lines[1] == f"LA_E_1 {-3.25e-7:.17g}" and len(lines) == data.LA2021_TRIALS
    assert [float(line.split()[1]) for line in lines[:4]] == list(values)
    assert not list((tmp_path / "la2021").glob("*.tmp"))


def test_metric_script_accepts_an_lcnn_run_outside_the_repository(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")  # imported by the official evaluation package
    import la2021_verify

    model = tmp_path / "run/results/lcnn-seed-42"
    model.mkdir(parents=True)
    summary = {"classifier": "lcnn", "seed": 42, "features": "lfcc-4k", "normalization": "cmvn", "k": None}
    (model / "summary.json").write_text(json.dumps(summary))
    folder = tmp_path / "run/la2021/lcnn-seed-42"
    assert la2021_verify.model_folder(folder) == model
    assert la2021_verify.relative(model) == "run/results/lcnn-seed-42"
    assert la2021_verify.relative(folder) == "run/la2021/lcnn-seed-42"
    assert la2021_verify.model_config(model) == {"classifier": "lcnn", "seed": 42,
                                                 "features": "lfcc-4k", "normalization": "cmvn"}
    # Archived GMM folders keep their names and recorded configuration.
    archived = la2021_verify.EXPERIMENTS / "la2021-lfcc-4k-cmvn/results/k-512"
    assert la2021_verify.relative(archived) == "la2021-lfcc-4k-cmvn/results/k-512"
    metrics = json.loads((la2021_verify.EXPERIMENTS / "la2021-lfcc-4k-cmvn/la2021/k-512/metrics.json").read_text())
    assert metrics == {**metrics, **la2021_verify.model_config(archived)}
    # The fixed Dev threshold is read from the LCNN Dev scores like a GMM one.
    rng = np.random.default_rng(2)
    rows = [("LA_0001", f"LA_D_{i}", "-", "-" if i < 20 else "A01", "bonafide" if i < 20 else "spoof")
            for i in range(200)]
    (model.parent / "dev.txt").write_text("".join(" ".join(r) + "\n" for r in rows))
    scores = np.r_[rng.normal(2, 1, 20), rng.normal(-2, 1, 180)]
    data.write_dev_scores(model / "scores.txt", [r[1] for r in rows], scores)
    threshold, rule = la2021_verify.dev_threshold(model)
    assert threshold == data.eer(scores, np.array([r[4] for r in rows]))[1]
    assert rule.startswith("2019 Dev threshold")
