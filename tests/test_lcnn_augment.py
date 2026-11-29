"""Training-only augmentation of the LCNN route and the codec copy of 2019 Train.

The batch and plan tests need neither torch nor ffmpeg; training tests are skipped without
torch, and the build tests without ffmpeg (or soundfile).
"""
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
import la_lcnn
from lcnn import codec, data
from test_lcnn_data import synthetic, write_group

try:
    import torch
    from lcnn import handback, train as trainer
except ImportError:
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="needs torch")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def plain_batches(group, targets, length, batch_size, seed, epoch):
    """data.train_batches before augmentation existed (commit 01c6459), verbatim."""
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(group))
    offsets = rng.random(len(group))
    for a in range(0, len(order), batch_size):
        chosen = order[a:a + batch_size]
        if len(chosen) < 2:
            break
        x = np.empty((len(chosen), length, data.DIM), dtype=np.float32)
        for row, i in enumerate(chosen):
            extra = max(int(group.lengths[i]) - length, 0)
            x[row] = data.fit_length(group.normalized(i), length, int(offsets[i] * (extra + 1)))
        yield x, targets[chosen].astype(np.float32)


def exploration_batches(group, copy, targets, x, seed, epoch, length, batch_size):
    """The augmented batches of the exploration trainer the recipe was selected with, restated."""
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(group))
    offsets = rng.random(len(group))
    use_codec = np.random.default_rng([seed, epoch, 1]).random(len(group)) < x["codec_aug_p"]
    mask_rng = np.random.default_rng([seed, epoch, 2])
    for a in range(0, len(order), batch_size):
        chosen = order[a:a + batch_size]
        if len(chosen) < 2:
            break
        out = np.empty((len(chosen), length, data.DIM), dtype=np.float32)
        for row, i in enumerate(chosen):
            source = copy if use_codec[i] else group
            extra = max(int(group.lengths[i]) - length, 0)
            out[row] = data.fit_length(source.normalized(i), length, int(offsets[i] * (extra + 1)))
            for _ in range(x["time_masks"]):
                w = int(mask_rng.integers(0, x["time_mask_max"] + 1))
                t0 = int(mask_rng.integers(0, length - w + 1))
                out[row, t0:t0 + w] = 0.0
            for _ in range(x["ceps_masks"]):
                w = int(mask_rng.integers(0, x["ceps_mask_max"] + 1))
                c0 = int(mask_rng.integers(0, 20 - w + 1))
                for block in (0, 20, 40):
                    out[row, :, block + c0:block + c0 + w] = 0.0
        yield out, targets[chosen].astype(np.float32)


def groups(n=23, seed=3):
    """An in-memory Train-like group and a codec copy with the same frame counts."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(5, 60, n)
    original = synthetic(rng, lengths)
    copy = [x + rng.normal(0, 0.5, x.shape).astype(np.float32) for x in original]

    def group(frames):
        x = np.concatenate(frames)
        return data.Group(x, [f"LA_T_{i}" for i in range(n)], np.r_[0, np.cumsum(lengths)[:-1]], lengths,
                          ["bonafide" if i < 5 else "spoof" for i in range(n)])
    return group(original), group(copy), np.arange(n) < 5


def batches(*args, **kwargs):
    return [(x.copy(), y) for x, y in data.train_batches(*args, **kwargs)]


def same(a, b):
    return len(a) == len(b) and all(np.array_equal(x, u) and np.array_equal(y, v) for (x, y), (u, v) in zip(a, b))


RECIPE_16 = dict(codec_aug_p=0.5, time_masks=2, time_mask_max=5, ceps_masks=2, ceps_mask_max=3)


def test_augmentation_off_gives_the_plain_batches():
    group, copy, targets = groups()
    expected = list(plain_batches(group, targets, 16, 4, 42, 3))
    assert same(batches(group, targets, 16, 4, 42, 3), expected)
    assert same(batches(group, targets, 16, 4, 42, 3, None, dict(data.AUGMENT_OFF)), expected)
    assert same(batches(group, targets, 16, 4, 42, 3, copy, {}), expected)  # a copy alone changes nothing


@pytest.mark.parametrize("augment", [RECIPE_16, {**RECIPE_16, "codec_aug_p": 0.0},
                                     {**data.AUGMENT_OFF, "codec_aug_p": 0.5},
                                     {**RECIPE_16, "codec_aug_p": 1.0, "ceps_masks": 0, "ceps_mask_max": 0}])
def test_augmented_batches_equal_the_exploration_trainer(augment):
    group, copy, targets = groups()
    for epoch in (1, 2):
        expected = list(exploration_batches(group, copy, targets, {**data.AUGMENT_OFF, **augment}, 7, epoch, 16, 4))
        assert same(batches(group, targets, 16, 4, 7, epoch, copy, augment), expected)


def test_codec_choice_and_masks_leave_order_crops_and_targets_alone():
    group, copy, targets = groups()
    plain = list(plain_batches(group, targets, 16, 4, 5, 1))
    # p = 1: every example is the codec copy with the crop of the original.
    assert same(batches(group, targets, 16, 4, 5, 1, copy, {"codec_aug_p": 1.0}),
                list(plain_batches(copy, targets, 16, 4, 5, 1)))
    # p = 0.5: rows come from either group, as drawn from the generator (seed, epoch, 1).
    mixed = batches(group, targets, 16, 4, 5, 1, copy, {"codec_aug_p": 0.5})
    from_copy = list(plain_batches(copy, targets, 16, 4, 5, 1))
    rows = [(m[0][r], p[0][r], c[0][r]) for m, p, c in zip(mixed, plain, from_copy) for r in range(len(m[0]))]
    picked = [np.array_equal(m, c) for m, p, c in rows]
    assert all(np.array_equal(m, c) or np.array_equal(m, p) for m, p, c in rows)
    assert 0 < sum(picked) < len(picked)
    # Masks only zero whole frames and the same cepstra in the static, delta and delta-delta blocks.
    masked = batches(group, targets, 16, 4, 5, 1, None, {**RECIPE_16, "codec_aug_p": 0.0})
    for (x, y), (p, t) in zip(masked, plain):
        assert np.array_equal(y, t)
        for row, ref in zip(x, p):
            changed = row != ref
            assert (row[changed] == 0).all()
            zero_frames = (row == 0).all(axis=1) & (ref != 0).any(axis=1)
            assert zero_frames.sum() <= 2 * 5
            rest = row[~zero_frames]
            cols = (rest == 0).all(axis=0) & (ref[~zero_frames] != 0).any(axis=0)
            assert np.array_equal(cols[:20], cols[20:40]) and np.array_equal(cols[:20], cols[40:])
            assert cols[:20].sum() <= 2 * 3


def test_augment_settings_are_checked():
    assert data.augment_settings(None) == data.AUGMENT_OFF == la_lcnn.AUGMENT
    assert data.augment_settings(la_lcnn.CODEC_MASK, 400) == la_lcnn.CODEC_MASK
    for bad, message in (({"codec_aug_p": 1.5}, r"\[0, 1\]"), ({"time_masks": -1}, ">= 0"),
                         ({"time_mask_max": 3}, "needs --time-masks"),
                         ({"ceps_masks": 1, "ceps_mask_max": 21}, r"\[1, 20\]"),
                         ({"time_masks": 1, "time_mask_max": 17}, r"\[1, 16\]"),
                         ({"ceps_masks": 2}, r"\[1, 20\]"), ({"freq_masks": 1}, "Unknown")):
        with pytest.raises(ValueError, match=message):
            data.augment_settings(bad, 16)
    group, copy, targets = groups()
    with pytest.raises(ValueError, match="codec copy"):
        batches(group, targets, 16, 4, 1, 1, None, {"codec_aug_p": 0.5})
    short = data.Group(copy.x, copy.ids, copy.starts, copy.lengths - 1, copy.labels)
    with pytest.raises(ValueError, match="frame counts"):
        batches(group, targets, 16, 4, 1, 1, short, {"codec_aug_p": 0.5})


def protocol_rows(counts):
    """{group: [(id, label, attack)]} with counts {(label, attack): n}."""
    rows = {"bonafide": [], "spoof": []}
    n = 0
    for (label, attack), k in counts.items():
        for _ in range(k):
            rows[label].append((f"LA_T_{1000000 + 7919 * n % 999983}", label, attack))
            n += 1
    return rows


def test_codec_plan_is_balanced_fixed_and_per_stratum():
    counts = {("bonafide", "-"): 13, ("spoof", "A01"): 9, ("spoof", "A02"): 22}
    rows = protocol_rows(counts)
    plan = codec.assign(rows)
    assert plan == codec.assign(rows) and len(plan) == sum(counts.values())
    totals = [list(plan.values()).count(c) for c in codec.CODECS]
    assert max(totals) - min(totals) <= 1
    for (label, attack), k in counts.items():
        stratum = [plan[i] for i, lab, att in rows[label] if att == attack]
        per = [stratum.count(c) for c in codec.CODECS]
        assert max(per) - min(per) <= 1 and sum(per) == k
    # The exploration builder's algorithm: one generator, sorted strata, one running counter.
    rng, counter, expected = np.random.default_rng(2019), 0, {}
    for key in sorted(counts):
        members = [i for i, lab, att in rows[key[0]] if att == key[1]]
        for j in rng.permutation(len(members)):
            expected[members[j]] = ("alaw", "ulaw", "g722", "opus")[counter % 4]
            counter += 1
    assert plan == expected


def test_codec_commands_and_length_fix():
    for name in codec.CODECS:
        encode, decode = codec.commands(name, "C:\\tools\\ffmpeg.exe")
        assert encode[0] == decode[0] == "C:\\tools\\ffmpeg.exe" and all(isinstance(a, str) for a in encode + decode)
        assert decode[decode.index("-i") - 1] == codec.DECODERS[name]  # decoder named before the input
        assert encode[-1] == decode[-1] == "pipe:1"
    assert "+bitexact" in codec.commands("opus")[0]
    y = np.arange(1, 8, dtype="<i2")
    assert codec.fit_samples(y, 5).tolist() == [1, 2, 3, 4, 5]
    assert codec.fit_samples(y, 9).tolist() == [1, 2, 3, 4, 5, 6, 7, 0, 0]


def write_la(root, counts, seconds=(0.6, 1.3), seed=0):
    """Tiny 2019 LA layout with Train protocol and speech-like 16 kHz FLACs; returns the rows."""
    import soundfile

    rng = np.random.default_rng(seed)
    rows = protocol_rows(counts)
    protocols, flac = root / "ASVspoof2019_LA_cm_protocols", root / "ASVspoof2019_LA_train/flac"
    protocols.mkdir(parents=True)
    flac.mkdir(parents=True)
    lines = []
    for group in ("spoof", "bonafide"):  # interleaved classes, as in the real protocol
        for uid, label, attack in rows[group]:
            lines.append(f"LA_0079 {uid} - {attack} {label}\n")
            n = int(rng.uniform(*seconds) * 16000)
            t = np.arange(n) / 16000
            x = 0.3 * np.sin(2 * np.pi * rng.uniform(100, 300) * t) * (1 + np.sin(2 * np.pi * 3 * t))
            x += rng.normal(0, 0.02, n)
            soundfile.write(flac / f"{uid}.flac", (x * 20000).astype(np.int16), 16000, subtype="PCM_16")
    (protocols / "ASVspoof2019.LA.cm.train.trn.txt").write_text("".join(lines), encoding="utf-8", newline="\n")
    return rows


@needs_ffmpeg
def test_roundtrip_keeps_the_sample_count():
    pytest.importorskip("soundfile")
    x = (8000 * np.sin(np.arange(12345) / 7)).astype("<i2").tobytes()
    for name in codec.CODECS:
        pcm, decoded = codec.roundtrip(x, name)
        assert len(pcm) == len(x) and abs(decoded - 12345) < 400 and pcm != x


@needs_ffmpeg
def test_prepare_codec_writes_a_checked_reproducible_cache(tmp_path):
    pytest.importorskip("soundfile")
    pytest.importorskip("spafe")
    rows = write_la(tmp_path / "LA", {("bonafide", "-"): 5, ("spoof", "A01"): 4, ("spoof", "A02"): 3})
    meta = codec.prepare(tmp_path / "LA", tmp_path / "copy", workers=2)
    with pytest.raises(FileExistsError):
        codec.prepare(tmp_path / "LA", tmp_path / "copy", workers=2)
    plan = codec.assign(rows)
    for group in codec.GROUPS:
        g = data.open_group(tmp_path / "copy", group)
        assert g.ids == [r[0] for r in rows[group]] and g.codecs == [plan[i] for i in g.ids]
    copy = meta["codec_copy"]
    assert sum(copy["codec_counts"].values()) == 12 and copy["ffmpeg"]["version"].startswith("ffmpeg version")
    text = (tmp_path / "copy/cache.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in text and str(Path.home()) not in text and "\r" not in text
    manifest = gzip.decompress((tmp_path / "copy/manifest.csv.gz").read_bytes()).decode("utf-8").splitlines()
    assert manifest[0] == ",".join(codec.MANIFEST) and len(manifest) == 13

    report = codec.check(tmp_path / "copy", tmp_path / "LA", count=20)
    assert report["ok"] and all(e["bitwise_equal"] for g in report["groups"].values()
                                for e in g["fresh_samples"].values())
    # A second build gives the same bytes; the fingerprint compares builds per codec.
    codec.prepare(tmp_path / "LA", tmp_path / "again", workers=1)
    for name in ("bonafide.bin", "spoof.bin", "bonafide-index.csv", "spoof-index.csv", "manifest.csv.gz"):
        assert (tmp_path / "copy" / name).read_bytes() == (tmp_path / "again" / name).read_bytes()
    reference = {"groups": codec.fingerprint(tmp_path / "copy")}
    report = codec.check(tmp_path / "again", tmp_path / "LA", count=0, reference=reference)
    assert report["ok"] and all(all(r["features_equal"].values()) and r["index_equal"]
                                for r in report["reference"].values())
    # A changed codec column or a changed feature is found.
    index = tmp_path / "again/spoof-index.csv"
    lines = index.read_text(encoding="utf-8").splitlines(keepends=True)
    first = lines[1].split(",")
    first[3] = next(c for c in codec.CODECS if c != first[3])
    index.write_text("".join([lines[0], ",".join(first), *lines[2:]]), encoding="utf-8", newline="\n")
    report = codec.check(tmp_path / "again", tmp_path / "LA", count=0, reference=reference)
    assert not report["ok"] and report["groups"]["spoof"]["problems"] == ["codec column differs from the plan"]
    data_file = tmp_path / "copy/bonafide.bin"
    raw = bytearray(data_file.read_bytes())
    raw[0] ^= 1
    data_file.write_bytes(bytes(raw))
    report = codec.check(tmp_path / "copy", tmp_path / "LA", count=0, reference=reference)
    assert report["ok"] and report["reference"]["bonafide"]["index_equal"]
    assert not all(report["reference"]["bonafide"]["features_equal"].values())


def codec_copy_of(inputs_root, shift=0.3, lengths_delta=0, codec_name="alaw"):
    """A codec copy cache of the make_inputs Train groups: same ids, frame counts and labels."""
    source = inputs_root / "cache"
    groups_info = {}
    for group in data.LABELS:
        g = data.open_group(source, group)
        utterances = []
        for i in range(len(g)):
            x = np.asarray(g.raw(i)) + shift
            if lengths_delta and i == 0:
                x = x[:-lengths_delta]
            utterances.append(((g.ids[i], g.labels[i], "-" if g.labels[i] == "bonafide" else "A01", codec_name), x))
        groups_info[group] = write_group(inputs_root / "copy", group, utterances, ("id", "label", "attack", "codec"))
    (inputs_root / "copy/cache.json").write_text(json.dumps({"features": "lfcc-4k", "groups": groups_info}))
    return inputs_root / "copy"


@needs_torch
def test_augmented_training_resumes_records_and_scores(tmp_path):
    from test_lcnn_model import HYPER, Interrupt, make_inputs

    plain_inputs = make_inputs(tmp_path / "in")
    copy = codec_copy_of(tmp_path / "in")
    la = tmp_path / "in/LA"
    inputs = trainer.Inputs(la, tmp_path / "in/cache", tmp_path / "in/cache", codec_aug_cache=copy)
    assert inputs.caches["codec_aug"] == data.sha256(copy / "cache.json")
    augment = {**la_lcnn.CODEC_MASK, "time_mask_max": 8}
    device = torch.device("cpu")
    quiet = lambda *a: None  # noqa: E731

    straight = trainer.run(tmp_path / "straight", 42, inputs, HYPER, device, log=quiet, augment=augment)

    def stop_after_first_epoch(*args):
        if len(args) > 1 and str(args[1]).startswith("epoch 1 "):
            raise Interrupt
    with pytest.raises(Interrupt):
        trainer.run(tmp_path / "resumed", 42, inputs, HYPER, device, log=stop_after_first_epoch, augment=augment)
    with pytest.raises(ValueError, match="different configuration"):
        trainer.run(tmp_path / "resumed", 42, inputs, HYPER, device, resume=True, log=quiet,
                    augment={**augment, "time_masks": 1})
    resumed = trainer.run(tmp_path / "resumed", 42, inputs, HYPER, device, resume=True, log=quiet, augment=augment)
    with np.load(straight / "params.npz") as a, np.load(resumed / "params.npz") as b:
        assert all(np.array_equal(a[k], b[k]) for k in a.files)

    # A finished seed is skipped only for the same augmentation.
    assert trainer.run(tmp_path / "straight", 42, inputs, HYPER, device, log=quiet, augment=augment) == straight
    with pytest.raises(ValueError, match="another --run-dir"):
        trainer.run(tmp_path / "straight", 42, inputs, HYPER, device, log=quiet, augment={**augment, "time_masks": 1})

    summary = json.loads((straight / "summary.json").read_text(encoding="utf-8"))
    assert summary["augment"] == {**augment, "codec_copies": {"alaw": 24}}
    assert summary["caches"]["codec_aug"] == inputs.caches["codec_aug"]
    plain = trainer.run(tmp_path / "plain", 42, plain_inputs, HYPER, device, log=quiet)
    plain_summary = json.loads((plain / "summary.json").read_text(encoding="utf-8"))
    assert "augment" not in plain_summary and "codec_aug" not in plain_summary["caches"]
    with np.load(straight / "params.npz") as a, np.load(plain / "params.npz") as b:
        assert not all(np.array_equal(a[k], b[k]) for k in a.files)
    with pytest.raises(ValueError, match="another --run-dir"):
        trainer.run(tmp_path / "plain", 42, inputs, HYPER, device, log=quiet, augment=augment)
    with pytest.raises(ValueError, match="another --run-dir"):
        trainer.run(tmp_path / "straight", 42, plain_inputs, HYPER, device, log=quiet)
    # A codec copy without codec_aug_p, or codec_aug_p without a copy, is refused.
    with pytest.raises(ValueError, match="exactly when"):
        trainer.run(tmp_path / "x", 42, inputs, HYPER, device, log=quiet)
    with pytest.raises(ValueError, match="exactly when"):
        trainer.run(tmp_path / "x", 42, plain_inputs, HYPER, device, log=quiet, augment=augment)

    # Scoring (la_lcnn.py score and the seed handback) sees an ordinary model.
    model, loaded = trainer.load_model(straight, device)
    scores = trainer.score_group(model, inputs.dev, loaded["frames"], loaded["eval_batch_frames"], device)
    saved = [float(line.split()[1]) for line in (straight / "scores.txt").read_text(encoding="utf-8").splitlines()]
    np.testing.assert_array_equal(scores, saved)


@needs_torch
def test_codec_copy_must_match_train(tmp_path):
    from test_lcnn_model import make_inputs

    make_inputs(tmp_path / "in")
    la, cache = tmp_path / "in/LA", tmp_path / "in/cache"
    with pytest.raises(ValueError, match="frame counts"):
        trainer.Inputs(la, cache, cache, codec_aug_cache=codec_copy_of(tmp_path / "in", lengths_delta=1))
    shutil.rmtree(tmp_path / "in/copy")
    with pytest.raises(ValueError, match="without a codec"):
        trainer.Inputs(la, cache, cache, codec_aug_cache=codec_copy_of(tmp_path / "in", codec_name="none"))


@needs_torch
def test_handback_refuses_a_model_in_the_wrong_set(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "la2021_verify", object())  # never reached
    run = tmp_path / "run"
    folder = run / "results/lcnn-seed-5"
    folder.mkdir(parents=True)
    for summary, wrong in (({"seed": 5}, handback.AUGMENTED_SET), ({"seed": 5, "augment": {}}, handback.SET)):
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8", newline="\n")
        with pytest.raises(ValueError, match="does not belong"):
            handback.collect(run, 5, tmp_path / "keys", True, log=lambda *a: None, set_name=wrong)
    assert not (run / "handback").exists()


@needs_torch
@pytest.mark.parametrize("extra, message", [
    (["--codec-aug-p", "0.5"], "go together"),
    (["--codec-aug-cache", "copy"], "go together"),
    (["--time-masks", "2"], r"--time-mask-max must lie in \[1, 400\]"),
    (["--ceps-mask-max", "3"], "needs --ceps-masks"),
])
def test_cli_rejects_inconsistent_augmentation(tmp_path, extra, message):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/la_lcnn.py"), "train", "--data-root", str(tmp_path),
         "--train-cache", str(tmp_path), "--run-dir", str(tmp_path / "run"), "--select", "dev", "--device", "cpu",
         *extra], capture_output=True, encoding="utf-8", errors="replace")
    assert result.returncode == 2 and message.replace("\\", "") in result.stderr.replace("\\", "")
    assert not (tmp_path / "run").exists()
