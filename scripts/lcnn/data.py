"""Feature caches, protocols, fixed-length batches and score files for the LCNN route.

Numpy only, so the same code runs in the GMM environment and in a torch environment.

A cache directory holds float32 frames x 60 LFCC matrices of whole utterances, concatenated
in protocol order, before any normalisation. cache.json describes them either per group
(2019: {"groups": {"bonafide": info, "spoof": info, "dev": info}}) or flat (2021: info).
info has data_file, index_file, dtype, dim, trials and frames; the index CSV has
id (2019) or trial_id (2021) plus start and stop rows. `la_lcnn.py prepare` writes this
layout from the original audio; caches in the same layout built elsewhere are accepted
after `la_lcnn.py check-cache` has compared them with freshly extracted features.
"""

import csv
import gzip
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from full_grid.normalization import normalize

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "ASVspoof_2021/ASVspoof 2021 Baseline CM & Evaluation Package/eval-package"

FEATURES = "lfcc-4k"  # full_grid/features.py name of the GMM front end compared against
FEATURE_ALIASES = {"lfcc-4k", "lfcc60-4k"}  # lfcc60-4k: name used by caches built outside the repo
NORMALIZATION = "cmvn"
DIM = 60
TRAIN_COUNTS = {"bonafide": 2580, "spoof": 22800}
DEV_COUNTS = {"bonafide": 2548, "spoof": 22296}
LA2021_TRIALS = 181566
LABELS = ("bonafide", "spoof")


@dataclass
class Group:
    """One cached group: x is a read-only memmap, utterance i is x[starts[i]:starts[i]+lengths[i]]."""

    x: np.ndarray
    ids: list
    starts: np.ndarray
    lengths: np.ndarray
    labels: list | None = None
    codecs: list | None = None

    def __len__(self):
        return len(self.ids)

    def raw(self, i):
        a = int(self.starts[i])
        return self.x[a:a + int(self.lengths[i])]

    def normalized(self, i):
        """CMVN of the whole utterance in float64 (as the GMM route), returned as float32."""
        return normalize(self.raw(i), NORMALIZATION).astype(np.float32)

    def subset(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        pick = (lambda values: None if values is None else [values[i] for i in indices])
        return Group(self.x, pick(self.ids), self.starts[indices], self.lengths[indices],
                     pick(self.labels), pick(self.codecs))


def cache_info(cache_dir, group=None):
    meta = json.loads((Path(cache_dir) / "cache.json").read_text(encoding="utf-8"))
    name = meta.get("features", meta.get("feature_set"))
    if name not in FEATURE_ALIASES:
        raise ValueError(f"{cache_dir}: features {name!r} are not {FEATURES}")
    if "groups" in meta:
        if group is None:
            raise ValueError(f"{cache_dir}: name one of the groups {sorted(meta['groups'])}")
        return meta["groups"][group]
    if group is not None:
        raise ValueError(f"{cache_dir}: flat cache has no group {group!r}")
    return meta


def open_group(cache_dir, group=None):
    info = cache_info(cache_dir, group)
    if info["dtype"] != "float32" or info["dim"] != DIM:
        raise ValueError(f"{cache_dir}: expected float32 x {DIM}, got {info['dtype']} x {info['dim']}")
    path = Path(cache_dir) / info["data_file"]
    if path.stat().st_size != info["frames"] * DIM * 4:
        raise ValueError(f"{path}: {path.stat().st_size} bytes, expected {info['frames']} frames")
    x = np.memmap(path, mode="r", dtype=np.float32, shape=(info["frames"], DIM))
    with open(Path(cache_dir) / info["index_file"], encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    key = "id" if "id" in rows[0] else "trial_id"
    starts = np.array([int(r["start"]) for r in rows], dtype=np.int64)
    stops = np.array([int(r["stop"]) for r in rows], dtype=np.int64)
    if (len(rows) != info["trials"] or starts[0] != 0 or (starts[1:] != stops[:-1]).any()
            or (stops <= starts).any() or stops[-1] != info["frames"]):
        raise ValueError(f"{cache_dir}: index does not tile the {info['frames']} cached frames")
    labels = [r["label"] for r in rows] if "label" in rows[0] else None
    codecs = [r["codec"] for r in rows] if "codec" in rows[0] else None
    return Group(x, [r[key] for r in rows], starts, stops - starts, labels, codecs)


def read_protocol_2019(path):
    """(speaker, id, -, attack, label) rows of an official 2019 LA CM protocol."""
    rows = [line.split() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(len(r) != 5 or r[4] not in LABELS for r in rows):
        raise ValueError(f"{path}: not a five-column CM protocol")
    return rows


def protocol_2019(data_root, split):
    suffix = {"train": "trn", "dev": "trl"}[split]
    return Path(data_root) / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt"


def read_trials_2021(keys):
    """Rows of LA/CM/trial_metadata.txt as dicts, in protocol order."""
    names = ("speaker", "trial_id", "codec", "transmission", "attack", "label", "trim", "subset")
    lines = (Path(keys) / "LA/CM/trial_metadata.txt").read_text(encoding="utf-8").splitlines()
    rows = [dict(zip(names, line.split())) for line in lines if line.strip()]
    if len(rows) != LA2021_TRIALS or any(len(r) != len(names) for r in rows):
        raise ValueError("Unexpected 2021 LA trial metadata")
    return rows


def check_2019(group, rows, label=None):
    """Cached ids and labels equal the protocol (optionally one label) in protocol order."""
    rows = [r for r in rows if label is None or r[4] == label]
    if group.ids != [r[1] for r in rows]:
        raise ValueError("Cached ids differ from the 2019 protocol order")
    if group.labels is not None and group.labels != [r[4] for r in rows]:
        raise ValueError("Cached labels differ from the 2019 protocol")
    return group if group.labels is not None else Group(
        group.x, group.ids, group.starts, group.lengths, [r[4] for r in rows], group.codecs)


def check_2021(group, rows):
    if group.ids != [r["trial_id"] for r in rows]:
        raise ValueError("Cached 2021 ids differ from LA/CM/trial_metadata.txt order")
    return Group(group.x, group.ids, group.starts, group.lengths, [r["label"] for r in rows],
                 [r["codec"] for r in rows])


def fit_length(x, length, offset=None):
    """Repeat an utterance shorter than length up to length frames.

    A longer utterance is cropped to length frames from offset, or kept whole when offset
    is None (scoring).
    """
    n = len(x)
    if n < length:
        return x[np.arange(length) % n]
    if offset is None:
        return x
    return x[offset:offset + length]


CEPSTRA = 20  # static cepstra; columns c, 20 + c and 40 + c hold one coefficient and its deltas
AUGMENT_OFF = {"codec_aug_p": 0.0, "time_masks": 0, "time_mask_max": 0, "ceps_masks": 0,
               "ceps_mask_max": 0}


def augment_settings(augment=None, length=None):
    """AUGMENT_OFF updated with augment, checked; length is the training length in frames."""
    unknown = set(augment or {}) - set(AUGMENT_OFF)
    if unknown:
        raise ValueError(f"Unknown augmentation settings {sorted(unknown)}")
    a = {**AUGMENT_OFF, **(augment or {})}
    a["codec_aug_p"] = float(a["codec_aug_p"])
    if not 0.0 <= a["codec_aug_p"] <= 1.0:
        raise ValueError("--codec-aug-p must lie in [0, 1]")
    for count, widest, limit in (("time_masks", "time_mask_max", length),
                                 ("ceps_masks", "ceps_mask_max", CEPSTRA)):
        a[count], a[widest] = int(a[count]), int(a[widest])
        flag = "--" + widest.replace("_", "-")
        if a[count] < 0:
            raise ValueError(f"--{count.replace('_', '-')} must be >= 0")
        if a[count] == 0 and a[widest] != 0:
            raise ValueError(f"{flag} needs --{count.replace('_', '-')} > 0")
        if a[count] > 0 and not 1 <= a[widest] <= (limit or a[widest]):
            raise ValueError(f"{flag} must lie in [1, {limit}]")
    return a


def mask(x, augment, rng):
    """Set time and cepstral masks of one training example (frames x 60) to 0 in place.

    Each time mask covers 0..time_mask_max whole frames, each cepstral mask 0..ceps_mask_max
    consecutive cepstra together with their delta and delta-delta columns; widths and
    positions are drawn from rng in this order. After cmvn, 0 is the utterance mean.
    """
    length = len(x)
    for _ in range(augment["time_masks"]):
        width = int(rng.integers(0, augment["time_mask_max"] + 1))
        start = int(rng.integers(0, length - width + 1))
        x[start:start + width] = 0.0
    for _ in range(augment["ceps_masks"]):
        width = int(rng.integers(0, augment["ceps_mask_max"] + 1))
        start = int(rng.integers(0, CEPSTRA - width + 1))
        for block in (0, CEPSTRA, 2 * CEPSTRA):
            x[:, block + start:block + start + width] = 0.0


def train_batches(group, targets, length, batch_size, seed, epoch, codec=None, augment=None):
    """Shuffled fixed-length batches of one epoch, a pure function of (seed, epoch).

    Yields (x float32 [B, length, 60], y float32 [B]) with random crops of long utterances.
    A last batch of a single utterance is dropped (batch normalisation needs two).

    augment (see augment_settings; all off by default) changes only the example contents,
    never the order, the crops or the targets. Utterance i is taken from codec, a group with
    the same ids and frame counts, with probability codec_aug_p, drawn per (seed, epoch)
    from its own generator; masks (see mask) are then drawn from a third generator. With
    augmentation off neither generator is used, so the batches are those of the plain
    function above.
    """
    augment = augment_settings(augment, length)
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(group))
    offsets = rng.random(len(group))
    use_codec = np.zeros(len(group), dtype=bool)
    if augment["codec_aug_p"] > 0:
        if codec is None or len(codec) != len(group) or not np.array_equal(codec.lengths, group.lengths):
            raise ValueError("codec_aug_p > 0 needs a codec copy with the frame counts of the group")
        use_codec = np.random.default_rng([seed, epoch, 1]).random(len(group)) < augment["codec_aug_p"]
    masking = augment["time_masks"] > 0 or augment["ceps_masks"] > 0
    mask_rng = np.random.default_rng([seed, epoch, 2])
    for a in range(0, len(order), batch_size):
        chosen = order[a:a + batch_size]
        if len(chosen) < 2:
            break
        x = np.empty((len(chosen), length, DIM), dtype=np.float32)
        for row, i in enumerate(chosen):
            extra = max(int(group.lengths[i]) - length, 0)
            source = codec if use_codec[i] else group
            x[row] = fit_length(source.normalized(i), length, int(offsets[i] * (extra + 1)))
            if masking:
                mask(x[row], augment, mask_rng)
        yield x, targets[chosen].astype(np.float32)


def scoring_length(n, length, step=16):
    """Frames an utterance of n frames is scored with: at least length, a multiple of step.

    Short utterances are repeated up to length as in training. Longer ones are scored whole and
    repeated by at most step - 1 frames up to a multiple of step, so the four 2x2 pools of the
    LCNN drop no frame and the batches take few distinct shapes (each new shape costs a kernel
    compilation on Apple MPS).
    """
    return max(length, -(-int(n) // step) * step)


def eval_batches(group, length, max_frames, step=16):
    """Scoring batches of utterances with equal scoring_length, at most max_frames frames each.

    Yields (indices, x float32 [B, T, 60]); every index appears once and no batch is zero padded.
    """
    fitted = np.array([scoring_length(n, length, step) for n in group.lengths])
    order = np.lexsort((group.starts, fitted))
    bounds = np.flatnonzero(np.diff(fitted[order])) + 1
    for same in np.split(order, bounds):
        t = int(fitted[same[0]])
        size = max(max_frames // t, 1)
        for a in range(0, len(same), size):
            chosen = same[a:a + size]
            yield chosen, np.stack([fit_length(group.normalized(i), t) for i in chosen])


def eer(scores, labels):
    """Official compute_eer (bonafide = target, higher scores more bonafide), in percent."""
    if str(PACKAGE) not in sys.path:
        sys.path.insert(0, str(PACKAGE))
    from eval_metrics import compute_eer

    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    value, threshold = compute_eer(scores[labels == "bonafide"], scores[labels == "spoof"])
    return 100 * float(value), float(threshold)


def _atomic(path, write, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode, dir=path.parent, delete=False, suffix=".tmp") as stream:
        temp = Path(stream.name)
    try:
        write(temp)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temp, 0o666 & ~umask)  # NamedTemporaryFile creates 0600
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_dev_scores(path, ids, scores):
    """2019 Dev scores in the GMM format: '<id> <repr(float)>' per line, protocol order."""
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Dev score")
    text = "".join(f"{i} {float(v)!r}\n" for i, v in zip(ids, scores))
    _atomic(path, lambda temp: temp.write_text(text, encoding="ascii", newline="\n"), "wb")


def write_2021_scores(path, ids, scores):
    """Gzip 2021 scores in the la2021_score.py format: '<trial> <%.17g>' per line.

    The gzip header holds no file name and time stamp, so equal scores give equal bytes.
    """
    if len(ids) != LA2021_TRIALS or not np.isfinite(scores).all():
        raise ValueError("Need finite scores for all 181,566 trials")

    def write(temp):
        with (open(temp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
              io.TextIOWrapper(packed, encoding="ascii", newline="\n") as out):
            for trial, value in zip(ids, scores):
                out.write(f"{trial} {float(value):.17g}\n")
    _atomic(path, write, "wb")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
