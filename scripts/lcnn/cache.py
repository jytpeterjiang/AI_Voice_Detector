"""Build float32 lfcc-4k caches from the original audio, or check an existing cache against it.

Runs in the GMM environment (spafe, soundfile). Features come from full_grid.features.extract
with features="lfcc-4k", the exact front end of the archived LFCC-GMM configuration; 2021
audio is read through la2021_pcm.verified_pcm like la2021_score.py.
"""

import csv
import json
import multiprocessing
import os
import time
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from . import data

GROUPS_2019 = {"bonafide": ("train", "bonafide"), "spoof": ("train", "spoof"), "dev": ("dev", None)}
AUDIO_2019 = {"train": "ASVspoof2019_LA_train", "dev": "ASVspoof2019_LA_dev"}


def _extract(source):
    from full_grid.features import extract

    frames = extract(source, data.FEATURES)
    if frames.shape[1] != data.DIM or not len(frames) or not np.isfinite(frames).all():
        raise ValueError(f"Invalid features for {source}")
    return frames


def frames_2019(path):
    return np.ascontiguousarray(_extract(str(path)), dtype=np.float32)


def frames_2021(path):
    from la2021_pcm import verified_pcm, wav_buffer

    pcm, _ = verified_pcm(path)
    return np.ascontiguousarray(_extract(wav_buffer(pcm)), dtype=np.float32)


def audio_2019(data_root, split, audio_id):
    return Path(data_root) / AUDIO_2019[split] / "flac" / f"{audio_id}.flac"


def _write_group(paths, extractor, out_dir, stem, rows, columns, workers):
    """Extract in order; rows[i] are the index columns written before start, stop."""
    offset = 0
    with ((out_dir / f"{stem}.bin").open("wb") as out,
          (out_dir / f"{stem}-index.csv").open("w", encoding="utf-8", newline="") as stream,
          multiprocessing.get_context("spawn").Pool(workers) as pool):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((*columns, "start", "stop"))
        for i, frames in enumerate(pool.imap(extractor, paths, chunksize=16)):
            frames.tofile(out)
            writer.writerow((*rows[i], offset, offset + len(frames)))
            offset += len(frames)
            if (i + 1) % 10000 == 0:
                print(stem, i + 1, flush=True)
    return {"data_file": f"{stem}.bin", "index_file": f"{stem}-index.csv", "dtype": "float32",
            "dim": data.DIM, "trials": len(rows), "frames": offset}


def prepare_2019(data_root, out_dir, workers=6, limit=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    groups = {}
    for group, (split, label) in GROUPS_2019.items():
        rows = [r for r in data.read_protocol_2019(data.protocol_2019(data_root, split))
                if label is None or r[4] == label][:limit]
        paths = [audio_2019(data_root, split, r[1]) for r in rows]
        index = [(r[1], r[4], r[3], "none") for r in rows]
        groups[group] = _write_group(paths, frames_2019, out_dir, group, index,
                                     ("id", "label", "attack", "codec"), workers)
        groups[group]["split"] = split
        print(group, groups[group], flush=True)
    meta = {"features": data.FEATURES, "groups": groups, "limit": limit,
            "build_seconds": time.perf_counter() - start, "workers": workers}
    (out_dir / "cache.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def prepare_2021(audio_dir, keys, out_dir, workers=6, limit=None):
    out_dir = Path(out_dir)
    rows = data.read_trials_2021(keys)[:limit]
    paths = [Path(audio_dir) / f"{r['trial_id']}.flac" for r in rows]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} 2021 FLACs missing, first {missing[0]}")
    out_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    info = _write_group(paths, frames_2021, out_dir, "la2021", [(r["trial_id"],) for r in rows],
                        ("trial_id",), workers)
    meta = {"features": data.FEATURES, **info, "order": "LA/CM/trial_metadata.txt", "limit": limit,
            "build_seconds": time.perf_counter() - start, "workers": workers}
    (out_dir / "cache.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def _sample(n, count, seed):
    """First, middle and last utterance plus seeded random ones, sorted."""
    picks = {0, n // 2, n - 1}
    rng = np.random.default_rng(seed)
    picks.update(int(i) for i in rng.choice(n, size=min(count, n), replace=False))
    return sorted(picks)


def check(cache_dir, group, extractor, count=20, seed=0):
    """Compare sampled cached utterances with fresh extraction rounded to float32."""
    g = data.open_group(cache_dir, group)
    worst, checked = 0.0, []
    for i in _sample(len(g), count, seed):
        fresh = extractor(g.ids[i])
        cached = np.asarray(g.raw(i))
        if fresh.shape != cached.shape:
            raise ValueError(f"{g.ids[i]}: {cached.shape} cached frames, {fresh.shape} fresh")
        worst = max(worst, float(np.abs(fresh.astype(np.float64) - cached).max()))
        checked.append(g.ids[i])
    return g, {"checked": len(checked), "max_abs_difference": worst,
               "bitwise_equal": worst == 0.0, "ids": checked}


def check_2019(cache_dir, data_root, count=20, seed=0, groups=tuple(GROUPS_2019)):
    report = {}
    for group in groups:
        split, label = GROUPS_2019[group]
        rows = data.read_protocol_2019(data.protocol_2019(data_root, split))
        g, report[group] = check(cache_dir, group,
                                 lambda i, s=split: frames_2019(audio_2019(data_root, s, i)), count, seed)
        if cache_info_limit(cache_dir) is None:
            data.check_2019(g, rows, label)
            report[group]["protocol_order"] = True
    return report


def check_2021(cache_dir, audio_dir, keys, count=20, seed=0):
    g, report = check(cache_dir, None, lambda i: frames_2021(Path(audio_dir) / f"{i}.flac"), count, seed)
    if cache_info_limit(cache_dir) is None:
        data.check_2021(g, data.read_trials_2021(keys))
        report["protocol_order"] = True
    return {"la2021": report}


def cache_info_limit(cache_dir):
    return json.loads((Path(cache_dir) / "cache.json").read_text(encoding="utf-8")).get("limit")
