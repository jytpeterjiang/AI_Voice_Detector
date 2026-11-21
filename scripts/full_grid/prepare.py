"""Cache original float64 LFCC frames in protocol order for full-data EM."""

import csv
import hashlib
import json
import time
from collections import Counter
import numpy as np

import la_small_run as baseline
from .features import extract


def prepare(data, root, features="lfcc-spafe"):
    start = time.perf_counter()
    results = root / "results"
    results.mkdir(exist_ok=True)
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    groups = {}
    speakers = {}
    for split, suffix in (("train", "trn"), ("dev", "trl")):
        src = (
            data
            / "ASVspoof2019_LA_cm_protocols"
            / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt"
        )
        rows = baseline.read_protocol(src)
        expected = (
            {"bonafide": 2580, "spoof": 22800}
            if split == "train"
            else {"bonafide": 2548, "spoof": 22296}
        )
        assert Counter(r.label for r in rows) == expected
        speakers[split] = {r.speaker for r in rows}
        (results / f"{split}.txt").write_bytes(src.read_bytes())
        if split == "train":
            for label in expected:
                groups[label] = (split, [r for r in rows if r.label == label])
        else:
            groups["dev"] = (split, rows)
    assert speakers["dev"].isdisjoint(speakers["train"])
    meta = {}
    for group, (split, rows) in groups.items():
        offset = 0
        folder = baseline.audio_folder(data, split)
        with (
            (cache / f"{group}.bin").open("wb") as out,
            (results / f"{group}-frames.csv").open("w", newline="") as stream,
        ):
            writer = csv.writer(stream)
            writer.writerow(("id", "label", "start", "stop"))
            for i, r in enumerate(rows):
                frames = np.ascontiguousarray(
                    extract(str(folder / (r.audio_id + ".flac")), features),
                    dtype=np.float64,
                )
                assert (
                    frames.shape[1] == 60
                    and len(frames) > 0
                    and np.isfinite(frames).all()
                )
                frames.tofile(out)
                writer.writerow((r.audio_id, r.label, offset, offset + len(frames)))
                offset += len(frames)
                if (i + 1) % 5000 == 0:
                    print(group, i + 1, flush=True)
        meta[group] = {"utterances": len(rows), "frames": offset}
        print(group, meta[group], flush=True)
        if split == "train":
            (results / f"init-{group}.txt").write_text(
                "".join(r.audio_id + "\n" for r in rows[::10]), newline="\n"
            )
    meta["sha256"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in results.glob("*.txt")
    }
    meta["features"] = features
    meta["feature_seconds"] = time.perf_counter() - start
    (results / "cache.json").write_text(json.dumps(meta, indent=2))
