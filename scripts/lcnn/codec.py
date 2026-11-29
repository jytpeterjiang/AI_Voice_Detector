"""Codec copies of the 2019 LA Train set for the codec replacement augmentation.

Every Train utterance gets one codec copy: 16 kHz int16 PCM (soundfile) -> ffmpeg encode ->
ffmpeg decode -> 16 kHz int16 PCM, entirely in pipes, trimmed or zero-padded back to the
original sample count, so the copy has the frame count of the original. Its lfcc-4k features
come from the same extractor as the original cache (cache._extract on a WAV buffer).

The codec of each utterance is a fixed plan (assign): within each (label, attack) stratum of
the Train protocol the utterances are permuted with numpy default_rng(PLAN_SEED) and dealt
alaw, ulaw, g722, opus in turn with one running counter, so each codec gets a quarter overall
and per stratum (+-1). The plan, the ids and the frame counts, hence the index files, depend
only on the protocol; the feature bytes depend on the ffmpeg build (see fingerprint, check).

The layout is that of a 2019 Train cache (groups bonafide and spoof) with the codec in the
index column codec, plus manifest.csv.gz (samples before and after decoding per utterance).
cache.json records the ffmpeg version and commands but no path, host or user name.
"""

import collections
import csv
import gzip
import hashlib
import io
import json
import multiprocessing
import platform
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from . import cache, data

CODECS = ("alaw", "ulaw", "g722", "opus")
PLAN_SEED = 2019
GROUPS = data.LABELS  # Train groups bonafide, spoof
BASE = ["-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1"]
PCM_IN = ["-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0"]
PCM_OUT = ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
# codec -> (ffmpeg encoder, encode output arguments, decode input arguments). The decoder is
# named explicitly so that builds with several decoders of a format (libopus, AudioToolbox)
# use the same, native one. Opus: narrowband (8 kHz input), 8 kbit/s, speech mode.
SPECS = {
    "alaw": ("pcm_alaw", ["-ar", "8000", "-c:a", "pcm_alaw", "-f", "alaw"],
             ["-f", "alaw", "-ar", "8000", "-ac", "1", "-c:a", "pcm_alaw"]),
    "ulaw": ("pcm_mulaw", ["-ar", "8000", "-c:a", "pcm_mulaw", "-f", "mulaw"],
             ["-f", "mulaw", "-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw"]),
    "g722": ("g722", ["-ar", "16000", "-c:a", "g722", "-f", "g722"], ["-f", "g722", "-c:a", "g722"]),
    "opus": ("libopus", ["-ar", "8000", "-c:a", "libopus", "-b:a", "8k", "-application", "voip",
                         "-fflags", "+bitexact", "-f", "ogg"], ["-f", "ogg", "-c:a", "opus"]),
}
DECODERS = {"alaw": "pcm_alaw", "ulaw": "pcm_mulaw", "g722": "g722", "opus": "opus"}
INDEX = ("id", "label", "attack", "codec")
MANIFEST = ("group", "id", "label", "attack", "codec", "samples", "decoded_samples", "length_fix")


def commands(codec, ffmpeg="ffmpeg"):
    """(encode, decode) argument lists; no shell is involved, also on Windows."""
    _, encode, decode = SPECS[codec]
    return ([ffmpeg, *BASE, *PCM_IN, *encode, "pipe:1"], [ffmpeg, *BASE, *decode, "-i", "pipe:0", *PCM_OUT])


def _run(args):
    return subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace", check=True).stdout


def ffmpeg_info(ffmpeg="ffmpeg"):
    """Version line and library versions of ffmpeg; fails if an encoder or decoder is missing."""
    try:
        version = _run([ffmpeg, "-version"]).splitlines()
        listed = {kind: _run([ffmpeg, "-hide_banner", f"-{kind}"]) for kind in ("encoders", "decoders")}
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Cannot run ffmpeg ({ffmpeg!r}): {error}; put ffmpeg on PATH or pass --ffmpeg") from None
    names = {kind: {p[1] for p in (line.split() for line in text.splitlines())
                    if len(p) >= 2 and len(p[0]) == 6 and p[0][0] == "A"} for kind, text in listed.items()}
    missing = [f"encoder {SPECS[c][0]}" for c in CODECS if SPECS[c][0] not in names["encoders"]] + [
        f"decoder {DECODERS[c]}" for c in CODECS if DECODERS[c] not in names["decoders"]]
    if missing:
        raise RuntimeError(f"ffmpeg lacks {', '.join(missing)}; use a build with libopus (see the README)")
    return {"version": version[0].split(" Copyright")[0],
            "libraries": [" ".join(line.split()) for line in version if line.startswith("lib")]}


def fit_samples(decoded, n):
    """Decoded int16 samples trimmed or zero-padded to n."""
    if len(decoded) >= n:
        return decoded[:n]
    return np.concatenate([decoded, np.zeros(n - len(decoded), dtype=decoded.dtype)])


def roundtrip(pcm, codec, ffmpeg="ffmpeg"):
    """(16 kHz int16 PCM bytes of the original length, raw decoded sample count)."""
    encode, decode = commands(codec, ffmpeg)
    coded = subprocess.run(encode, input=pcm, capture_output=True)
    if coded.returncode or not coded.stdout:
        raise RuntimeError(f"{codec} encode failed: {coded.stderr.decode(errors='replace')[:300]}")
    out = subprocess.run(decode, input=coded.stdout, capture_output=True)
    if out.returncode or not out.stdout:
        raise RuntimeError(f"{codec} decode failed: {out.stderr.decode(errors='replace')[:300]}")
    decoded = np.frombuffer(out.stdout, dtype="<i2")
    return fit_samples(decoded, len(pcm) // 2).tobytes(), len(decoded)


def frames(task):
    """(lfcc-4k float32 frames of the codec copy, original samples, decoded samples).

    task = (FLAC path, codec, ffmpeg); a top-level function, so spawn pools can pickle it.
    """
    import soundfile

    from la2021_pcm import wav_buffer

    path, codec, ffmpeg = task
    x, rate = soundfile.read(path, dtype="int16")
    if rate != 16000 or x.ndim != 1 or not len(x):
        raise ValueError(f"Unexpected audio {path}: {rate} Hz, shape {x.shape}")
    pcm, decoded = roundtrip(x.astype("<i2", copy=False).tobytes(), codec, ffmpeg)
    return np.ascontiguousarray(cache._extract(wav_buffer(pcm)), dtype=np.float32), len(x), decoded


def train_rows(data_root):
    """{group: [(id, label, attack)]} of the 2019 Train protocol, protocol order."""
    rows = data.read_protocol_2019(data.protocol_2019(data_root, "train"))
    return {g: [(r[1], r[4], r[3]) for r in rows if r[4] == g] for g in GROUPS}


def assign(rows, codecs=CODECS, seed=PLAN_SEED):
    """{id: codec} of the fixed plan (module docstring), from the whole Train protocol."""
    strata = collections.defaultdict(list)
    for group in GROUPS:
        for uid, label, attack in rows[group]:
            strata[label, attack].append(uid)
    rng = np.random.default_rng(seed)
    plan, counter = {}, 0
    for key in sorted(strata):
        members = strata[key]
        for j in rng.permutation(len(members)):
            plan[members[j]] = codecs[counter % len(codecs)]
            counter += 1
    return plan


def _gzip_text(path, text):
    """Gzip without file name and time stamp: equal text, equal bytes."""
    with (open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
          io.TextIOWrapper(packed, encoding="utf-8", newline="\n") as out):
        out.write(text)


def prepare(data_root, out_dir, workers=6, limit=None, ffmpeg="ffmpeg"):
    """Write the codec copy of 2019 Train (limit: first N utterances per group, tests only)."""
    tool = ffmpeg_info(ffmpeg)
    rows = train_rows(data_root)
    plan = assign(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    groups, manifest = {}, []
    fixes, totals = collections.Counter(), collections.Counter()
    for group in GROUPS:
        chosen = rows[group][:limit]
        tasks = [(str(cache.audio_2019(data_root, "train", uid)), plan[uid], ffmpeg) for uid, _, _ in chosen]
        offset = 0
        with ((out_dir / f"{group}.bin").open("wb") as out,
              (out_dir / f"{group}-index.csv").open("w", encoding="utf-8", newline="") as stream,
              multiprocessing.get_context("spawn").Pool(workers) as pool):
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow((*INDEX, "start", "stop"))
            for i, (x, samples, decoded) in enumerate(pool.imap(frames, tasks, chunksize=8)):
                uid, label, attack = chosen[i]
                codec = tasks[i][1]
                x.tofile(out)
                writer.writerow((uid, label, attack, codec, offset, offset + len(x)))
                offset += len(x)
                fix = "none" if decoded == samples else ("trim" if decoded > samples else "pad")
                fixes[f"{codec}/{fix}"] += 1
                totals[codec] += 1
                manifest.append((group, uid, label, attack, codec, samples, decoded, fix))
                if (i + 1) % 5000 == 0:
                    print(group, i + 1, f"{time.perf_counter() - start:.0f}s", flush=True)
        groups[group] = {"data_file": f"{group}.bin", "index_file": f"{group}-index.csv", "dtype": "float32",
                         "dim": data.DIM, "trials": len(chosen), "frames": offset, "split": "train"}
        print(group, groups[group], flush=True)
    _gzip_text(out_dir / "manifest.csv.gz", "".join(",".join(map(str, r)) + "\n" for r in [MANIFEST, *manifest]))
    meta = {
        "features": data.FEATURES, "groups": groups, "limit": limit,
        "codec_copy": {
            "source": "2019 LA Train FLAC, soundfile int16", "codecs": list(CODECS), "plan_seed": PLAN_SEED,
            "plan": "per (label, attack) stratum: permutation(plan_seed), codecs dealt in turn, one counter",
            "length_fix": "decoded PCM trimmed / zero-padded to the original sample count",
            "codec_counts": dict(sorted(totals.items())), "length_fix_counts": dict(sorted(fixes.items())),
            "ffmpeg": tool, "commands": {c: dict(zip(("encode", "decode"), (shlex.join(["ffmpeg", *a[1:]])
                                                                              for a in commands(c))))
                                         for c in CODECS},
            "built_on": {"os": platform.system(), "machine": platform.machine()},
        },
        "build_seconds": time.perf_counter() - start, "workers": workers,
    }
    (out_dir / "cache.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta


def fingerprint(cache_dir):
    """Per group: trials, frames, SHA-256 of the data and index files and of each codec's features.

    The index hash depends only on the protocol and the plan; the per-codec feature hashes show
    which codecs reproduce another build bit for bit.
    """
    out = {}
    for group in GROUPS:
        info = data.cache_info(cache_dir, group)
        g = data.open_group(cache_dir, group)
        by_codec = collections.defaultdict(lambda: [0, 0, hashlib.sha256()])
        for i, codec in enumerate(g.codecs):
            entry = by_codec[codec]
            entry[0] += 1
            entry[1] += int(g.lengths[i])
            entry[2].update(np.ascontiguousarray(g.raw(i)).tobytes())
        out[group] = {"trials": len(g), "frames": int(g.lengths.sum()),
                      "data_sha256": data.sha256(Path(cache_dir) / info["data_file"]),
                      "index_sha256": data.sha256(Path(cache_dir) / info["index_file"]),
                      "codecs": {c: {"trials": n, "frames": f, "features_sha256": h.hexdigest()}
                                 for c, (n, f, h) in sorted(by_codec.items())}}
    return out


def check(cache_dir, data_root, count=20, seed=0, ffmpeg="ffmpeg", reference=None, train_cache=None):
    """Check a codec copy of Train; returns a report with ok = False on any structural mismatch.

    Structure (must hold): ids, labels and attacks in protocol order, the codec column equal to
    the plan, and with train_cache the frame counts of the original Train cache. Samples: first,
    middle, last and count random utterances per group re-encoded with this ffmpeg and compared
    bit for bit. reference: a fingerprint (see fingerprint) to compare with, e.g. the one archived
    in docs/experiments; feature differences there are reported, not failed.
    """
    rows = train_rows(data_root)
    plan = assign(rows)
    limited = json.loads((Path(cache_dir) / "cache.json").read_text(encoding="utf-8")).get("limit")
    report = {"ok": True, "ffmpeg": ffmpeg_info(ffmpeg)["version"], "groups": {}}
    for group in GROUPS:
        g = data.open_group(cache_dir, group)
        expected = rows[group][:len(g)] if limited else rows[group]
        problems = []
        if [(i, label) for i, label, _ in expected] != list(zip(g.ids, g.labels or [])):
            problems.append("ids or labels differ from the Train protocol order")
        elif g.codecs != [plan[uid] for uid in g.ids]:
            problems.append("codec column differs from the plan")
        if train_cache is not None and not problems:
            original = data.open_group(train_cache, group)
            if not np.array_equal(original.lengths[:len(g)], g.lengths) or (not limited and len(original) != len(g)):
                problems.append("frame counts differ from the original Train cache")
        sampled = {}
        if not problems:
            for i in cache._sample(len(g), count, seed):
                fresh, _, _ = frames((str(cache.audio_2019(data_root, "train", g.ids[i])), g.codecs[i], ffmpeg))
                cached = np.asarray(g.raw(i))
                if fresh.shape != cached.shape:
                    problems.append(f"{g.ids[i]}: {cached.shape} cached frames, {fresh.shape} fresh")
                    break
                entry = sampled.setdefault(g.codecs[i], {"checked": 0, "max_abs_difference": 0.0})
                entry["checked"] += 1
                entry["max_abs_difference"] = max(entry["max_abs_difference"],
                                                  float(np.abs(fresh.astype(np.float64) - cached).max()))
            for entry in sampled.values():
                entry["bitwise_equal"] = entry["max_abs_difference"] == 0.0
        report["groups"][group] = {"trials": len(g), "problems": problems, "fresh_samples": sampled}
        report["ok"] = report["ok"] and not problems
    if reference is not None:
        mine = fingerprint(cache_dir)
        report["reference"] = {
            group: {"index_equal": mine[group]["index_sha256"] == ref["index_sha256"],
                    "features_equal": {c: mine[group]["codecs"].get(c, {}).get("features_sha256") ==
                                       v["features_sha256"] for c, v in ref["codecs"].items()}}
            for group, ref in reference["groups"].items()}
        if not all(r["index_equal"] for r in report["reference"].values()):
            report["ok"] = False
    return report
