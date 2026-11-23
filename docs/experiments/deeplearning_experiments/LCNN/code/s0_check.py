#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""S0 sanity check: file sizes, row counts, label balance, audio decoding."""
import os
import sys

OUT = os.path.expanduser("~/datasets/asvspoof2019-la")
FILES = ["train-00000-of-00001.parquet",
         "validation-00000-of-00001.parquet",
         "test-00000-of-00001.parquet"]
EXPECT = {"train": 25380, "validation": 24844, "test": 71237}


def pkg(name):
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "?")
    except Exception:
        return None


print("=== packages ===")
for p in ("pyarrow", "pandas", "numpy", "soundfile", "torch", "librosa", "scipy"):
    print("  %-10s %s" % (p, pkg(p) or "MISSING"))

print("\n=== files ===")
for f in FILES:
    p = os.path.join(OUT, f)
    print("  %-40s %s" % (f, os.path.getsize(p) if os.path.exists(p) else "MISSING"))

try:
    import pyarrow.parquet as pq
except Exception as exc:
    print("\npyarrow unavailable -> %s" % exc)
    sys.exit(1)

print("\n=== row counts ===")
total = 0
for f in FILES:
    p = os.path.join(OUT, f)
    md = pq.read_metadata(p)
    split = f.split("-")[0]
    total += md.num_rows
    flag = "OK" if md.num_rows == EXPECT.get(split) else "MISMATCH"
    print("  %-14s %7d  expected %7d  [%s]" % (split, md.num_rows, EXPECT.get(split, -1), flag))
print("  total %d" % total)

print("\n=== schema + label balance (train shard) ===")
t = pq.read_table(os.path.join(OUT, FILES[0]))
print("  columns:", t.column_names)
key = t.column("key").to_pylist()
from collections import Counter
print("  key:", {k: key.count(k) for k in sorted(set(key))})
sysid = t.column("system_id").to_pylist()
print("  unique system_id:", len(set(sysid)), sorted(set(sysid))[:6])
spk = t.column("speaker_id").to_pylist()
print("  unique speakers:", len(set(spk)), "first:", spk[:3])

print("\n=== audio decode probe ===")
row = t.slice(0, 3).to_pylist()
for r in row:
    a = r["audio"]
    print("  %-16s bytes=%s path=%s" % (r["audio_file_name"], len(a["bytes"]) if a["bytes"] else None, a["path"]))
if pkg("soundfile"):
    import io
    import soundfile as sf
    b = row[0]["audio"]["bytes"]
    data, sr = sf.read(io.BytesIO(b))
    print("  decoded: shape=%s sr=%d dtype=%s dur=%.2fs" % (data.shape, sr, data.dtype, len(data) / sr))

print("\n=== torch/cuda ===")
torch = pkg("torch")
print("  torch:", torch or "MISSING")
if torch:
    import torch
    print("  cuda available:", torch.cuda.is_available(),
          "| built for:", torch.version.cuda)
print("\n=== python ===")
print(" ", sys.version)
