#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Resume + split the remainder of each parquet into parallel HTTP ranges.

hf-mirror.com throttles a single connection (~2 MB/s) but tolerates several
concurrent streams, so the tail of each file is fetched as K independent
ranges, then spliced behind the already-downloaded prefix.

Layout per file:
    <name>.part            already-downloaded prefix, H bytes  (kept as is)
    <name>.rest<j>.part    bytes for range j, resumable by its own size
    <name>                 final file, written by a single `cat` at the end
"""
import concurrent.futures as cf
import http.client
import os
import subprocess
import sys
import time
import urllib.request

BASE = "https://hf-mirror.com/datasets/Bisher/ASVspoof_2019_LA/resolve/main/data"
OUT = os.path.expanduser("~/datasets/asvspoof2019-la")
UA = "Mozilla/5.0 (X11; Linux x86_64) dsh-downloader/1.1"
CHUNK = 1 << 20

JOBS = [
    ("train-00000-of-00001.parquet", 0),
    ("validation-00000-of-00001.parquet", 2),
    ("test-00000-of-00001.parquet", 6),
]


def remote_size(name):
    url = "%s/%s" % (BASE, name)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(name, start, end, path):
    """Download [start, end] inclusive into path, resuming from its size."""
    url = "%s/%s" % (BASE, name)
    want = end - start + 1
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have >= want:
        return path
    headers = {"User-Agent": UA, "Range": "bytes=%d-%d" % (start + have, end)}
    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    got = have
    with urllib.request.urlopen(req, timeout=180) as r, open(path, "ab") as f:
        while True:
            buf = r.read(CHUNK)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
    if got != want:
        raise RuntimeError("%s [%d-%d]: got %d of %d" % (name, start, end, got, want))
    print("  %-40s range %9d-%9d  %6.1f MB in %5.1f s (%.2f MB/s)"
          % (name, start, end, want / 2**20, time.time() - t0,
             want / 2**20 / max(time.time() - t0, 1e-9)), flush=True)
    return path


def handle(name, k):
    total = remote_size(name)
    final = os.path.join(OUT, name)
    part = final + ".part"
    if os.path.exists(final) and os.path.getsize(final) == total:
        print("[%s] complete, skip" % name, flush=True)
        return
    h = os.path.getsize(part) if os.path.exists(part) else 0
    if h > total:
        raise RuntimeError("%s: prefix %d > total %d" % (name, h, total))
    if k == 0 or h == total:
        print("[%s] prefix %d / %d, nothing to split" % (name, h, total), flush=True)
        if h == total and os.path.exists(part):
            os.replace(part, final)
        return
    rest = total - h
    step = rest // k + 1
    jobs = []
    for j in range(k):
        s = h + j * step
        e = min(h + (j + 1) * step, total) - 1
        if s > e:
            continue
        jobs.append((s, e, "%s.rest%d.part" % (final, j)))
    print("[%s] total %.1f MB, prefix %.1f MB, %d ranges x ~%.1f MB"
          % (name, total / 2**20, h / 2**20, len(jobs), step / 2**20), flush=True)
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(fetch_range, name, s, e, p) for s, e, p in jobs]
        for f in futs:
            f.result()
    # splice: prefix + rest0 + rest1 + ...
    order = [part] + [p for _, _, p in jobs]
    with open("%s.assembling" % final, "wb") as out:
        for p in order:
            with open(p, "rb") as src:
                while True:
                    buf = src.read(8 << 20)
                    if not buf:
                        break
                    out.write(buf)
    size = os.path.getsize("%s.assembling" % final)
    if size != total:
        raise RuntimeError("%s: assembled %d != %d" % (name, size, total))
    os.replace("%s.assembling" % final, final)
    for p in order:
        os.remove(p)
    print("[%s] DONE %.2f MB" % (name, total / 2**20), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for name, k in JOBS:
        handle(name, k)
    print("=== all done in %.1f min ===" % ((time.time() - t0) / 60), flush=True)
    subprocess.run(["ls", "-l", OUT], check=False)


if __name__ == "__main__":
    sys.exit(main())
