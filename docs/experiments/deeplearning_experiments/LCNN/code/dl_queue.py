#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parallel chunk-queue downloader (robust to per-stream speed variance).

Keeps the already-downloaded prefix (`<name>.part`), then fetches the rest in
64 MiB chunks through a shared worker pool. A slow connection therefore only
delays one 64 MiB chunk instead of a whole gigabyte-scale range.
"""
import concurrent.futures as cf
import math
import os
import sys
import time
import urllib.request

BASE = "https://hf-mirror.com/datasets/Bisher/ASVspoof_2019_LA/resolve/main/data"
OUT = os.path.expanduser("~/datasets/asvspoof2019-la")
CHUNK_DIR = os.path.join(OUT, ".chunks")
UA = "Mozilla/5.0 (X11; Linux x86_64) dsh-downloader/1.2"
RW = 1 << 20
CHUNK = 64 << 20
WORKERS = 9

FILES = ["train-00000-of-00001.parquet",
         "validation-00000-of-00001.parquet",
         "test-00000-of-00001.parquet"]

done_bytes = [0]
t_start = time.time()
lock = __import__("threading").Lock()


def remote_size(name):
    req = urllib.request.Request("%s/%s" % (BASE, name), method="HEAD",
                                 headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch(task):
    name, start, end, path = task
    want = end - start + 1
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have >= want:
        return path
    t0 = time.time()
    got = have
    req = urllib.request.Request(
        "%s/%s" % (BASE, name),
        headers={"User-Agent": UA, "Range": "bytes=%d-%d" % (start + have, end)})
    try:
        with urllib.request.urlopen(req, timeout=180) as r, open(path, "ab") as f:
            while True:
                buf = r.read(RW)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
    except Exception:
        if got < want:          # leave the partial chunk for a later rerun
            raise
    finally:
        with lock:
            done_bytes[0] += got - have
            el = max(time.time() - t_start, 1e-9)
            rate = done_bytes[0] / el / 2**20
        print("  %-6s %s  %5.1f/%.0f MB  tot %6.1f MB  %.2f MB/s"
              % ("ok" if got >= want else "short", os.path.basename(path)[:22],
                 got / 2**20, want / 2**20, done_bytes[0] / 2**20, rate), flush=True)
    return path


def main():
    os.makedirs(CHUNK_DIR, exist_ok=True)
    plan = {}
    tasks = []
    for name in FILES:
        total = remote_size(name)
        final = os.path.join(OUT, name)
        if os.path.exists(final) and os.path.getsize(final) == total:
            print("[%s] complete, skip" % name, flush=True)
            continue
        part = final + ".part"
        prefix = os.path.getsize(part) if os.path.exists(part) else 0
        n = max(1, math.ceil((total - prefix) / CHUNK))
        d = os.path.join(CHUNK_DIR, name)
        os.makedirs(d, exist_ok=True)
        chunks = []
        for i in range(n):
            s = prefix + i * CHUNK
            e = min(prefix + (i + 1) * CHUNK, total) - 1
            p = os.path.join(d, "%05d.part" % i)
            chunks.append(p)
            tasks.append((name, s, e, p))
        plan[name] = (final, part, prefix, total, chunks)
        print("[%s] total %.0f MB, prefix %.0f MB, %d chunks"
              % (name, total / 2**20, prefix / 2**20, n), flush=True)

    if not tasks:
        print("nothing to do", flush=True)
        return 0

    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch, t) for t in tasks]
        for f in futs:
            f.result()

    for name, (final, part, prefix, total, chunks) in plan.items():
        sizes = [os.path.getsize(p) for p in chunks]
        if sum(sizes) + prefix != total:
            print("[%s] INCOMPLETE prefix=%d chunks=%d total=%d"
                  % (name, prefix, sum(sizes), total), flush=True)
            continue
        tmp = final + ".assembling"
        with open(tmp, "wb") as out:
            if prefix:
                with open(part, "rb") as src:
                    while True:
                        b = src.read(8 << 20)
                        if not b:
                            break
                        out.write(b)
            for p in chunks:
                with open(p, "rb") as src:
                    while True:
                        b = src.read(8 << 20)
                        if not b:
                            break
                        out.write(b)
        assert os.path.getsize(tmp) == total
        os.replace(tmp, final)
        if os.path.exists(part):
            os.remove(part)
        for p in chunks:
            os.remove(p)
        print("[%s] ASSEMBLED %.1f MB" % (name, total / 2**20), flush=True)

    print("=== %.1f min ===" % ((time.time() - t_start) / 60), flush=True)
    os.system("ls -l %s; du -sh %s" % (OUT, OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
