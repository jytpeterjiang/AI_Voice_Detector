#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Resumable parallel downloader for the ASVspoof2019 LA parquet mirror.

Runs on the cluster (bnbu) against hf-mirror.com, which is the only HuggingFace
endpoint reachable from that network (huggingface.co returns HTTP 000).
"""
import concurrent.futures as cf
import os
import sys
import time
import urllib.request

BASE = "https://hf-mirror.com/datasets/Bisher/ASVspoof_2019_LA/resolve/main/data"
FILES = [
    ("train-00000-of-00001.parquet", 1_515_101_756),
    ("validation-00000-of-00001.parquet", 1_462_206_959),
    ("test-00000-of-00001.parquet", 4_334_147_023),
]
OUT = os.path.expanduser("~/datasets/asvspoof2019-la")
UA = "Mozilla/5.0 (X11; Linux x86_64) dsh-downloader/1.0"
CHUNK = 1 << 20  # 1 MiB


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", -1)), r.geturl()


def fetch(name, expect):
    url = "%s/%s" % (BASE, name)
    dst = os.path.join(OUT, name)
    tmp = dst + ".part"

    total, final_url = remote_size(url)
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if total > 0 and have >= total:
        print("[%s] already complete (%d B)" % (name, have), flush=True)
        os.replace(tmp, dst)
        return dst
    print("[%s] remote=%s bytes have=%s bytes" % (name, total, have), flush=True)

    headers = {"User-Agent": UA}
    if have:
        headers["Range"] = "bytes=%d-" % have

    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    done = have
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab") as f:
        while True:
            buf = r.read(CHUNK)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if done % (64 * CHUNK) < CHUNK:
                rate = (done - have) / max(time.time() - t0, 1e-9)
                print("[%s] %6.1f / %6.1f MB   %.2f MB/s"
                      % (name, done / 2**20, total / 2**20, rate / 2**20), flush=True)

    got = os.path.getsize(tmp)
    if total > 0 and got != total:
        raise RuntimeError("%s: got %d of %d bytes" % (name, got, total))
    os.replace(tmp, dst)
    print("[%s] DONE %.2f MB in %.1f s"
          % (name, got / 2**20, time.time() - t0), flush=True)
    return dst


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("target:", OUT, flush=True)
    ok, bad = 0, 0
    with cf.ThreadPoolExecutor(max_workers=len(FILES)) as ex:
        futs = {ex.submit(fetch, n, e): n for n, e in FILES}
        for fut in cf.as_completed(futs):
            name = futs[fut]
            try:
                fut.result()
                ok += 1
            except Exception as exc:  # noqa: BLE001
                bad += 1
                print("[%s] FAILED: %s" % (name, exc), flush=True)
    print("=== %d ok, %d failed, %.1f min ===" % (ok, bad, (time.time() - t0) / 60), flush=True)
    for n, e in FILES:
        p = os.path.join(OUT, n)
        print("  %-40s %s" % (n, os.path.getsize(p) if os.path.exists(p) else "MISSING"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
