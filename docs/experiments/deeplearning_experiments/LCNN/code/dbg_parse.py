# -*- coding: utf-8 -*-
"""Debug: why does the metrics table header not match?"""
import sys

path = sys.argv[1]
raw = open(path, "rb").read()
print("bytes", len(raw), "crlf", raw.count(b"\r\n"), "lf", raw.count(b"\n"))
lines = raw.decode("utf-8", "replace").splitlines()
print("lines", len(lines))
HEADER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "Pooled"]
hits = [i for i, l in enumerate(lines) if l.split() == HEADER]
print("header hits", hits)
for i in range(len(lines)):
    if "Pooled" in lines[i]:
        print(i, repr(lines[i][:80]))
        break
print("line37 repr:", repr(lines[36]) if len(lines) > 36 else None)
