# -*- coding: utf-8 -*-
"""Parse an official ASVspoof 2021 evaluation log into a small JSON.

The package prints LaTeX tables and then plain-text copies:

             C1     C2     ...   Pooled
     A07   0.1014  ...
     ...
     Pooled 0.2141 ...

LA prints two such blocks (min t-DCF first, EER second); DF prints one (EER)
grouped by attack family. Column counts differ per track (LA: 7 conditions,
DF: 9), so the header is detected by shape, not by a fixed list.

    python parse_metrics.py --log metrics_21LA.center.log --out metrics_21LA.center.json --track LA
"""
import argparse
import json
import re

CCOL = re.compile(r"^C\d+$")


def is_header(tokens):
    return (len(tokens) >= 3 and tokens[0] == "C1" and tokens[-1] == "Pooled"
            and all(CCOL.match(t) for t in tokens[1:-1]))


def blocks(lines):
    out = []
    i = 0
    while i < len(lines):
        head = lines[i].split()
        if is_header(head):
            n = len(head)                         # one value per column
            rows = {}
            i += 1
            while i < len(lines):
                parts = lines[i].split()
                if len(parts) <= n:
                    break
                try:
                    vals = [float(v) for v in parts[-n:]]
                except ValueError:
                    break
                rows[" ".join(parts[:-n])] = vals    # DF rows contain spaces
                i += 1
            if rows:
                out.append(rows)
            continue
        i += 1
    return out


def summarise(tab):
    pooled = tab["Pooled"]
    return {"pooled": pooled[-1],
            "per_condition": pooled[:-1],
            "per_group": {k: v[-1] for k, v in tab.items() if k != "Pooled"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--track", default="LA")
    args = ap.parse_args()

    with open(args.log) as f:
        lines = f.read().splitlines()
    bs = blocks(lines)
    if not bs:
        raise SystemExit("no metrics table found in %s" % args.log)

    data = {"track": args.track}
    if args.track == "LA" and len(bs) >= 2:
        data["min_tDCF"] = summarise(bs[0])
        data["EER"] = summarise(bs[1])
    else:
        data["EER"] = summarise(bs[-1])
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
    print("%s  EER %.2f%%  %s -> %s"
          % (args.track, data["EER"]["pooled"],
             ("min t-DCF %.4f" % data["min_tDCF"]["pooled"]) if "min_tDCF" in data else "",
             args.out))


if __name__ == "__main__":
    main()
