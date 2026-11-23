# -*- coding: utf-8 -*-
"""Collect every finished run into one comparison table (2021-LA eval)."""
import glob
import json
import os

RUNS = os.path.expanduser("~/exp/adf-ssl/03_runs")
LCNN = os.path.expanduser("~/exp/audio_df/03_runs/eval2021/LA/metrics_21LA.mean.json")


def load(p):
    with open(p) as f:
        return json.load(f)


def main():
    rows = []
    if os.path.exists(LCNN):
        d = load(LCNN)
        rows.append(("stage1_LCNN", d["EER"]["pooled"], d["min_tDCF"]["pooled"], d))
    for p in sorted(glob.glob(os.path.join(RUNS, "*", "eval2021", "LA",
                                           "metrics_21LA.json"))):
        name = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(p))))
        d = load(p)
        rows.append((name, d["EER"]["pooled"], d["min_tDCF"]["pooled"], d))

    print("%-16s %8s %10s   %s" % ("run", "EER%", "min tDCF", "C1..C7 EER"))
    for name, eer, tdcf, d in sorted(rows, key=lambda r: r[1]):
        cond = " ".join("%5.2f" % v for v in d["EER"]["per_condition"])
        print("%-16s %8.2f %10.4f   %s" % (name, eer, tdcf, cond))
    if len(rows) > 1:
        best = min(rows, key=lambda r: r[1])
        print("\nbest EER: %s %.2f%% (stage-1 baseline %s)"
              % (best[0], best[1],
                 "%.2f%%" % rows[0][1] if rows and rows[0][0] == "stage1_LCNN" else "n/a"))


if __name__ == "__main__":
    main()
