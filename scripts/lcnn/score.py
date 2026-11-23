# -*- coding: utf-8 -*-
"""Score a checkpoint on (a) a parquet split and/or (b) the S3 attack manifest.

    python score.py --ckpt ~/exp/audio_df/03_runs/lcnn_v1/ckpt.pt --split eval
    python score.py --ckpt ... --manifest ~/exp/audio_df/02_data/attacks/manifest.json
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402
import train as T  # noqa: E402


def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location=device)
    m = L.LCNN().to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


class FileDS(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        wav, sr = sf.read(self.paths[i], dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != L.SR:
            from scipy.signal import resample_poly
            g = np.gcd(int(sr), L.SR)
            wav = resample_poly(wav, L.SR // g, int(sr) // g).astype(np.float32)
        feat = L.cmvn(L.lfcc(wav, center=True))
        return torch.from_numpy(feat[None].astype(np.float32)), 0


@torch.no_grad()
def score_paths(model, paths, device, batch=64, workers=6):
    dl = DataLoader(FileDS(paths), batch_size=batch, shuffle=False, num_workers=workers)
    out = []
    for x, _ in dl:
        lg = model(x.to(device))
        out.append((lg[:, 0] - lg[:, 1]).float().cpu().numpy())
    return np.concatenate(out)


def report(name, bona, spoof, thr=None):
    eer, t = L.compute_eer(bona, spoof)
    tpr, _ = L.tpr_at_fpr(bona, spoof)
    row = {"set": name, "n_bona": len(bona), "n_spoof": len(spoof),
           "eer": round(eer * 100, 3), "tpr_at_fpr1": round(tpr, 4), "eer_threshold": round(t, 4)}
    if thr is not None:
        acc = ((bona >= thr).sum() + (spoof < thr).sum()) / (len(bona) + len(spoof))
        row["acc_at_dev_thr"] = round(float(acc), 4)
        row["fpr_at_dev_thr"] = round(float((spoof >= thr).mean()), 4)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default=None, choices=["dev", "eval"])
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--thr", type=float, default=None, help="fixed threshold to report accuracy")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    print("ckpt epoch %s (selection EER %.4f) on %s" % (ck.get("epoch"), ck.get("eer"), device), flush=True)

    thr = args.thr
    if thr is None:
        dm = os.path.join(os.path.dirname(args.ckpt), "dev_metrics.json")
        if os.path.exists(dm):
            thr = json.load(open(dm))["threshold"]
            print("using dev-calibrated threshold", thr, flush=True)

    rows = []
    scores_dump = {}
    if args.split:
        raw, lab, names = T.load_rows(args.split)
        # reuse the in-memory bytes path for speed
        ds = T.SpoofDS(raw, lab, augment=False)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=args.workers)
        out = []
        with torch.no_grad():
            for x, _ in dl:
                lg = model(x.to(device))
                out.append((lg[:, 0] - lg[:, 1]).float().cpu().numpy())
        s = np.concatenate(out)
        rows.append(report("%s(%s)" % (args.split, "in-domain"), s[lab == 0], s[lab == 1], thr))
        scores_dump["scores"] = s
        scores_dump["labels"] = lab
        scores_dump["names"] = np.asarray(names)

    if args.manifest:
        man = json.load(open(args.manifest))
        real = [m["path"] for m in man if m["label"] == 0]
        s_real = score_paths(model, real, device, workers=args.workers)
        variants = sorted({m["variant"] for m in man if m["label"] == 1})
        for v in variants:
            paths = [m["path"] for m in man if m["label"] == 1 and m["variant"] == v]
            s_f = score_paths(model, paths, device, workers=args.workers)
            n = min(len(s_real), len(s_f))
            rows.append(report("attack_%s" % v, s_real[:n], s_f[:n], thr))
            scores_dump["attack_%s" % v] = s_f
        scores_dump["attack_REAL"] = s_real

    print("\n=== summary ===")
    for r in rows:
        print("  %-18s EER %7.3f%%   TPR@1%%FPR %.3f   %s"
              % (r["set"], r["eer"], r["tpr_at_fpr1"],
                 ("acc@thr %.3f / fpr %.3f" % (r["acc_at_dev_thr"], r["fpr_at_dev_thr"]))
                 if "acc_at_dev_thr" in r else ""))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
