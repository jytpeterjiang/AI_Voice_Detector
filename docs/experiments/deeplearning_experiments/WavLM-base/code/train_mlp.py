# -*- coding: utf-8 -*-
"""Stage-2 head: pooled frozen SSL features -> MLP -> bonafide / spoof.

    python train_mlp.py --train ../02_data/feats/wavlm_train.npz \
                        --dev   ../02_data/feats/wavlm_dev.npz \
                        --out   ../03_runs/wavlm_mlp_v1

The encoder is never touched here; this only fits the Pooling+MLP stage on top
of the frozen representations, so a full 2019-LA pass costs seconds.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn


def compute_eer(bona, spoof):
    bona = np.asarray(bona, dtype=np.float64)
    spoof = np.asarray(spoof, dtype=np.float64)
    scores = np.concatenate([bona, spoof])
    is_bona = np.concatenate([np.ones(len(bona)), np.zeros(len(spoof))]).astype(bool)
    order = np.argsort(-scores, kind="mergesort")
    lab = is_bona[order]
    tp = np.cumsum(lab)
    fp = np.cumsum(~lab)
    frr = 1.0 - tp / len(bona)
    far = fp / len(spoof)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


def eer_of(y, score):
    y = np.asarray(y)
    return compute_eer(score[y == 0], score[y == 1])


class MLP(nn.Module):
    def __init__(self, dim, hidden=256, n_class=2, p_drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, n_class),
        )

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--balanced", type=int, default=1, help="class-weighted CE")
    # front-end provenance, recorded into the checkpoint so scoring can never
    # mismatch the features it was trained on
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--pool", default="mean")
    ap.add_argument("--extra", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tr = np.load(args.train)
    dv = np.load(args.dev)
    Xtr, ytr = tr["X"].astype(np.float32), tr["y"].astype(np.int64)
    Xdv, ydv = dv["X"].astype(np.float32), dv["y"].astype(np.int64)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xdv = (Xdv - mu) / sd
    print("train %s  dev %s  dim=%d  bona train=%d dev=%d"
          % (Xtr.shape, Xdv.shape, Xtr.shape[1], int((ytr == 0).sum()), int((ydv == 0).sum())))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MLP(Xtr.shape[1], hidden=args.hidden, p_drop=args.drop).to(device)
    print("head params:", sum(p.numel() for p in model.parameters()))

    w = None
    if args.balanced:
        n_b = int((ytr == 0).sum())
        n_s = int((ytr == 1).sum())
        w = torch.tensor([len(ytr) / (2.0 * n_b), len(ytr) / (2.0 * n_s)],
                         dtype=torch.float32, device=device)
        print("class weights:", w.tolist())
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    Xt = torch.from_numpy(Xtr).to(device)
    yt = torch.from_numpy(ytr).to(device)
    Xd = torch.from_numpy(Xdv).to(device)
    n = len(Xt)
    best = {"eer": 1e9, "epoch": -1, "state": None}
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for s in range(0, n, args.batch):
            idx = perm[s:s + args.batch]
            logits = model(Xt[idx])
            loss = crit(logits, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            sc = (model(Xd)[:, 0] - model(Xd)[:, 1]).cpu().numpy()
        eer = eer_of(ydv, sc) * 100.0
        hist.append({"epoch": ep, "loss": tot / n, "dev_eer": eer})
        flag = ""
        if eer < best["eer"]:
            best = {"eer": eer, "epoch": ep,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            flag = "  *best*"
        print("epoch %3d  loss %.4f  dev EER %.2f%%%s" % (ep, tot / n, eer, flag), flush=True)

    model.load_state_dict(best["state"])
    ckpt = {"state": best["state"], "mu": mu, "sd": sd, "args": vars(args),
            "best_epoch": best["epoch"], "best_dev_eer": best["eer"],
            "pool_dim": Xtr.shape[1]}
    torch.save(ckpt, os.path.join(args.out, "ckpt.pt"))
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump({"args": vars(args), "history": hist,
                   "best": {"epoch": best["epoch"], "dev_eer": best["eer"]}}, f, indent=1)
    print("wrote %s/ckpt.pt  best epoch %d  dev EER %.2f%%"
          % (args.out, best["epoch"], best["eer"]))
    print("TRAIN_OK")


if __name__ == "__main__":
    main()
