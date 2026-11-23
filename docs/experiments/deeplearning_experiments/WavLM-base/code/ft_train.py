# -*- coding: utf-8 -*-
"""Stage-2 experiment 4: fine-tune the encoder end to end.

Differs from the frozen pipeline in that audio is decoded into RAM once and the
whole WavLM stack gets gradients:

    fp32 frozen-feature pipeline : encoder fixed, only the MLP learns
    this script                  : encoder + light head learn together

Batches are formed from length-sorted neighbours so padding stays small (the
WavLM conv front-end has no real padding mask), then batch order is reshuffled
each epoch.

    python ft_train.py --epochs 6 --out ../03_runs/ft_v1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssl_common as C  # noqa: E402

ROOT = os.path.expanduser("~/datasets/asvspoof2019-la")
WAVLM = os.path.expanduser("~/exp/adf-ssl/02_data/pretrained/wavlm-base-plus")


def load_split(split, max_sec, limit=0):
    """Decode a 2019-LA split into RAM: list of float32 arrays + labels."""
    path = os.path.join(ROOT, "%s-00000-of-00001.parquet" % split)
    pf = pq.ParquetFile(path)
    wavs, ys, names = [], [], []
    for b in pf.iter_batches(batch_size=512,
                             columns=["audio", "audio_file_name", "key"]):
        raws = C.audio_bytes(b.column("audio"))
        keys = b.column("key").to_pylist()
        fn = b.column("audio_file_name").to_pylist()
        if limit:
            left = limit - len(wavs)
            if left <= 0:
                break
            raws, keys, fn = raws[:left], keys[:left], fn[:left]
        wavs.extend(C.truncate(C.decode_audio(r), max_sec) for r in raws)
        ys.extend(keys)
        names.extend(fn)
    return wavs, np.asarray(ys, dtype=np.int64), names


class FTNet(nn.Module):
    def __init__(self, enc, p_drop=0.2, n_class=2):
        super().__init__()
        self.enc = enc
        self.drop = nn.Dropout(p_drop)
        self.fc = nn.Linear(enc.config.hidden_size, n_class)

    def forward(self, x, lens):
        out = self.enc(x).last_hidden_state            # (B, T', D)
        flen = self.enc._get_feat_extract_output_lengths(lens)
        tmax = out.shape[1]
        mask = (torch.arange(tmax, device=out.device)[None, :]
                < flen.to(out.device)[:, None]).unsqueeze(-1)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(pooled))


def norm_batch(wavs, device):
    lens = torch.as_tensor([len(w) for w in wavs], dtype=torch.long, device=device)
    mx = int(lens.max())
    x = torch.zeros((len(wavs), mx), dtype=torch.float32, device=device)
    for i, w in enumerate(wavs):
        a = torch.from_numpy(w).to(device)
        x[i, :len(w)] = a
    mu = x.mean(1, keepdim=True)
    sd = x.std(1, keepdim=True) + 1e-7
    return (x - mu) / sd, lens


def eer_of(y, score):
    y = np.asarray(y)
    b, s = score[y == 0], score[y == 1]
    if len(b) == 0 or len(s) == 0:
        return float("nan")
    alls = np.concatenate([b, s])
    is_b = np.concatenate([np.ones(len(b)), np.zeros(len(s))]).astype(bool)
    o = np.argsort(-alls, kind="mergesort")
    lab = is_b[o]
    frr = 1.0 - np.cumsum(lab) / len(b)
    far = np.cumsum(~lab) / len(s)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


def make_batches(lens, batch, rng):
    order = np.argsort(lens, kind="mergesort")
    batches = [order[i:i + batch] for i in range(0, len(order), batch)]
    rng.shuffle(batches)
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default=WAVLM)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dev-limit", type=int, default=6000)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--max-sec", type=float, default=4.0)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--augment", type=float, default=0.0,
                    help="probability of applying channel simulation per utterance")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    print("loading 2019-LA into RAM (max_sec=%.1f) ..." % args.max_sec, flush=True)
    tw, ty, _ = load_split("train", args.max_sec, args.train_limit)
    dw, dy, _ = load_split("validation", args.max_sec, args.dev_limit)
    print("train %d  dev %d  decode %.1f min" % (len(tw), len(dw), (time.time() - t0) / 60),
          flush=True)
    tlens = np.array([len(w) for w in tw])

    from transformers import AutoModel
    enc = AutoModel.from_pretrained(args.enc, trust_remote_code=False)
    for p in enc.feature_extractor.parameters():      # conv front-end stays frozen
        p.requires_grad_(False)
    net = FTNet(enc).to(device)

    head_params = list(net.fc.parameters())
    enc_params = [p for n, p in net.named_parameters()
                  if p.requires_grad and not n.startswith("fc.")]
    print("trainable: enc %.1f M  head %.3f M"
          % (sum(p.numel() for p in enc_params) / 1e6,
             sum(p.numel() for p in head_params) / 1e6), flush=True)

    n_b = int((ty == 0).sum())
    n_s = int((ty == 1).sum())
    w = torch.tensor([len(ty) / (2.0 * max(n_b, 1)), len(ty) / (2.0 * max(n_s, 1))],
                     dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr_enc},
                             {"params": head_params, "lr": args.lr_head}],
                            weight_decay=args.wd)
    steps_per_epoch = max(1, len(tw) // (args.batch * args.accum))
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) *
        max(0.0, 0.5 * (1.0 + np.cos(np.pi * min(1.0, s / max(1, total))))))
    use_amp = (device == "cuda") and not args.no_amp

    yt = torch.from_numpy(ty).to(device)
    best = {"eer": 1e9, "epoch": -1, "state": None}
    hist = []
    for ep in range(1, args.epochs + 1):
        net.train()
        te = time.time()
        batches = make_batches(tlens, args.batch, rng)
        opt.zero_grad(set_to_none=True)
        run_loss, seen = 0.0, 0
        for bi, idx in enumerate(batches):
            wavs = [tw[i] for i in idx]
            if args.augment > 0:
                wavs = [C.augment_channel(w, rng) if rng.random() < args.augment else w
                        for w in wavs]
            x, lens = norm_batch(wavs, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = net(x, lens)
                loss = crit(logits, yt[idx]) / args.accum
            loss.backward()
            run_loss += float(loss) * args.accum * len(idx)
            seen += len(idx)
            if (bi + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(enc_params + head_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if bi % 200 == 0:
                el = time.time() - te
                print("  ep%d %d/%d  loss %.4f  %.1f utt/s  %.1f min"
                      % (ep, seen, len(tw), run_loss / max(seen, 1), seen / max(el, 1e-9),
                         el / 60), flush=True)
        # ---- dev check
        net.eval()
        srows = []
        with torch.no_grad():
            dlens = np.array([len(w) for w in dw])
            for idx in make_batches(dlens, args.batch * 2, rng):
                x, lens = norm_batch([dw[i] for i in idx], device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    lg = net(x, lens)
                sc = (lg[:, 0] - lg[:, 1]).float().cpu().numpy()
                srows.append((idx, sc))
        score = np.zeros(len(dw), dtype=np.float32)
        for idx, sc in srows:
            score[idx] = sc
        eer = eer_of(dy, score) * 100.0
        hist.append({"epoch": ep, "loss": run_loss / max(seen, 1), "dev_eer": eer,
                     "minutes": (time.time() - te) / 60})
        flag = ""
        if best["state"] is None or eer < best["eer"]:
            best = {"eer": eer, "epoch": ep,
                    "state": {k: v.detach().clone() for k, v in net.state_dict().items()}}
            flag = "  *best*"
        print("EPOCH %d  loss %.4f  dev EER %.2f%%  %.1f min%s"
              % (ep, run_loss / max(seen, 1), eer, (time.time() - te) / 60, flag), flush=True)
        torch.save({"state": best["state"], "args": vars(args),
                    "best_epoch": best["epoch"], "best_dev_eer": best["eer"]},
                   os.path.join(args.out, "ckpt.pt"))
        with open(os.path.join(args.out, "ft_log.json"), "w") as f:
            json.dump({"args": vars(args), "history": hist,
                       "best": {"epoch": best["epoch"], "dev_eer": best["eer"]}}, f, indent=1)

    print("best epoch %d  dev EER %.2f%%" % (best["epoch"], best["eer"]))
    print("FT_OK")


if __name__ == "__main__":
    main()
