"""LCNN on the lfcc-4k + CMVN features of the archived LFCC-GMM configuration.

prepare / check-cache build or check float32 feature caches and run in the GMM
environment. train / score need only numpy and torch (CUDA, Apple MPS or CPU). 2021 metrics
come from la2021_verify.py --write on the score file written by score, as for the GMM.

Run layout (mirrors docs/experiments/<set>/): <run>/results/{train,dev}.txt,
<run>/results/lcnn-seed-<seed>/{params.npz,summary.json,scores.txt,history.csv},
<run>/la2021/lcnn-seed-<seed>/scores.txt.gz and <run>/checkpoints/ for resuming.

seed runs train, the 2021 score and the 2021 metrics for one seed and collects the files to
hand back in <run>/handback/ (see lcnn/handback.py).
"""

import argparse
import json
import sys
from pathlib import Path

DEFAULTS = dict(frames=400, batch_size=64, lr=3e-4, lr_step=10, lr_gamma=0.5, epochs=50,
                patience=10, select="progress", class_weight="balanced", dropout=0.7,
                eval_batch_frames=51200, train_limit=None)


def add_caches(command, la2021_required):
    command.add_argument("--data-root", type=Path, required=True, help="Extracted 2019 LA directory")
    command.add_argument("--train-cache", type=Path, required=True,
                         help="2019 cache with groups bonafide and spoof")
    command.add_argument("--dev-cache", type=Path,
                         help="2019 cache with group dev, default --train-cache")
    command.add_argument("--la2021-cache", type=Path, required=la2021_required, help="2021 LA cache")
    command.add_argument("--keys", type=Path, required=la2021_required,
                         help="Official keys directory containing LA/")


def add_training(command):
    command.add_argument("--dev-codec-cache", type=Path, help="Optional codec copy of 2019 Dev (group dev)")
    command.add_argument("--run-dir", type=Path, required=True)
    command.add_argument("--device", default="auto", help="auto (cuda, mps, cpu), cuda, cuda:1, mps or cpu")
    command.add_argument("--resume", action="store_true", help="Continue from checkpoints/<name>/last.pt")
    for key, value in DEFAULTS.items():
        kind = {float: float, str: str}.get(type(value), int)
        extra = {"choices": ("progress", "dev", "dev-codec")} if key == "select" else (
            {"choices": ("balanced", "none")} if key == "class_weight" else {})
        command.add_argument("--" + key.replace("_", "-"), type=kind, default=value, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    prep = commands.add_parser("prepare", help="Extract float32 lfcc-4k caches from the original audio")
    prep.add_argument("--data-root", type=Path, help="Extracted 2019 LA directory")
    prep.add_argument("--audio-dir", type=Path, help="2021 LA eval FLAC directory")
    prep.add_argument("--keys", type=Path, help="Official keys directory containing LA/")
    prep.add_argument("--out", type=Path, required=True, help="New cache directory")
    prep.add_argument("--workers", type=int, default=6)
    prep.add_argument("--limit", type=int, help="First N utterances per group (tests only)")

    check = commands.add_parser("check-cache", help="Compare sampled cached utterances with fresh extraction")
    check.add_argument("--cache", type=Path, required=True)
    check.add_argument("--data-root", type=Path, help="2019 LA directory (2019 cache)")
    check.add_argument("--audio-dir", type=Path, help="2021 FLAC directory (2021 cache)")
    check.add_argument("--keys", type=Path, help="Keys directory (2021 cache)")
    check.add_argument("--groups", nargs="+", default=["bonafide", "spoof", "dev"])
    check.add_argument("--count", type=int, default=20, help="Random utterances per group")

    train = commands.add_parser("train", help="Train, select and export LCNN seeds")
    add_caches(train, la2021_required=False)
    train.add_argument("--seed", type=int, nargs="+", default=[42])
    add_training(train)

    one = commands.add_parser("seed", help="Train one seed, score all 2021 LA trials, write metrics "
                              "and collect <run>/handback/ (for runs on other machines)")
    add_caches(one, la2021_required=True)
    one.add_argument("--seed", type=int, required=True)
    add_training(one)

    score = commands.add_parser("score", help="Score 2019 Dev or all 181,566 2021 LA trials")
    score.add_argument("--model", type=Path, required=True, help="<run>/results/lcnn-seed-<seed>")
    score.add_argument("--split", choices=("dev", "la2021"), required=True)
    score.add_argument("--cache", type=Path, required=True)
    score.add_argument("--data-root", type=Path, help="2019 LA directory (--split dev)")
    score.add_argument("--keys", type=Path, help="Keys directory (--split la2021)")
    score.add_argument("--output", type=Path, required=True, help="New score file")
    score.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.command == "prepare":
        from lcnn import cache

        if args.data_root:
            cache.prepare_2019(args.data_root, args.out, args.workers, args.limit)
        elif args.audio_dir and args.keys:
            cache.prepare_2021(args.audio_dir, args.keys, args.out, args.workers, args.limit)
        else:
            parser.error("prepare needs --data-root (2019) or --audio-dir and --keys (2021)")
        return
    if args.command == "check-cache":
        from lcnn import cache

        if args.data_root:
            report = cache.check_2019(args.cache, args.data_root, args.count, groups=args.groups)
        elif args.audio_dir and args.keys:
            report = cache.check_2021(args.cache, args.audio_dir, args.keys, args.count)
        else:
            parser.error("check-cache needs --data-root (2019) or --audio-dir and --keys (2021)")
        print(json.dumps(report, indent=2))
        if not all(r["bitwise_equal"] for r in report.values()):
            sys.exit("Cached features differ from fresh extraction rounded to float32")
        return

    from lcnn import data, train as trainer

    device = trainer.pick_device(args.device)
    if args.command in ("train", "seed"):
        seeds = args.seed if args.command == "train" else [args.seed]
        hyper = {key: getattr(args, key) for key in DEFAULTS}
        if args.select == "progress" and not (args.la2021_cache and args.keys):
            parser.error("--select progress needs --la2021-cache and --keys")
        if len(set(seeds)) != len(seeds) or args.frames < 16:
            parser.error("Supply each seed once and --frames >= 16")
        if args.command == "seed":
            import la2021_verify  # noqa: F401  (pandas, matplotlib: fail before training, not after)
            from lcnn import handback
        log = lambda *a: print(*a, flush=True)  # noqa: E731
        inputs = trainer.Inputs(args.data_root, args.train_cache, args.dev_cache or args.train_cache,
                                args.la2021_cache, args.keys, args.dev_codec_cache, args.train_limit)
        print("device", device, "train utterances", len(inputs.train),
              "selection sets", {k: len(v) for k, v in inputs.sets.items()}, flush=True)
        for seed in seeds:
            folder = trainer.run(args.run_dir, seed, inputs, hyper, device, args.resume, log=log)
        if args.command == "seed":
            scores = args.run_dir / "la2021" / folder.name / "scores.txt.gz"
            if not scores.exists():
                handback.score_la2021(folder, args.la2021_cache, args.keys, scores, device)
                log("wrote", data.LA2021_TRIALS, "scores to", scores)
            handback.collect(args.run_dir, args.seed, args.keys, hyper == DEFAULTS, log=log)
        return

    if args.output.exists():
        parser.error(f"{args.output} exists")
    model, summary = trainer.load_model(args.model, device)
    if args.split == "dev":
        if not args.data_root:
            parser.error("--split dev needs --data-root")
        rows = data.read_protocol_2019(data.protocol_2019(args.data_root, "dev"))
        group = data.check_2019(data.open_group(args.cache, "dev"), rows)
    else:
        if not args.keys:
            parser.error("--split la2021 needs --keys")
        group = data.check_2021(data.open_group(args.cache), data.read_trials_2021(args.keys))
    scores = trainer.score_group(model, group, summary["frames"], summary["eval_batch_frames"], device)
    if args.split == "dev":
        data.write_dev_scores(args.output, group.ids, scores)
        print("Dev EER %.6f%%" % data.eer(scores, group.labels)[0])
    else:
        data.write_2021_scores(args.output, group.ids, scores)
    print("wrote", len(scores), "scores to", args.output)


if __name__ == "__main__":
    main()
