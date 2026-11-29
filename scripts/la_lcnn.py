"""LCNN on the lfcc-4k + CMVN features of the archived LFCC-GMM configuration.

prepare / check-cache build or check float32 feature caches and run in the GMM
environment. train / score need only numpy and torch (CUDA, Apple MPS or CPU). 2021 metrics
come from la2021_verify.py --write on the score file written by score, as for the GMM.

Run layout (mirrors docs/experiments/<set>/): <run>/results/{train,dev}.txt,
<run>/results/lcnn-seed-<seed>/{params.npz,summary.json,scores.txt,history.csv},
<run>/la2021/lcnn-seed-<seed>/scores.txt.gz and <run>/checkpoints/ for resuming.

seed runs train, the 2021 score and the 2021 metrics for one seed and collects the files to
hand back in <run>/handback/ (see lcnn/handback.py).

Training-only augmentation, off by default (off, training is that of the plain recipe bit for
bit): --codec-aug-cache and --codec-aug-p replace Train utterances by their codec copy, which
prepare-codec builds from the 2019 audio with ffmpeg and check-codec-cache checks; --time-masks,
--time-mask-max, --ceps-masks and --ceps-mask-max add masks. CODEC_MASK is the archived recipe
la2021-lfcc-4k-cmvn-lcnn-codec-mask.
"""

import argparse
import json
import sys
from pathlib import Path

DEFAULTS = dict(frames=400, batch_size=64, lr=3e-4, lr_step=10, lr_gamma=0.5, epochs=50,
                patience=10, select="progress", class_weight="balanced", dropout=0.7,
                eval_batch_frames=51200, train_limit=None)
AUGMENT = dict(codec_aug_p=0.0, time_masks=0, time_mask_max=0, ceps_masks=0, ceps_mask_max=0)  # off
CODEC_MASK = dict(codec_aug_p=0.5, time_masks=2, time_mask_max=40, ceps_masks=2, ceps_mask_max=3)
REFERENCE = Path(__file__).resolve().parents[1] / "docs/experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/codec-cache.json"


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
    aug = command.add_argument_group("training-only augmentation (all off by default)")
    aug.add_argument("--codec-aug-cache", type=Path,
                     help="Codec copy of 2019 Train (prepare-codec), needed when --codec-aug-p > 0")
    aug.add_argument("--codec-aug-p", type=float, default=AUGMENT["codec_aug_p"],
                     help="Probability per utterance and epoch of training on its codec copy")
    aug.add_argument("--time-masks", type=int, default=AUGMENT["time_masks"], help="Time masks per example")
    aug.add_argument("--time-mask-max", type=int, default=AUGMENT["time_mask_max"],
                     help="Widest time mask in frames")
    aug.add_argument("--ceps-masks", type=int, default=AUGMENT["ceps_masks"],
                     help="Cepstral masks per example (static, delta and delta-delta together)")
    aug.add_argument("--ceps-mask-max", type=int, default=AUGMENT["ceps_mask_max"],
                     help="Widest cepstral mask in coefficients (of 20)")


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

    codec = commands.add_parser("prepare-codec", help="Build the codec copy of 2019 Train with ffmpeg "
                                "(for --codec-aug-cache)")
    codec.add_argument("--data-root", type=Path, required=True, help="Extracted 2019 LA directory")
    codec.add_argument("--out", type=Path, required=True, help="New cache directory")
    codec.add_argument("--workers", type=int, default=6)
    codec.add_argument("--limit", type=int, help="First N utterances per group (tests only)")
    codec.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable, default from PATH")

    check_codec = commands.add_parser("check-codec-cache", help="Check a codec copy of 2019 Train against "
                                      "the protocol, the plan, fresh encodes and the archived fingerprint")
    check_codec.add_argument("--cache", type=Path, required=True)
    check_codec.add_argument("--data-root", type=Path, required=True, help="2019 LA directory with audio")
    check_codec.add_argument("--train-cache", type=Path, help="Original 2019 cache: compare frame counts")
    check_codec.add_argument("--count", type=int, default=20, help="Random utterances per group")
    check_codec.add_argument("--ffmpeg", default="ffmpeg")
    check_codec.add_argument("--reference", type=Path, default=REFERENCE,
                             help="Fingerprint to compare with (default: the archived one)")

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
    if args.command == "prepare-codec":
        from lcnn import codec

        meta = codec.prepare(args.data_root, args.out, args.workers, args.limit, args.ffmpeg)
        print(json.dumps(meta["codec_copy"], indent=2))
        return
    if args.command == "check-codec-cache":
        from lcnn import codec

        reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference.is_file() else None
        report = codec.check(args.cache, args.data_root, args.count, ffmpeg=args.ffmpeg, reference=reference,
                             train_cache=args.train_cache)
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            sys.exit("The codec copy does not match the Train protocol, the plan or the reference index")
        return

    from lcnn import data, train as trainer

    device = trainer.pick_device(args.device)
    if args.command in ("train", "seed"):
        seeds = args.seed if args.command == "train" else [args.seed]
        hyper = {key: getattr(args, key) for key in DEFAULTS}
        try:
            augment = data.augment_settings({key: getattr(args, key) for key in AUGMENT}, args.frames)
        except ValueError as error:
            parser.error(str(error))
        if (augment["codec_aug_p"] > 0) != (args.codec_aug_cache is not None):
            parser.error("--codec-aug-cache and --codec-aug-p > 0 go together")
        augmenting = augment != AUGMENT
        if args.select == "progress" and not (args.la2021_cache and args.keys):
            parser.error("--select progress needs --la2021-cache and --keys")
        if len(set(seeds)) != len(seeds) or args.frames < 16:
            parser.error("Supply each seed once and --frames >= 16")
        if args.command == "seed":
            import la2021_verify  # noqa: F401  (pandas, matplotlib: fail before training, not after)
            from lcnn import handback
        log = lambda *a: print(*a, flush=True)  # noqa: E731
        inputs = trainer.Inputs(args.data_root, args.train_cache, args.dev_cache or args.train_cache,
                                args.la2021_cache, args.keys, args.dev_codec_cache, args.train_limit,
                                args.codec_aug_cache)
        print("device", device, "train utterances", len(inputs.train),
              "selection sets", {k: len(v) for k, v in inputs.sets.items()},
              *(("augment", augment) if augmenting else ()), flush=True)
        for seed in seeds:
            folder = trainer.run(args.run_dir, seed, inputs, hyper, device, args.resume, log=log,
                                 augment=augment)
        if args.command == "seed":
            scores = args.run_dir / "la2021" / folder.name / "scores.txt.gz"
            if not scores.exists():
                handback.score_la2021(folder, args.la2021_cache, args.keys, scores, device)
                log("wrote", data.LA2021_TRIALS, "scores to", scores)
            recipe = CODEC_MASK if augmenting else AUGMENT
            handback.collect(args.run_dir, args.seed, args.keys, hyper == DEFAULTS and augment == recipe, log=log,
                             set_name=handback.AUGMENTED_SET if augmenting else handback.SET)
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
