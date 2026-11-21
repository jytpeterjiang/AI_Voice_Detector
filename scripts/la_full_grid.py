"""Train the full ASVspoof 2019 LA K sweep or verify its saved results."""

import argparse
import os
from pathlib import Path

from full_grid.verify import verify

GRID = (2, 4, 8, 16, 32, 64, 128, 256, 512)
# Defaults reproduce the archived grid. See full_grid/features.py.
FEATURES = ("lfcc-spafe", "lfcc-4k")
NORMALIZATIONS = ("none", "cms", "cmvn")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser(
        "train", help="Extract LFCC, fit GMMs and score the full Dev split"
    )
    train.add_argument(
        "--data-root", type=Path, required=True, help="Extracted 2019 LA directory"
    )
    train.add_argument(
        "--run-dir", type=Path, required=True, help="New directory for this run"
    )
    train.add_argument(
        "--backend", choices=("auto", "accelerate", "numpy"), default="auto"
    )
    train.add_argument(
        "--features",
        choices=FEATURES,
        default=FEATURES[0],
        help="lfcc-spafe: archived LFCC, real 0-8000 Hz; lfcc-4k: real 0-4000 Hz",
    )
    train.add_argument(
        "--normalization",
        choices=NORMALIZATIONS,
        default=NORMALIZATIONS[0],
        help="Per-utterance cms or cmvn, recorded with each model",
    )
    check = commands.add_parser(
        "verify", help="Recompute EER and stopping rounds from result files"
    )
    check.add_argument("--results", type=Path, required=True)
    for command in (train, check):
        command.add_argument("--k", type=int, choices=GRID, nargs="+", default=GRID)
        command.add_argument("--seed", type=int, nargs="+", default=[42])
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python -O to enable numerical and protocol checks.")
    if len(set(args.k)) != len(args.k) or len(set(args.seed)) != len(args.seed):
        parser.error("Supply each K and seed once.")
    if args.command == "verify":
        verify(args.results, args.k, args.seed)
        return

    for name in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[name] = "4"
    from full_grid.audio import check_audio
    from full_grid.backend import build_kernel
    from full_grid.prepare import prepare
    from full_grid.train import run

    root = args.run_dir.resolve()
    data = args.data_root.resolve()
    if not (data / "ASVspoof2019_LA_cm_protocols").is_dir():
        parser.error(f"Missing protocol directory under {data}")
    root.mkdir(parents=True, exist_ok=False)
    kernel = build_kernel(args.backend, root)
    prepare(data, root, args.features)
    for k in args.k:
        for seed in args.seed:
            run(root, k, kernel, seed, args.normalization)
    results = root / "results"
    verify(results, args.k, args.seed, write_table=True)
    check_audio(data, results, args.k, args.seed)


if __name__ == "__main__":
    main()
