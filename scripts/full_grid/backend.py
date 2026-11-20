"""Blockwise diagonal Gaussian E-step with the same float64 sufficient statistics."""

import ctypes
from pathlib import Path
import subprocess
import sys

import numpy as np


def build_kernel(backend, run_dir):
    if backend == "auto":
        backend = "accelerate" if sys.platform == "darwin" else "numpy"
    if backend == "numpy":
        return None
    if sys.platform != "darwin":
        raise ValueError("Apple Accelerate requires macOS. Use --backend numpy.")
    library = run_dir / "expectation.dylib"
    source = Path(__file__).with_name("expectation.cpp")
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-O3",
            "-std=c++17",
            "-dynamiclib",
            str(source),
            "-framework",
            "Accelerate",
            "-o",
            str(library),
        ],
        check=True,
    )
    kernel = ctypes.CDLL(str(library)).expectation
    ptr = ctypes.c_void_p
    kernel.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr, ptr, ptr]
    kernel.restype = ctypes.c_int
    return kernel


def evaluate_blocks(features, coefficients, likelihood, statistics, kernel):
    if kernel is not None:
        kernel(
            features.ctypes.data,
            *features.shape,
            len(coefficients),
            coefficients.ctypes.data,
            statistics.ctypes.data if statistics is not None else None,
            likelihood.ctypes.data,
        )
        return

    if statistics is not None:
        statistics.fill(0)
    for start in range(0, len(features), 2048):
        block = features[start : start + 2048]
        weighted = block @ coefficients.T
        maximum = weighted.max(axis=1)
        weighted -= maximum[:, None]
        np.exp(weighted, out=weighted)
        sums = weighted.sum(axis=1)
        likelihood[start : start + len(block)] = maximum + np.log(sums)
        if statistics is not None:
            weighted /= sums[:, None]
            statistics += weighted.T @ block
