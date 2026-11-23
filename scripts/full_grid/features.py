"""Named LFCC front ends and per-utterance normalisation shared by training and scoring.

Both front ends call gmm.extract_lfcc with its nominal 0-4000 Hz band, 70 filters,
30 ms Hamming frames every 15 ms, a 1024-point FFT and 20 cepstra plus deltas and
delta-deltas. They differ only in the frequency axis of the filter bank:

- lfcc-spafe (default, all archived results): spafe 0.3.3 labels the 513 FFT bins with
  linspace(0, 4000), so at 16 kHz the 70 filters actually cover the real 0-8000 Hz band.
- lfcc-4k: the same 70 filters on the real FFT axis, covering only real 0-4000 Hz.
"""

import numpy as np

import la_small_run as baseline

FEATURES = {
    "lfcc-spafe": dict(true_band=False),
    "lfcc-4k": dict(true_band=True),
}
NORMALIZATIONS = ("none", "cms", "cmvn")
STATIC = 20  # columns 0-19 are static cepstra, then 20 deltas and 20 delta-deltas


def extract(source, features="lfcc-spafe"):
    """Frames x 60 LFCC matrix of one audio file or buffer."""
    return baseline.gmm.extract_lfcc(source, **FEATURES[features]).T


def normalize(frames, mode="none", starts=(0,)):
    """Per-utterance normalisation of consecutive utterances in a frames x 60 matrix.

    starts holds the first row of each utterance. cms subtracts the utterance mean of
    the 20 static cepstra. cmvn subtracts the utterance mean of all 60 columns and
    divides by the population standard deviation (ddof=0) plus 1e-8.
    """
    if mode == "none":
        return frames
    if mode not in NORMALIZATIONS:
        raise ValueError(f"Unknown normalization {mode}")
    x = np.asarray(frames, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.diff(np.append(starts, len(x)))
    assert starts[0] == 0 and (lengths > 0).all()

    def mean(values):
        return np.repeat(np.add.reduceat(values, starts, axis=0) / lengths[:, None], lengths, axis=0)

    if mode == "cms":
        out = x.copy()
        out[:, :STATIC] -= mean(out[:, :STATIC])
        return out
    out = x - mean(x)
    std = np.sqrt(np.add.reduceat(out * out, starts, axis=0) / lengths[:, None]) + 1e-8
    return out / np.repeat(std, lengths, axis=0)
