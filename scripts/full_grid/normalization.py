"""Per-utterance normalisation shared by the GMM and LCNN routes; needs only numpy."""

import numpy as np

NORMALIZATIONS = ("none", "cms", "cmvn")
STATIC = 20  # columns 0-19 are static cepstra, then 20 deltas and 20 delta-deltas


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
