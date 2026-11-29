"""Named LFCC front ends and per-utterance normalisation shared by training and scoring.

Both front ends call gmm.extract_lfcc with its nominal 0-4000 Hz band, 70 filters,
30 ms Hamming frames every 15 ms, a 1024-point FFT and 20 cepstra plus deltas and
delta-deltas. They differ only in the frequency axis of the filter bank:

- lfcc-spafe (default, all archived results): spafe 0.3.3 labels the 513 FFT bins with
  linspace(0, 4000), so at 16 kHz the 70 filters actually cover the real 0-8000 Hz band.
- lfcc-4k: the same 70 filters on the real FFT axis, covering only real 0-4000 Hz.
"""

import la_small_run as baseline
from .normalization import NORMALIZATIONS, STATIC, normalize  # noqa: F401  (re-exported)

FEATURES = {
    "lfcc-spafe": dict(true_band=False),
    "lfcc-4k": dict(true_band=True),
}


def extract(source, features="lfcc-spafe"):
    """Frames x 60 LFCC matrix of one audio file or buffer."""
    return baseline.gmm.extract_lfcc(source, **FEATURES[features]).T
