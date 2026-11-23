"""Run the shared LA implementation without requiring symbolic links."""
from pathlib import Path as _Path

_source = (_Path(__file__).resolve().parent / '../../../LA/Baseline-CQCC-GMM/python/gmm.py').resolve()
exec(compile(_source.read_bytes(), str(_source), "exec"), globals())

# The official PA baseline uses 8 kHz; LA/DF use 4 kHz.
CQCC_CONFIG = dict(CQCC_CONFIG, fmax=8000)
CQCC_CACHE_FILE = 'cqcc-pa-v3.h5'
