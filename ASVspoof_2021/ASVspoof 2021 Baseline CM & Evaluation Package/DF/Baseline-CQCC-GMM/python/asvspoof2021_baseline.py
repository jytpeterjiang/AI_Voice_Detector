"""Run the shared LA implementation without requiring symbolic links."""
from pathlib import Path as _Path

_source = (_Path(__file__).resolve().parent / '../../../LA/Baseline-CQCC-GMM/python/asvspoof2021_baseline.py').resolve()
exec(compile(_source.read_bytes(), str(_source), "exec"), globals())
