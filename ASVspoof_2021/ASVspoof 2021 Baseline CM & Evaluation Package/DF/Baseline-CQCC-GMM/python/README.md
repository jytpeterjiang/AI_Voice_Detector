# CQCC-GMM ASVspoof 2021 baseline
By Andreas Nautsch, EURECOM, 2021
<hr/>
## Run baseline
To train a GMM:
```bash
python asvspoof2021_baseline.py
```

To score files:
```bash
python gmm_scoring_asvspoof21.py
```

## Installation
From the repository root, create an isolated Python environment, then install
`ASVspoof_2021/requirements-gmm.txt`. The regression suite was tested with
CPython 3.13.7; use the pinned spafe version because its filter-bank API matters.

```bash
python -m pip install -r ASVspoof_2021/requirements-gmm.txt
```

See [the validation and setup notes](../../../../GMM_VALIDATION.md) before running.
Set `db_folder` in the training/scoring entries and run them from this directory.

h5py is used to cache extracted features; data is compressed in a database (<i>cqcc-la-df-v3.h5</i> for LA/DF, <i>cqcc-pa-v3.h5</i> for PA).
Yet, at least 12 GB extra storage are to be expected. The caching of features can be easily deactivated.

## Runtime performance (poor)
The CQCC library is not optimised for runtime speed. It takes a while (e.g., 3s per audio). The purpose of this code is to demonstrate only; there is no optimisation of spectral density estimation, among others.

## Shout out
Thanks to Shentong Mo for converting our Matlab scripts and the two underlying toolboxes to Python!

https://stonemo.github.io

https://github.com/stoneMo/ASVspoof

CQCC uses the official 2021 track parameters (B=12, fmin=62.5 Hz, fmax=4 kHz for LA/DF and 8 kHz for PA), 60 ZsdD coefficients, and a delta half-window of 3. Model/checkpoint names now include `_v3`; retrain instead of renaming old artifacts. Parameter/formula checks do not establish numerical equivalence to MATLAB; see the validation notes above.
