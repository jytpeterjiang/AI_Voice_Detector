# LFCC-GMM ASVspoof 2021 baseline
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

h5py is used to cache extracted features; data is compressed in a database (e.g., an <i>lfcc.h5</i> file). 
Yet, at least 12 GB extra storage are to be expected. The caching of features can be easily deactivated.
