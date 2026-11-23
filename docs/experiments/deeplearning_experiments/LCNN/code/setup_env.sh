#!/bin/bash
# Build the project venv for the ASVspoof2019 LA LCNN baseline.
# Base interpreter: 3.11.16 from the eq-magnitude env (torch wheels are safest there).
set -x
PY=/home/student/u430026290/exp/eq-magnitude/env/bin/python
VENV=/home/student/u430026290/exp/audio_df/venv
IDX=https://pypi.tuna.tsinghua.edu.cn/simple

$PY -m venv "$VENV" || exit 1
"$VENV/bin/pip" install -q -U pip -i "$IDX"

echo "=== light deps ==="
"$VENV/bin/pip" install -q soundfile numpy scipy tqdm -i "$IDX"
"$VENV/bin/python" -c 'import numpy,scipy,soundfile,sys;print("py",sys.version.split()[0]);print("numpy",numpy.__version__);print("scipy",scipy.__version__);print("soundfile",soundfile.__version__)'

echo "=== torch (large, this is the slow part) ==="
"$VENV/bin/pip" install torch==2.7.0 -i "$IDX"
"$VENV/bin/python" -c 'import torch;print("torch",torch.__version__);print("cuda_build",torch.version.cuda);print("cuda_avail",torch.cuda.is_available())'

echo "=== ALL DONE ==="
