#!/bin/bash
# Dedicated venv for the official ASVspoof2021 evaluation package.
# The training venv (~/exp/audio_df/venv) is shared with another project and
# has no pandas/matplotlib, so we never install into it.
set -e
BASE=/home/student/u430026290/exp/audio_df/venv/bin/python
VENV=/home/student/u430026290/exp/adf-ssl/venv
MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple

if [ ! -x "$VENV/bin/python" ]; then
  "$BASE" -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip -i "$MIRROR"
"$VENV/bin/pip" install -q -i "$MIRROR" numpy pandas matplotlib
"$VENV/bin/python" - <<'EOF'
import numpy, pandas, matplotlib
print("EVALENV_OK", numpy.__version__, pandas.__version__, matplotlib.__version__)
EOF
