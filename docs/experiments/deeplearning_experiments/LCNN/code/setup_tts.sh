#!/bin/bash
# Install Coqui TTS (zero-shot XTTS-v2) into the project venv.
# The cluster cannot reach huggingface.co, so everything goes through hf-mirror.
set -x
VENV=/home/student/u430026290/exp/audio_df/venv
IDX=https://pypi.tuna.tsinghua.edu.cn/simple
export HF_ENDPOINT=https://hf-mirror.com

"$VENV/bin/pip" install -q coqui-tts -i "$IDX"
"$VENV/bin/pip" show coqui-tts | head -3
"$VENV/bin/python" -c 'import TTS; print("TTS", TTS.__version__)'

echo "=== pulling XTTS-v2 weights via hf-mirror ==="
export HF_HUB_CACHE=/home/student/u430026290/.cache/huggingface/hub
"$VENV/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("coqui/XTTS-v2",
                      allow_patterns=["*.json", "*.pth", "*.model", "vocab.json",
                                      "config.json", "*.wav"],
                      local_dir=os.path.expanduser("~/tts_models/XTTS-v2"),
                      max_workers=8)
print("weights at", p)
PY
echo "=== ALL DONE ==="
