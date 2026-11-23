#!/bin/bash
#SBATCH --job-name=adf_attack
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=hpcgpu03
#SBATCH --output=/home/student/u430026290/audio_df_logs/%x_%j.out
#SBATCH --error=/home/student/u430026290/audio_df_logs/%x_%j.err

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/home/student/u430026290/.cache/huggingface
export COQUI_TOS_AGREED=1
cd /home/student/u430026290/exp/audio_df/01_code || exit 3
PY=/home/student/u430026290/exp/audio_df/venv/bin/python

echo "host: $(hostname)  date: $(date)"
$PY - <<'EOF'
import torch
print("torch", torch.__version__, "cuda_ok", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF

$PY attack.py --out /home/student/u430026290/exp/audio_df/02_data/attacks \
  --speakers "${SPEAKERS:-3}" --n-text "${NTEXT:-20}" --n-real "${NREAL:-60}"
echo "exit code: $?"
