#!/bin/bash
#SBATCH --job-name=adf_lcnn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=hpcgpu03
#SBATCH --output=/home/student/u430026290/audio_df_logs/%x_%j.out
#SBATCH --error=/home/student/u430026290/audio_df_logs/%x_%j.err

# Usage:
#   sbatch train.slurm                       # full run, defaults below
#   EPOCHS=2 MAXTRAIN=2000 sbatch train.slurm   # smoke test

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
cd /home/student/u430026290/exp/audio_df/01_code || exit 3
PY=/home/student/u430026290/exp/audio_df/venv/bin/python

echo "host: $(hostname)  date: $(date)"
$PY - <<'EOF'
import torch
if not torch.cuda.is_available():
    raise SystemExit(3)
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "device", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
EOF
[ $? -ne 0 ] && exit 3

RUN=${RUN:-lcnn_v1}
$PY train.py \
  --epochs "${EPOCHS:-100}" \
  --batch "${BATCH:-32}" \
  --workers "${WORKERS:-8}" \
  --max-train "${MAXTRAIN:-0}" \
  --dev-sub "${DEVSUB:-5000}" \
  --out /home/student/u430026290/exp/audio_df/03_runs/$RUN

echo "exit code: $?"
