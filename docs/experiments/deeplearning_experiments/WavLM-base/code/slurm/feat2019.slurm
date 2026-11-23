#!/bin/bash
#SBATCH --job-name=adfssl_feat19
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=hpcgpu03
#SBATCH --output=/home/student/u430026290/adf-ssl_logs/%x_%j.out
#SBATCH --error=/home/student/u430026290/adf-ssl_logs/%x_%j.err
#
# Frozen WavLM features for ASVspoof 2019-LA train + validation.
#   sbatch feat2019.slurm
#   LIMIT=200 sbatch feat2019.slurm        # smoke

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
PROJ=/home/student/u430026290/exp/adf-ssl
cd "$PROJ/01_code" || exit 3
PY=/home/student/u430026290/exp/audio_df/venv/bin/python

echo "host: $(hostname)  date: $(date)"
$PY - <<'EOF'
import torch
if not torch.cuda.is_available():
    raise SystemExit(3)
print("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
EOF
[ $? -ne 0 ] && exit 3

LIMIT=${LIMIT:-0}
POOL=${POOL:-mean}
for SPLIT in train validation; do
  TAG=$([ "$SPLIT" = "validation" ] && echo dev || echo "$SPLIT")
  $PY featurize_train.py \
    --split "$SPLIT" --pool "$POOL" --limit "$LIMIT" \
    --batch "${BATCH:-32}" \
    --out "$PROJ/02_data/feats/wavlm_${TAG}.npz" || exit 4
done
echo "exit code: $?"
