#!/bin/bash
#SBATCH --job-name=adf_score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=hpcgpu03
#SBATCH --output=/home/student/u430026290/audio_df_logs/%x_%j.out
#SBATCH --error=/home/student/u430026290/audio_df_logs/%x_%j.err

export PYTHONUNBUFFERED=1
cd /home/student/u430026290/exp/audio_df/01_code || exit 3
PY=/home/student/u430026290/exp/audio_df/venv/bin/python
RUN=${RUN:-lcnn_v1}
CKPT=/home/student/u430026290/exp/audio_df/03_runs/$RUN/ckpt.pt
OUTDIR=/home/student/u430026290/exp/audio_df/04_figs/metrics
mkdir -p "$OUTDIR"

echo "host: $(hostname)  date: $(date)"
ls -l "$CKPT" || exit 3

echo "=== in-domain eval split ==="
$PY score.py --ckpt "$CKPT" --split eval --out "$OUTDIR/in_domain.json"

echo "=== S3 attack ladder ==="
$PY score.py --ckpt "$CKPT" \
  --manifest /home/student/u430026290/exp/audio_df/02_data/attacks/manifest.json \
  --out "$OUTDIR/attacks.json"

echo "=== done ==="
