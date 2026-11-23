#!/bin/bash
#SBATCH --job-name=adfssl_mlp
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/student/u430026290/adf-ssl_logs/%x_%j.out
#SBATCH --error=/home/student/u430026290/adf-ssl_logs/%x_%j.err
#
# Fit the Pooling+MLP head on frozen features.  Seconds, not hours.
#   sbatch train_mlp.slurm

export PYTHONUNBUFFERED=1
PROJ=/home/student/u430026290/exp/adf-ssl
cd "$PROJ/01_code" || exit 3
PY=/home/student/u430026290/exp/audio_df/venv/bin/python

RUN=${RUN:-wavlm_mlp_v1}
echo "host: $(hostname)  date: $(date)"
$PY train_mlp.py \
  --train "$PROJ/02_data/feats/wavlm_train.npz" \
  --dev "$PROJ/02_data/feats/wavlm_dev.npz" \
  --out "$PROJ/03_runs/$RUN" \
  --hidden "${HIDDEN:-256}" \
  --epochs "${EPOCHS:-40}" \
  --batch "${BATCH:-256}" \
  --lr "${LR:-2e-3}"
echo "exit code: $?"
