#!/bin/bash
#SBATCH --job-name=s21g
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/student/u430026290/audio_df_logs/s21g_%A_%a.out
#SBATCH --error=/home/student/u430026290/audio_df_logs/s21g_%A_%a.err
# GPU scoring of one parquet shard with the LFCC+LCNN checkpoint.
# Scores every subset (eval/progress/hidden) because the official evaluation
# package needs the full protocol in the score file.
#   sbatch sc21g.slurm LA             -> array 0-23
#   sbatch sc21g.slurm DF             -> array 0-79
set -euo pipefail
TRACK="$1"; shift
EXTRA="${*:-}"
PY="$HOME/exp/audio_df/venv/bin/python"
cd "$HOME/exp/audio_df/01_code"
export PYTHONUNBUFFERED=1
echo "host $(hostname) date $(date) track $TRACK shard ${SLURM_ARRAY_TASK_ID:-0} extra [$EXTRA]"
$PY score21.py --track "$TRACK" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --subsets eval,progress,hidden \
    --workers "$SLURM_CPUS_PER_TASK" --threads 1 $EXTRA
echo "DONE $(date)"
