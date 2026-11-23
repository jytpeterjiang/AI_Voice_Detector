#!/bin/bash
#SBATCH --job-name=s21
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/student/u430026290/audio_df_logs/s21_%A_%a.out
#SBATCH --error=/home/student/u430026290/audio_df_logs/s21_%A_%a.err
# Score one parquet shard with the LFCC+LCNN checkpoint.
#   sbatch sc21.slurm LA        (array 0-23)
#   sbatch sc21.slurm DF        (array 0-79)
#   sbatch sc21.slurm LA --limit 200   (smoke)
set -euo pipefail
TRACK="$1"; shift
EXTRA="${*:-}"
PY="$HOME/exp/audio_df/venv/bin/python"
cd "$HOME/exp/audio_df/01_code"
export PYTHONUNBUFFERED=1
echo "host $(hostname) date $(date) track $TRACK shard ${SLURM_ARRAY_TASK_ID:-0} extra [$EXTRA]"
$PY score21.py --track "$TRACK" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --workers "$SLURM_CPUS_PER_TASK" --threads 2 $EXTRA
echo "DONE $(date)"
