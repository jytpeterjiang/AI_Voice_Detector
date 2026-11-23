#!/bin/bash
#SBATCH --job-name=adfssl_sc21
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --array=0-23%2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=hpcgpu03
#SBATCH --output=/home/student/u430026290/adf-ssl_logs/%x_%A_%a.out
#SBATCH --error=/home/student/u430026290/adf-ssl_logs/%x_%A_%a.err
#
# Score the 2021-LA parquet shards with the frozen-SSL + MLP system.
# One task per shard; the account can hold 2 GPUs, so %2 is honest.
#   sbatch score21.slurm
#   sbatch --array=0 score21.slurm LIMIT=200     # smoke

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
PROJ=/home/student/u430026290/exp/adf-ssl
cd "$PROJ/01_code" || exit 3
PY=/home/student/u430026290/exp/audio_df/venv/bin/python

RUN=${RUN:-wavlm_mlp_v1}
echo "host: $(hostname)  date: $(date)  shard: $SLURM_ARRAY_TASK_ID"
$PY score21_ssl.py \
  --shard "$SLURM_ARRAY_TASK_ID" \
  --ckpt "$PROJ/03_runs/$RUN/ckpt.pt" \
  --out "$PROJ/03_runs/eval2021/LA" \
  --batch "${BATCH:-32}" \
  --limit "${LIMIT:-0}"
echo "exit code: $?"
