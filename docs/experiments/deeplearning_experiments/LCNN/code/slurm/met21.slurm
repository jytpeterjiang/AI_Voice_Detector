#!/bin/bash
#SBATCH --job-name=s21met
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/student/u430026290/audio_df_logs/s21met_%j.out
#SBATCH --error=/home/student/u430026290/audio_df_logs/s21met_%j.err
# Merge shard scores and run the official ASVspoof 2021 evaluation package
# for both pooling variants (centre crop / mean over 4 s windows).
#   sbatch met21.slurm LA
#   sbatch met21.slurm DF
set -euo pipefail
TRACK="$1"
PY="$HOME/exp/audio_df/venv/bin/python"
OUT="$HOME/exp/audio_df/03_runs/eval2021/$TRACK"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$HOME/exp/adf-conformer/pylibs"

echo "host $(hostname) date $(date) track $TRACK"
$PY "$HOME/exp/audio_df/01_code/cc21.py" --track "$TRACK" --out "$OUT"

cd "$HOME/exp/adf-conformer/05_slurm/eval-package"
for POOL in center mean; do
  echo "================ OFFICIAL METRICS 21$TRACK [$POOL] ================"
  $PY main.py --cm-score-file "$OUT/scores_21$TRACK.$POOL.txt" --track "$TRACK" --subset eval \
      --metadata "$HOME/datasets/asvspoof2021/keys/keys" > "$OUT/metrics_21$TRACK.$POOL.log" 2>&1 || true
  grep -E 'Pooled|EER|Error|Traceback' "$OUT/metrics_21$TRACK.$POOL.log" | tail -12 || true
done
echo "METRICS DONE $(date)"
