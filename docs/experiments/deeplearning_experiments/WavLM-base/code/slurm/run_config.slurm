#!/bin/bash
#SBATCH --job-name=adfssl_cfg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=hpcgpu03
#SBATCH --output=/home/student/u430026290/adf-ssl_logs/%x_%j.out
#SBATCH --error=/home/student/u430026290/adf-ssl_logs/%x_%j.err
#
# One complete config, end to end: features -> MLP head -> 24 shards -> official metrics.
#
#   RUN=L9_Pms LAYER=9 POOL=meanstd sbatch run_config.slurm
#   RUN=L12_aug2 LAYER=12 AUG=2 sbatch run_config.slurm
#
# Env: RUN (required) LAYER POOL EXTRA AUG EPOCHS HIDDEN BATCH

set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PROJ=/home/student/u430026290/exp/adf-ssl
PY=/home/student/u430026290/exp/audio_df/venv/bin/python
EVALPY="$PROJ/venv/bin/python"
EVALPKG=/home/student/u430026290/exp/adf-conformer/05_slurm/eval-package
KEYS=/home/student/u430026290/datasets/asvspoof2021/keys/keys

RUN=${RUN:?set RUN}
LAYER=${LAYER:--1}
POOL=${POOL:-mean}
EXTRA=${EXTRA:-0}
AUG=${AUG:-0}
EPOCHS=${EPOCHS:-40}
HIDDEN=${HIDDEN:-256}
BATCH=${BATCH:-256}

FEATS="$PROJ/02_data/feats"
mkdir -p "$FEATS" "$PROJ/03_runs/$RUN" "$PROJ/03_runs/$RUN/eval2021/LA"
cd "$PROJ/01_code"

echo "=== config RUN=$RUN layer=$LAYER pool=$POOL extra=$EXTRA aug=$AUG  host=$(hostname) $(date)"
$PY - <<'EOF'
import torch
if not torch.cuda.is_available():
    raise SystemExit(3)
print("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
EOF

echo "=== 1/5 features train"
$PY featurize_train.py --split train --layer "$LAYER" --pool "$POOL" \
    --extra "$EXTRA" --aug "$AUG" --out "$FEATS/tr_$RUN.npz"
echo "=== 2/5 features dev"
$PY featurize_train.py --split validation --layer "$LAYER" --pool "$POOL" \
    --extra "$EXTRA" --out "$FEATS/dv_$RUN.npz"
echo "=== 3/5 train head"
$PY train_mlp.py --train "$FEATS/tr_$RUN.npz" --dev "$FEATS/dv_$RUN.npz" \
    --out "$PROJ/03_runs/$RUN" --epochs "$EPOCHS" --hidden "$HIDDEN" --batch "$BATCH" \
    --layer "$LAYER" --pool "$POOL" --extra "$EXTRA"
echo "=== 4/5 score 24 shards (encoder loaded once)"
$PY score21_ssl.py --shards all --ckpt "$PROJ/03_runs/$RUN/ckpt.pt" \
    --out "$PROJ/03_runs/$RUN/eval2021/LA"
$EVALPY cc21.py --track LA --out "$PROJ/03_runs/$RUN/eval2021/LA"
echo "=== 5/5 official metrics"
cd "$EVALPKG"
$EVALPY main.py --cm-score-file "$PROJ/03_runs/$RUN/eval2021/LA/scores_21LA.txt" \
    --track LA --subset eval --metadata "$KEYS" \
    > "$PROJ/03_runs/$RUN/eval2021/LA/metrics_21LA.log" 2>&1
$EVALPY "$PROJ/01_code/parse_metrics.py" \
    --log "$PROJ/03_runs/$RUN/eval2021/LA/metrics_21LA.log" \
    --out "$PROJ/03_runs/$RUN/eval2021/LA/metrics_21LA.json" --track LA
echo "ALL_OK $RUN"
