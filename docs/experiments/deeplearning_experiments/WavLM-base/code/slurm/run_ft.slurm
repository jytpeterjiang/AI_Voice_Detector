#!/bin/bash
#SBATCH --job-name=adfssl_ft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=hpcgpu03
#SBATCH --output=/home/student/u430026290/adf-ssl_logs/%x_%j.out
#SBATCH --error=/home/student/u430026290/adf-ssl_logs/%x_%j.err
#
# Experiment 4: fine-tune WavLM end to end on 2019-LA, then score 2021-LA.
#   RUN=ft_v1 sbatch run_ft.slurm
#   RUN=ft_smoke EPOCHS=1 TRAINLIM=2000 sbatch run_ft.slurm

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

RUN=${RUN:-ft_v1}
EPOCHS=${EPOCHS:-6}
BATCH=${BATCH:-8}
ACCUM=${ACCUM:-2}
LR_ENC=${LR_ENC:-5e-5}
LR_HEAD=${LR_HEAD:-1e-3}
MAXSEC=${MAXSEC:-4.0}
AUGP=${AUGP:-0.0}
TRAINLIM=${TRAINLIM:-0}
DEVLIM=${DEVLIM:-6000}
OUT="$PROJ/03_runs/$RUN"
mkdir -p "$OUT/eval2021/LA"
cd "$PROJ/01_code"

echo "=== ft RUN=$RUN epochs=$EPOCHS batch=$BATCH accum=$ACCUM lr_enc=$LR_ENC  host=$(hostname) $(date)"
$PY - <<'EOF'
import torch
if not torch.cuda.is_available():
    raise SystemExit(3)
print("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
EOF

echo "=== 1/3 fine-tune"
$PY ft_train.py --out "$OUT" --epochs "$EPOCHS" --batch "$BATCH" --accum "$ACCUM" \
    --lr-enc "$LR_ENC" --lr-head "$LR_HEAD" --max-sec "$MAXSEC" --augment "$AUGP" \
    --train-limit "$TRAINLIM" --dev-limit "$DEVLIM"

echo "=== 2/3 score 24 shards (encoder loaded once)"
$PY ft_score21.py --shards all --ckpt "$OUT/ckpt.pt" --out "$OUT/eval2021/LA"
$EVALPY cc21.py --track LA --out "$OUT/eval2021/LA"

echo "=== 3/3 official metrics"
cd "$EVALPKG"
$EVALPY main.py --cm-score-file "$OUT/eval2021/LA/scores_21LA.txt" \
    --track LA --subset eval --metadata "$KEYS" \
    > "$OUT/eval2021/LA/metrics_21LA.log" 2>&1
$EVALPY "$PROJ/01_code/parse_metrics.py" \
    --log "$OUT/eval2021/LA/metrics_21LA.log" \
    --out "$OUT/eval2021/LA/metrics_21LA.json" --track LA
echo "ALL_OK $RUN"
