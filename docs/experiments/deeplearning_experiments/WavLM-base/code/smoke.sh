#!/bin/bash
# CPU smoke test of the four new switches + checkpoint plumbing (no GPU needed).
set -e
PY=/home/student/u430026290/exp/audio_df/venv/bin/python
cd /home/student/u430026290/exp/adf-ssl/01_code

echo "=== a: featurize with layer/pool/extra/aug"
$PY featurize_train.py --split train --layer 9 --pool meanstd --extra 1 --aug 1 \
    --limit 120 --out /tmp/sm_a.npz 2>&1 | tail -3
$PY -c "
import numpy as np
d = np.load('/tmp/sm_a.npz')
print('X', d['X'].shape, 'y', np.unique(d['y'], return_counts=True))
print('aug names', d['names'][-2:])
print('extra tail of one row', d['X'][0, -7:])
"

echo "=== b: head records front-end provenance in the checkpoint"
$PY train_mlp.py --train ~/exp/adf-ssl/02_data/feats/wavlm_train.npz \
    --dev ~/exp/adf-ssl/02_data/feats/wavlm_dev.npz --out /tmp/sm_b \
    --epochs 2 --layer 9 --pool meanstd --extra 1 2>&1 | tail -2
$PY -c "
import torch
c = torch.load('/tmp/sm_b/ckpt.pt', weights_only=False)
a = c['args']
print('provenance', a['layer'], a['pool'], a['extra'], 'dim', c['pool_dim'])
"

echo "=== c: scoring falls back to the v1 defaults for an old checkpoint"
$PY score21_ssl.py --shard 0 --ckpt ~/exp/adf-ssl/03_runs/wavlm_mlp_v1/ckpt.pt \
    --out /tmp/sm_c --limit 60 2>&1 | tail -3
wc -l /tmp/sm_c/scores/shard-000.txt
head -2 /tmp/sm_c/scores/shard-000.txt
echo SMOKE_OK
