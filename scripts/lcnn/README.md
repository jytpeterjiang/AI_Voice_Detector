# scripts/lcnn — LFCC + LCNN 基线

2019 LA 训练、2019 / 2021 评测用的脚本。只用 numpy / scipy / torch / pyarrow / soundfile，
不需要 librosa 或 torchaudio。结果见 [`docs/experiments/la-lcnn-lfcc/`](../../docs/experiments/la-lcnn-lfcc/README.md)。

| 文件 | 作用 |
|---|---|
| `asvlib.py` | LFCC 前端、MFM/LCNN、增广、EER / TPR@FPR |
| `train.py` | 2019 LA 训练、逐 epoch Dev 子集选模、最后跑全量 Dev |
| `score.py` | 用 checkpoint 给 2019 Dev/Eval 分片或攻击清单打分 |
| `score21.py` | 给 ASVspoof 2021 的 parquet 分片打分（逐 4 s 窗口，center / mean 两种聚合） |
| `cc21.py` | 合并 2021 分片分数，核对官方 key 文件的试次覆盖 |
| `parse_metrics.py` | 把官方评测包的日志解析成 JSON |

## 2019

`train.py` 从 `~/datasets/asvspoof2019-la/` 读 parquet（列：`audio`、`key`、`audio_file_name`，
`key` 0 = bonafide / 1 = spoof）。路径不同就改 `DATA` 常量。

```bash
python train.py --epochs 100 --out runs/lcnn_v1
python score.py --ckpt runs/lcnn_v1/ckpt.pt --split eval --out metrics/2019-eval.json
```

## 2021

`score21.py` 读 `~/datasets/asvspoof2021/{la,df}/test-*.parquet`，按官方 key 文件过滤试次，
每个 shard 输出一个 `name <center> <mean>` 文件：

```bash
python score21.py --track LA --shard 0 --subsets eval,progress,hidden --workers 8
python cc21.py --track LA --out runs/eval2021/LA
```

官方评测包要求 score 文件覆盖**全部**试次（LA 181,566 / DF 611,829），只给 `eval` 子集会报
“protocol and score seem to mismatch”，所以这里把三个子集一起打分。
