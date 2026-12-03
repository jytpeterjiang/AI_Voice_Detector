# 旧特征 LFCC-GMM 在 2021 LA 上的首次评测

用旧特征（`lfcc-spafe`，不归一化）、在完整 2019 LA Train 上训练的 K=128、256、512 三个冻结 GMM，对 2021 LA 全部 181,566 条试验打分，再按官方评测包计算 eval 子集（148,176 条，真人 14,816、伪造 133,360）的指标。模型不在本目录，来自 [../la-full-k-grid/results/](../la-full-k-grid/results/)（种子 42，每个 K 一个目录）。

## 目录内容

- `k-128/`、`k-256/`、`k-512/`：对应 K 的 2021 结果。
  - `scores.txt.gz`：181,566 条逐条分数，按官方协议顺序排列，含 progress 和 hidden 子集。
  - `metrics.json`：eval 汇总（EER、min t-DCF、eval EER 阈值、误拒/误接收条数、模型 SHA-256）。
  - `conditions.csv`：各攻击 × 编解码条件的 EER 与 min t-DCF。
  - `errors.csv.gz`：eval EER 阈值下的误判试验。
  - `verification.json`：独立复算的数值，以及沿用 2019 Dev 阈值时 eval 的误拒和误接收。
- `official/`：组织方发布的 LFCC-GMM 分数文件的复算结果，只有 `metrics.json` 和 `conditions.csv`。不是本项目训练所得。
- `pcm-audit.json`：2021 音频 PCM 核验记录（181,566 条的解码来源统计、其中 19,839 条文件的分数在核验后发生变化、核验前后三个 K 的 EER 与 min t-DCF）。
- `pcm-manifest.csv.gz`：逐条记录 `trial`、`decoder`、`samples`、`pcm_md5`。

## 结果

| 系统 | eval EER % | min t-DCF |
|---|---:|---:|
| 旧特征，K=128 | 30.16 | 0.8040 |
| 旧特征，K=256 | 28.98 | 0.8301 |
| 旧特征，K=512 | 33.52 | 0.8875 |
| 组织方 LFCC-GMM（分数文件复算） | 19.30 | 0.5758 |

数字取自各目录的 `metrics.json`。

这三个模型在 2019 Dev 上的 EER 为 0 或接近 0，到 2021 eval 上升到约 29–34%，开发集表现不能代表跨年鲁棒性。修正频带并加逐句归一化后的结果见 [../la2021-lfcc-4k-cmvn/README.md](../la2021-lfcc-4k-cmvn/README.md)。

## 复算

在仓库根目录运行，`KEYS` 为官方 keys 目录（其下含 `LA/`）。不带 `--results` 时默认复算本目录的三个 K 和 `official/`；下面写成显式路径：

```sh
D=docs/experiments/la2021-lfcc-gmm
python scripts/la2021_verify.py --keys "$KEYS" \
  --results "$D/k-128" "$D/k-256" "$D/k-512" "$D/official"
```
