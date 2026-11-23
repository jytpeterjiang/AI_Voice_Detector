# 真实 0–4 kHz LFCC 与逐句归一化上的 LCNN：使用说明

本目录用于和 [LFCC-GMM 的同配置结果](../la2021-lfcc-4k-cmvn/README.md)并排比较。两者只有分类器不同：输入同为 `lfcc-4k` 60 维 LFCC，逐句做均值方差归一化（`cmvn`），训练集同为完整 2019 LA Train。2021 LA 的指标也由同一个 `la2021_verify.py` 计算。目前只有脚本和测试，**还没有完整训练，也没有结果**。训练完成后，把输出按下文的结构放进本目录，再写结果表。

## 配置

- **输入**：缓存里的 float32 原始 LFCC，与 `full_grid/features.py` 的 `extract(..., "lfcc-4k")` 舍入到 float32 后逐位相同。每条语音先在 float64 下按整句做 `cmvn`，用的是 GMM 路线的同一个 `normalize` 函数，然后转为 float32。
- **定长**：训练时每条语音取 400 帧（6.0 秒）。更长的语音按 `(种子, 轮次)` 随机裁剪，更短的循环重复补足。2019 Train 中 94–98% 的语音不超过 400 帧，大部分会被整句用到。打分不裁剪：短于 400 帧的语音照训练的做法重复到 400 帧，更长的整句使用，只循环补到 16 的倍数，最多补 15 帧。这样四次 2×2 池化不丢帧，批内长度相同、不补零，在 MPS 上需要编译的批形状也少得多。
- **模型**：结构照搬官方 2021 LA LFCC-LCNN 基线（`ASVspoof_2021/.../LA/Baseline-LFCC-LCNN/project/baseline_LA/model.py`），只作参考，不导入其代码。九个卷积层用 MFM 激活，四次 2×2 最大池化，BN 不带仿射参数，dropout 0.7。之后是两层 BLSTM 加残差、时间平均和一个线性输出，共 269,729 个参数。官方前端和 sigmoid 不用，输出 logit，越大越像真人，与 GMM 对数似然比的方向相同。
- **训练**：带 logit 的 BCE，真人为 1，按 Train 的类别比例加权，`pos_weight` = 22800/2580 ≈ 8.84。Adam，学习率 3e-4，每 10 轮减半（与官方基线的 StepLR 相同），批大小 64，最多 50 轮。
- **选模型与早停**：每轮结束后在 eval 模式下给三组数据打分，按 `--select` 指定那组的 EER 保留最好的一轮。连续 10 轮没有改善就停止。默认 `--select progress`，即 2021 LA 的 progress 子集，共 16,464 条，与 eval 子集不重叠。理由如下：
  - 原始 2019 Dev 几乎分不出信道鲁棒性的差别：旧特征 GMM 的 Dev EER 为 0，2021 eval 上却有 30% 左右。
  - GMM 路线选 K 用的就是 progress 子集，LCNN 用同样的信息选轮次，两边的比较才对等。
  - 带编解码副本的 2019 Dev（`--dev-codec-cache`）由仓库外的探索代码生成，本仓库无法重建，所以只记录、不默认采用。

  原始 2019 Dev 的 EER 每轮都会记录，导出模型的 Dev 分数用于确定固定阈值。训练脚本不读取 2021 eval 子集的分数。
- **随机性与续训**：初始权重由种子决定，在 CPU 上生成，不同设备上相同。每轮的样本顺序、裁剪位置和 dropout 只取决于 `(种子, 轮次)`。每轮结束后写检查点，中断后加 `--resume` 从最后一个完成的轮次继续。CPU 上续训与不中断训练的参数逐位相同（单元测试），MPS 上的一次真实数据冒烟运行也逐位相同。CUDA 打开了确定性算法；MPS 不保证逐位可复现。

## 环境

缓存构建、缓存核对和 2021 指标都在 GMM 环境（`ASVspoof_2021/requirements-gmm.txt`）中运行。训练和打分只需要 numpy 和 torch。最简单的做法是在 GMM 环境里再装与机器匹配的 torch，见 `ASVspoof_2021/requirements-lcnn.txt`。代码按 torch 2.13 编写，`--device auto` 依次选择 CUDA、MPS、CPU。

## 步骤

在仓库根目录运行。`LA2019` 为解压后的 2019 LA 目录，`FLAC2021` 为 2021 LA eval 的 FLAC 目录，`KEYS` 为官方 keys 目录（其下含 `LA/`），`CACHE` 和 `RUN` 为仓库外新建的目录。

### 1. 特征缓存

```sh
python scripts/la_lcnn.py prepare --data-root "$LA2019" --out "$CACHE/la2019"
export LA_FLAC_RECOVER="/path/to/la2021_flac_recover"   # 见 la2021_score.py
python scripts/la_lcnn.py prepare --audio-dir "$FLAC2021" --keys "$KEYS" --out "$CACHE/la2021"
```

2019 缓存含 `bonafide`、`spoof`、`dev` 三组，共 2.8 GB。2021 缓存按官方 `trial_metadata.txt` 的顺序存放全部 181,566 条，7.6 GB。2021 音频与 `la2021_score.py` 一样，按 FLAC STREAMINFO 的 MD5 校验 PCM。按已有构建记录估算，6 个进程下 2019 约需 2–5 分钟，2021 约需 5–15 分钟（未实测完整构建）。

已有同格式的缓存（例如探索代码生成的 `lfcc60-4k` 缓存）可以直接使用，不必重新提取。使用前抽样核对：

```sh
python scripts/la_lcnn.py check-cache --cache "$CACHE/la2019" --data-root "$LA2019"
python scripts/la_lcnn.py check-cache --cache "$CACHE/la2021" --audio-dir "$FLAC2021" --keys "$KEYS"
```

每组抽取首、中、末各 1 条，另加 20 条随机语音，从原始音频重新提取后与缓存逐位比较，并核对 ID 与协议顺序。

### 2. 训练

```sh
python scripts/la_lcnn.py train --data-root "$LA2019" --train-cache "$CACHE/la2019" \
  --la2021-cache "$CACHE/la2021" --keys "$KEYS" --run-dir "$RUN" --seed 42 43 44
```

训练集约 1.4 GB，会整体读进内存。输出：

- `$RUN/results/train.txt`、`dev.txt`：2019 协议副本。
- `$RUN/results/lcnn-seed-<种子>/`：`params.npz`（选中轮次的权重，numpy 格式，不含 pickle）、`scores.txt`（2019 Dev 逐条分数）、`history.csv`（每轮损失、各组 EER 和用时）、`summary.json`（全部超参数、选中轮次、Dev EER、缓存与协议的 SHA-256）。
- `$RUN/checkpoints/lcnn-seed-<种子>/`：`last.pt` 和 `best.pt`，约 4 MB，归档时不需要。

已完成的种子会被跳过。中断后用同一条命令加 `--resume` 继续，超参数或缓存不同则拒绝续训。`--device` 可指定 `cuda`、`cuda:1`、`mps` 或 `cpu`。`--train-limit` 只用于冒烟测试。

### 3. 2021 打分与指标

```sh
for seed in 42 43 44; do
  python scripts/la_lcnn.py score --model "$RUN/results/lcnn-seed-$seed" --split la2021 \
    --cache "$CACHE/la2021" --keys "$KEYS" --output "$RUN/la2021/lcnn-seed-$seed/scores.txt.gz"
done
python scripts/la2021_verify.py --keys "$KEYS" --write \
  --results "$RUN/la2021/lcnn-seed-42" "$RUN/la2021/lcnn-seed-43" "$RUN/la2021/lcnn-seed-44"
```

分数文件的格式和顺序与 `la2021_score.py` 相同，`la2021_verify.py --write` 生成的文件也与 GMM 相同：`metrics.json` 含合并 EER 和 min t-DCF，`conditions.csv` 含各攻击 × 编解码条件，`verification.json` 含按 2019 Dev EER 阈值得到的 eval 误拒率和误接收率。`metrics.json` 的 `classifier`、`seed`、`features`、`normalization` 取自模型的 `summary.json`，没有 `k`。`--split dev` 可以用导出的权重重新为 Dev 打分，结果应与训练写出的 `scores.txt` 逐字节相同。

归档时把 `$RUN/results`（不含检查点）和 `$RUN/la2021` 复制到本目录，然后复算：

```sh
D=docs/experiments/la2021-lfcc-4k-cmvn-lcnn
python scripts/la2021_verify.py --keys "$KEYS" \
  --results "$D/la2021/lcnn-seed-42" "$D/la2021/lcnn-seed-43" "$D/la2021/lcnn-seed-44"
```

## 预计耗时

每轮训练 397 批，每批 64 × 400 帧。下表在 torch 2.13.0 上测得：每轮训练由完整 Train 上前 40 批（MPS）或 6 批（CPU）的平均批耗时乘以 397 外推，含数据准备；MPS 的选模型打分和 2021 打分是小子集冒烟运行中的实际用时。

| 设备 | 每轮训练 | 每轮选模型打分 | 全部 2021 打分 | 依据 |
|---|---:|---:|---:|---|
| Apple M4（MPS） | 约 2.3–2.6 分钟 | 约 0.6–0.75 分钟 | 约 2–3 分钟 | 实测（训练为外推） |
| CPU（同机 10 核） | 约 4.8 分钟 | 约 2.8 分钟 | 约 12 分钟 | 由批耗时和 2,485 条 Dev 打分外推 |
| CUDA（8 GB 显存） | 约 0.3–0.6 分钟 | 约 0.2 分钟 | 约 1 分钟 | 估算，未实测 |

在 MPS 上每轮训练加选模型打分合计约 3 分钟。按最多 50 轮计，每个种子最坏约 2.5–3 小时（MPS），在 CPU 上约 6 小时，早停会缩短。MPS 第一轮的打分慢 5–10 秒，用于编译新的批形状。

选模型打分指每轮为 progress（16,464 条）和 2019 Dev（24,844 条）打分，加 `--dev-codec-cache` 时再多 24,844 条。训练和打分时显存占用都在 2 GB 以内，用默认参数 8 GB 显存足够。

## 已验证与未验证

已验证：

- 探索代码生成的 2019 Train/Dev 与 2021 `lfcc60-4k` float32 缓存，抽样后与本仓库的 `lfcc-4k` 提取结果逐位相同，ID 与协议顺序一致。2021 的样本包括需要 `la2021_flac_recover` 恢复 PCM 的文件。`prepare` 在小子集上写出的缓存与已有缓存逐字节相同。
- 分批、定长裁剪和补齐、Dev 与 2021 分数文件的写出，都有单元测试（`tests/test_lcnn_data.py`，不需要 torch）。
- 一个只训练了极少步数的模型给全部 181,566 条 2021 试验打分后，`la2021_verify.py --write` 和复算都能通过，生成了与 GMM 相同的全部指标文件。用修改后的 `la2021_verify.py` 复算已归档的 GMM 结果，数值不变。
- `tests/test_lcnn_model.py` 覆盖前向、批内独立、`params.npz` 往返、CPU 上中断续训与不中断训练逐位相同，以及 Dev 重打分；没有 torch 时整份跳过。

未验证：

- 完整训练和任何 LCNN 指标（完整训练结果尚未产出）；本说明的模型选择和超参数都还没有经过结果检验。
- CUDA 上的运行与耗时（未实测，只有估算）。
- 中断续训在 MPS 上的这次冒烟运行中逐位一致，但不作保证。
