# 真实 0–4 kHz LFCC 与逐句归一化上的 LCNN：使用说明

本目录用于和 [LFCC-GMM 的同配置结果](../la2021-lfcc-4k-cmvn/README.md)并排比较。两者采用同一前端设计，但缓存精度、训练目标与帧使用方式不同：输入同为 `lfcc-4k` 60 维 LFCC，逐句做均值方差归一化（`cmvn`），训练集同为完整 2019 LA Train。2021 LA 的指标也由同一个 `la2021_verify.py` 计算。目录里已有种子 42、44、45 的完整训练和 2021 LA 评测结果（2021 eval 合并 EER 为 12.93%、14.00%、13.35%，min t-DCF 为 0.4643、0.4938、0.4675，数字取自各自的 `metrics.json`），结果表见下面的「结果」一节，核验结论见[关键节点实验报告](../../PROJECT_EXPERIMENT_REPORT.md)。

## 结果

三个种子（42、44、45）都已跑完，用下面「配置」一节的全部默认参数。种子 42 在 Mac（MPS）上训练，种子 44、45 在 Windows（CUDA）上训练，设备和系统取自各自的 `summary.json`（种子 42 是在记录系统和代码版本之前跑的，没有 `os` 字段）。

| 种子 | 运行设备 | 训练轮数 | 选中轮 | progress EER % | 2019 Dev EER % | 2021 eval EER % | min t-DCF | 指标文件 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 42 | MPS（未记录系统） | 27 | 17 | 11.99 | 4.40 | 12.93 | 0.4643 | [`metrics.json`](la2021/lcnn-seed-42/metrics.json) |
| 44 | CUDA，Windows | 23 | 13 | 12.66 | 3.38 | 14.00 | 0.4938 | [`metrics.json`](la2021/lcnn-seed-44/metrics.json) |
| 45 | CUDA，Windows | 27 | 17 | 12.71 | 3.81 | 13.35 | 0.4675 | [`metrics.json`](la2021/lcnn-seed-45/metrics.json) |
| 平均 | | | | | | 13.43 | 0.4752 | |

三个种子都由连续 10 轮 progress EER 没有改善而早停（`stopped_by` 为 `patience`）。progress EER 是选中轮在 2021 progress 子集上的值，2021 eval 为 eval 子集的合并结果，每个种子只评一次。

下表是 2021 eval 上按信道条件（所有攻击合并）的 EER，数字取自各种子 `conditions.csv` 的 `Pooled` 行：

| 信道条件 | 种子 42 | 种子 44 | 种子 45 | 平均 |
|---|---:|---:|---:|---:|
| none（无编解码） | 10.63% | 11.91% | 11.29% | 11.27% |
| alaw | 12.80% | 13.05% | 13.25% | 13.03% |
| ulaw | 12.57% | 13.16% | 12.94% | 12.89% |
| g722 | 10.59% | 11.67% | 11.71% | 11.32% |
| opus | 10.18% | 11.63% | 11.04% | 10.95% |
| gsm | 15.41% | 15.33% | 13.88% | 14.87% |
| pstn | 15.89% | 16.31% | 15.07% | 15.76% |
| 全部 | 12.93% | 14.00% | 13.35% | 13.43% |

对照（三个种子的 2021 eval 平均 EER / min t-DCF）：

- 本项目 LFCC-GMM 同一前端设计：10.64% / 0.3923，见 [la2021-lfcc-4k-cmvn](../la2021-lfcc-4k-cmvn/README.md)。
- 同一个 LCNN 加编解码副本替换和遮挡：9.62% / 0.3815，见 [la2021-lfcc-4k-cmvn-lcnn-codec-mask](../la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)。
- 官方 LFCC-LCNN 基线：9.26% / 0.3445，由组织方发布的分数文件复算，见 [official-references.json](../../project-closeout/evidence/official-references.json)；组织方只发布了一次运行的分数。

本基线的三种子平均 13.43% / 0.4752，两个指标都高于上面三项。

限定：

- 只有三个种子，不能据此给出方差估计。
- 三个种子不在同一台机器上跑：种子 42 在 MPS 上，种子 44、45 在 Windows 的 CUDA 上（torch 与 Python 版本也不同），不同设备的浮点运算顺序不同，逐种子的差别不能完全归于种子本身。
- 选轮只用 2021 progress 子集，2021 eval 子集不参与选轮，每个种子只评一次。本基线的结构和超参数在出结果之前已经定下；输入前端沿用 LFCC-GMM 路线的选择，那一步的选择过程看过 eval 指标，见[该目录的说明](../la2021-lfcc-4k-cmvn/README.md)。
- 训练损失在选中轮已接近 0：种子 42 第 17 轮为 0.00032，种子 44 第 13 轮为 0.00069，种子 45 第 17 轮为 0.00050（取自各自的 `history.csv`）。模型在训练集上已几乎完全拟合，而 2019 Dev EER 与 2021 eval EER 相差很大。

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
- **随机性与续训**：初始权重由种子决定，在 CPU 上生成，不同设备上相同。每轮的样本顺序、裁剪位置和 dropout 只取决于 `(种子, 轮次)`。每轮结束后写检查点，中断后加 `--resume` 从最后一个完成的轮次继续。CPU 上续训与不中断训练的参数逐位相同（单元测试），MPS 上的一次真实数据冒烟运行也逐位相同。CUDA 打开了确定性算法（`torch.use_deterministic_algorithms(True, warn_only=True)`，cuBLAS 用 `CUBLAS_WORKSPACE_CONFIG=:4096:8`）；MPS 不保证逐位可复现。按 PyTorch 文档，本模型用到的卷积、2×2 最大池化、BLSTM、BCE 和 Adam 在 CUDA 上都有确定性实现。如果某个设备上仍有算子没有确定性实现，训练不会中断，也不会改用别的算法：开始训练前先用一个丢弃的模型试跑一步，把这些算子名打印为 `WARNING`，并写进 `summary.json` 的 `nondeterministic_ops`。这时同一台机器重跑也可能有细微差别。`summary.json` 还记录设备类型、操作系统、Python 与 torch 版本和代码提交号（`device`、`os`、`python`、`torch`、`commit`、`scripts_modified`），不记录主机名、用户名和绝对路径。

## 环境

缓存构建、缓存核对和 2021 指标都在 GMM 环境（`ASVspoof_2021/requirements-gmm.txt`）中运行。训练和打分只需要 numpy 和 torch，2021 指标另需 pandas 和 matplotlib（官方评测包导入）。最简单的做法是在 GMM 环境里再装与机器匹配的 torch，见 `ASVspoof_2021/requirements-lcnn.txt`。代码按 torch 2.13 编写，`--device auto` 依次选择 CUDA、MPS、CPU。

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
  --la2021-cache "$CACHE/la2021" --keys "$KEYS" --run-dir "$RUN" --seed 42 44 45
```

训练集约 1.4 GB，会整体读进内存。输出：

- `$RUN/results/train.txt`、`dev.txt`：2019 协议副本。
- `$RUN/results/lcnn-seed-<种子>/`：`params.npz`（选中轮次的权重，numpy 格式，不含 pickle）、`scores.txt`（2019 Dev 逐条分数）、`history.csv`（每轮损失、各组 EER 和用时）、`summary.json`（全部超参数、选中轮次、Dev EER、缓存与协议的 SHA-256）。
- `$RUN/checkpoints/lcnn-seed-<种子>/`：`last.pt` 和 `best.pt`，约 4 MB，归档时不需要。

已完成的种子会被跳过。中断后用同一条命令加 `--resume` 继续，超参数或缓存不同则拒绝续训。`--device` 可指定 `cuda`、`cuda:1`、`mps` 或 `cpu`。`--train-limit` 只用于冒烟测试。

### 3. 2021 打分与指标

```sh
for seed in 42 44 45; do
  python scripts/la_lcnn.py score --model "$RUN/results/lcnn-seed-$seed" --split la2021 \
    --cache "$CACHE/la2021" --keys "$KEYS" --output "$RUN/la2021/lcnn-seed-$seed/scores.txt.gz"
done
python scripts/la2021_verify.py --keys "$KEYS" --write \
  --results "$RUN/la2021/lcnn-seed-42" "$RUN/la2021/lcnn-seed-44" "$RUN/la2021/lcnn-seed-45"
```

分数文件的格式和顺序与 `la2021_score.py` 相同，`la2021_verify.py --write` 生成的文件也与 GMM 相同：`metrics.json` 含合并 EER 和 min t-DCF，`conditions.csv` 含各攻击 × 编解码条件，`verification.json` 含按 2019 Dev EER 阈值得到的 eval 误拒率和误接收率。`metrics.json` 的 `classifier`、`seed`、`features`、`normalization` 取自模型的 `summary.json`，没有 `k`。`--split dev` 可以用导出的权重重新为 Dev 打分，结果应与训练写出的 `scores.txt` 逐字节相同。

`metrics.json` 的 `model` 记录模型相对结果集上一级目录的路径（例如 `<RUN 的目录名>/results/lcnn-seed-42`），复算时会核对它。所以 `--write` 应在放进本目录之后的位置上运行：把 `$RUN/results`（不含检查点）和 `$RUN/la2021` 下的 `scores.txt.gz` 复制到本目录，在这里运行上面的 `--write`，再复算；或者用下文的 `seed` 子命令，它交回的目录已按本目录命名。复算：

```sh
D=docs/experiments/la2021-lfcc-4k-cmvn-lcnn
python scripts/la2021_verify.py --keys "$KEYS" \
  --results "$D/la2021/lcnn-seed-42" "$D/la2021/lcnn-seed-44" "$D/la2021/lcnn-seed-45"
```

## 在 Windows（CUDA）或其他电脑上训练一个种子

多台电脑可以各训练一个种子，再把结果交回汇总。每台电脑用同一份代码和全部默认参数，只换 `--seed`。下面以 Windows 的 PowerShell 为例，macOS 和 Linux 上把路径写法换掉即可。

### 1. 准备什么

两种途径，任选其一：

| 途径 | 需要拿到的东西 | 体积 | 额外条件 |
|---|---|---:|---|
| A. 直接拿现成的特征缓存（推荐） | 2019 缓存目录（`bonafide`、`spoof`、`dev` 三组）和 2021 缓存目录，各含 `cache.json`、索引 CSV 和 `.bin`；2019 LA 的 `ASVspoof2019_LA_cm_protocols` 目录；官方 2021 LA keys | 缓存 2.8 GB + 7.6 GB；协议 4 MB；keys 压缩包 21 MB | 无 |
| B. 自己下载官方数据后运行 `prepare` | 2019 LA 的 `LA.zip`、2021 LA eval 的 `ASVspoof2021_LA_eval.tar.gz`、官方 2021 LA keys（`LA-keys-full.tar.gz`） | 下载 7.6 GB + 7.8 GB + 21 MB，解压后约 7.9 GB + 8.1 GB，生成的缓存另占 10.4 GB | C++17 编译器（见下） |

`--data-root` 只读取其下 `ASVspoof2019_LA_cm_protocols` 里的 Train 和 Dev 协议，途径 A 不需要 2019 音频。keys 目录解压后其下应含 `LA/CM/trial_metadata.txt` 和 `LA/LA-C012-eval.npy`。途径 A 没有原始音频，无法运行 `check-cache`；请缓存提供者附上各文件的 SHA-256，收到后用 `Get-FileHash -Algorithm SHA256 <文件>` 核对。训练和打分开始前，脚本还会核对缓存的文件大小、ID 和协议顺序。

途径 B 中，2021 LA 有 79,645 个 FLAC 无法被 soundfile 解码出与 STREAMINFO MD5 一致的 PCM，需要仓库里的 `scripts/la2021_flac_recover.cpp` 恢复。Windows 上可用 Visual Studio Build Tools 的 MSVC，在“x64 Native Tools Command Prompt”中编译，然后把可执行文件的完整路径设给 `LA_FLAC_RECOVER`：

```bat
cl /O2 /std:c++17 /EHsc scripts\la2021_flac_recover.cpp /Fe:<工具目录>\la2021_flac_recover.exe
```

只有 2021 的 `prepare` 和 `check-cache` 需要它，2019 不需要。

### 2. 建环境

需要 64 位 Python 3.11–3.13（仓库的依赖版本在 Windows 的 CPython 3.13.7 上装过）。下面直接调用环境里的 `python.exe`，不需要激活环境。

```powershell
cd <仓库目录>
py -3.13 -m venv <环境目录>
$PY = "<环境目录>\Scripts\python.exe"
& $PY -m pip install --upgrade pip
```

CUDA 版 torch 按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 选择 Windows、Pip 和与显卡驱动匹配的 CUDA 版本，复制页面给出的命令，把开头的 `pip3` 换成 `& $PY -m pip`。代码按 torch 2.13 编写。然后安装其余依赖：

```powershell
# 途径 A（只训练、打分和出指标）
& $PY -m pip install numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.3
# 途径 B（还要构建和核对缓存）
& $PY -m pip install -r ASVspoof_2021\requirements-gmm.txt
# 检查：应打印 torch 版本、True 和显卡名
& $PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`--device auto` 依次选择 CUDA、MPS、CPU。显式写 `--device cuda` 而 torch 看不到 CUDA 时会直接报错，不会退回 CPU。

### 3. 命令

在仓库根目录运行。先设置占位变量（路径含空格时保留引号）：

```powershell
$LA2019 = "<数据目录>\LA"                   # 其下有 ASVspoof2019_LA_cm_protocols
$FLAC2021 = "<数据目录>\ASVspoof2021_LA_eval\flac"   # 只有途径 B 需要
$KEYS = "<数据目录>\keys"                    # 其下有 LA\CM\trial_metadata.txt
$CACHE = "<缓存目录>"                        # 其下有 la2019、la2021
$RUN = "<运行目录>"                          # 仓库外的新目录
$SEED = 45                                  # 示例，实际用过的种子见下文的种子约定
```

途径 B 先构建并核对缓存（途径 A 跳过）：

```powershell
& $PY scripts\la_lcnn.py prepare --data-root $LA2019 --out "$CACHE\la2019"
$env:LA_FLAC_RECOVER = "<工具目录>\la2021_flac_recover.exe"
& $PY scripts\la_lcnn.py prepare --audio-dir $FLAC2021 --keys $KEYS --out "$CACHE\la2021"
& $PY scripts\la_lcnn.py check-cache --cache "$CACHE\la2019" --data-root $LA2019
& $PY scripts\la_lcnn.py check-cache --cache "$CACHE\la2021" --audio-dir $FLAC2021 --keys $KEYS
```

`prepare` 默认开 6 个进程（`--workers`），Windows 上同样可用。

然后一条命令完成训练、2021 打分、指标和交回目录：

```powershell
& $PY scripts\la_lcnn.py seed --data-root $LA2019 --train-cache "$CACHE\la2019" `
  --la2021-cache "$CACHE\la2021" --keys $KEYS --run-dir $RUN --seed $SEED --device cuda
```

`seed` 依次做三件事，与分开运行下面三步的结果相同：

```powershell
# 1. 训练、选轮次、导出，写 2019 Dev 分数
& $PY scripts\la_lcnn.py train --data-root $LA2019 --train-cache "$CACHE\la2019" `
  --la2021-cache "$CACHE\la2021" --keys $KEYS --run-dir $RUN --seed $SEED --device cuda
# 2. 给全部 181,566 条 2021 LA 试验打分
& $PY scripts\la_lcnn.py score --model "$RUN\results\lcnn-seed-$SEED" --split la2021 `
  --cache "$CACHE\la2021" --keys $KEYS --output "$RUN\la2021\lcnn-seed-$SEED\scores.txt.gz" --device cuda
# 3. 出指标（seed 子命令在交回目录里做这一步，见下）
& $PY scripts\la2021_verify.py --keys $KEYS --write --results "$RUN\la2021\lcnn-seed-$SEED"
```

`--split dev` 可用导出的权重重打 2019 Dev（`--cache "$CACHE\la2019" --data-root $LA2019`），结果应与训练写出的 `scores.txt` 逐字节相同。

**断点续训**：中断（关窗口、`Ctrl+C`、断电）后，用原来的命令加 `--resume` 重跑，从最后一个完成的轮次继续；已完成的种子、已有的 2021 分数和指标会被跳过，`seed` 可以放心重跑。不要在续训时改任何参数，参数或缓存不同会被拒绝。

### 4. 种子约定

实际训练情况：种子 42 在 Mac（MPS）上训练（在训练记录代码版本之前跑的，`summary.json` 没有 `os`、`commit` 等字段），种子 44、45 在 Windows（CUDA）上训练；种子 43 没有跑出正式结果。如果有人想再跑一个种子，应选一个不同于 42、44、45 的值，每台电脑各用一个不同的种子，避免重复。除 `--seed` 和 `--device` 外，所有参数保持默认；`--train-limit`、`--epochs` 之类只用于冒烟测试，这样的结果不要交回（交回清单里 `default_recipe` 会是 `false`）。

### 5. 交回什么

`seed` 结束时打印 `handback ready`。交回整个 `$RUN\handback` 目录（可以压缩），不要交回 `$RUN\checkpoints`：

| 文件（`handback\` 下） | 内容 | 大小（估计） |
|---|---|---:|
| `la2021-lfcc-4k-cmvn-lcnn\results\train.txt`、`dev.txt` | 2019 协议副本 | 0.8 MB + 0.8 MB |
| `la2021-lfcc-4k-cmvn-lcnn\results\lcnn-seed-<种子>\params.npz` | 选中轮次的权重 | 约 1.1 MB |
| `...\results\lcnn-seed-<种子>\scores.txt` | 2019 Dev 分数 | 约 0.8 MB |
| `...\results\lcnn-seed-<种子>\summary.json`、`history.csv` | 超参数、选中轮次、设备与版本；每轮记录 | 约 10 KB |
| `la2021-lfcc-4k-cmvn-lcnn\la2021\lcnn-seed-<种子>\scores.txt.gz` | 全部 2021 分数 | 约 2.6 MB |
| `...\la2021\lcnn-seed-<种子>\metrics.json`、`conditions.csv`、`verification.json`、`errors.csv.gz` | 2021 指标与错误清单 | 约 0.3–1 MB（`errors.csv.gz` 随错误数变化） |
| `lcnn-seed-<种子>.json` | 上述文件的大小和 SHA-256，以及设备、系统、版本、提交号和主要指标 | 约 3 KB |

合计每个种子约 6–7 MB。收到后把 `la2021-lfcc-4k-cmvn-lcnn` 合并进 `docs/experiments/`（`train.txt`、`dev.txt` 与已有的相同），再按上文“复算”一节运行 `la2021_verify.py`。指标已在交回目录里按本目录的名字写出，合并后无需重新 `--write`。

不同设备（CUDA、MPS、CPU）和不同驱动、库版本的浮点运算顺序不同，训练出的权重和指标会有细微差别，同一个种子在不同设备上不是逐位相同。汇总时请注明每个种子的设备，`summary.json` 和交回清单里已有记录。

## 预计耗时

每轮训练 397 批，每批 64 × 400 帧。下表在 torch 2.13.0 上测得：每轮训练由完整 Train 上前 40 批（MPS）或 6 批（CPU）的平均批耗时乘以 397 外推，含数据准备；MPS 的选模型打分和 2021 打分是小子集冒烟运行中的实际用时。

| 设备 | 每轮训练 | 每轮选模型打分 | 全部 2021 打分 | 依据 |
|---|---:|---:|---:|---|
| Apple M4（MPS） | 约 2.3–2.6 分钟 | 约 0.6–0.75 分钟 | 约 2–3 分钟 | 实测（训练为外推） |
| CPU（同机 10 核） | 约 4.8 分钟 | 约 2.8 分钟 | 约 12 分钟 | 由批耗时和 2,485 条 Dev 打分外推 |
| CUDA（8 GB 显存） | 约 0.3–0.6 分钟 | 约 0.2 分钟 | 约 1 分钟 | 估算，未实测（实测见下） |

CUDA 一行是训练前的估算；之后种子 44、45 在 Windows（CUDA）上完成了完整训练，`summary.json` 记录的 `training_seconds` 分别为 1542 秒（23 轮）和 1796 秒（27 轮）。同一字段在 MPS 上的种子 42 为 5037 秒（27 轮）。

在 MPS 上每轮训练加选模型打分合计约 3 分钟。按最多 50 轮计，每个种子最坏约 2.5–3 小时（MPS），在 CPU 上约 6 小时，早停会缩短。MPS 第一轮的打分慢 5–10 秒，用于编译新的批形状。

选模型打分指每轮为 progress（16,464 条）和 2019 Dev（24,844 条）打分，加 `--dev-codec-cache` 时再多 24,844 条。训练和打分时显存占用都在 2 GB 以内，用默认参数 8 GB 显存足够。

## 已验证与未验证

已验证：

- 探索代码生成的 2019 Train/Dev 与 2021 `lfcc60-4k` float32 缓存，抽样后与本仓库的 `lfcc-4k` 提取结果逐位相同，ID 与协议顺序一致。2021 的样本包括需要 `la2021_flac_recover` 恢复 PCM 的文件。`prepare` 在小子集上写出的缓存与已有缓存逐字节相同。
- 分批、定长裁剪和补齐、Dev 与 2021 分数文件的写出，都有单元测试（`tests/test_lcnn_data.py`，不需要 torch）。
- 一个只训练了极少步数的模型给全部 181,566 条 2021 试验打分后，`la2021_verify.py --write` 和复算都能通过，生成了与 GMM 相同的全部指标文件。用修改后的 `la2021_verify.py` 复算已归档的 GMM 结果，数值不变。
- `tests/test_lcnn_model.py` 覆盖前向、批内独立、`params.npz` 往返、CPU 上中断续训与不中断训练逐位相同，以及 Dev 重打分；没有 torch 时整份跳过。

- 跨平台（`tests/test_lcnn_platform.py`，在 macOS 上运行）：LCNN 路线的文本读写都显式指定 UTF-8 和 `\n` 换行，不受中文 Windows 默认 GBK 编码和 `\r\n` 的影响；进程池只用 spawn；2021 分数 gzip 头不含文件名和时间，相同分数写出相同字节；`summary.json` 含设备、系统和版本，不含主机名、用户名和路径。`seed` 子命令在真实 2019 Train 缓存的小子集和真实协议 ID 的小合成缓存上于 CPU 跑通，中断后续训与不中断逐位相同，交回目录合并进本目录后复算通过。与改动前的代码在 CPU 上做同一次小训练，`params.npz` 和 Dev 分数逐字节相同。
- 三个种子（42、44、45）的完整训练和 2021 评测已完成，结果见上文「结果」一节。各自的 `verification.json` 复算 EER 和 min t-DCF 与 `metrics.json` 一致，181,566 条分数、148,176 条 eval 试验都参与了核对。本说明的模型选择和超参数现在有了一组结果，但只有三个种子，且来自两种设备。
- CUDA 上的运行与耗时：种子 44、45 在 Windows（CUDA）上完成了完整训练，`training_seconds` 分别为 1542 秒和 1796 秒（见「预计耗时」一节）。这两个种子的 `summary.json` 里 `nondeterministic_ops` 都是空列表，即这两次运行中没有发现缺少确定性实现的算子。

未验证：

- Windows 真机：spawn 进程池下的 `prepare`、MSVC 编译的 `la2021_flac_recover`、GBK 系统区域下的完整运行。种子 44、45 在 Windows 上完成了训练和评测，但结果文件不能证明这几项各自是否经过，没有单独核实。

- 中断续训在 MPS 上的这次冒烟运行中逐位一致，但不作保证。
