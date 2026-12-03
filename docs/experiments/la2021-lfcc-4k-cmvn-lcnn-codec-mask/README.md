# 编解码副本替换与遮挡增强的 LFCC-LCNN：使用说明

本目录用于和[基线 LCNN](../la2021-lfcc-4k-cmvn-lcnn/README.md) 并排比较。两者只差训练时的两种数据增强：编解码副本替换，以及时间和倒谱遮挡。输入（`lfcc-4k` 60 维 LFCC，整句 `cmvn`）、模型、损失和类别加权、学习率安排、最多 50 轮、连续 10 轮没有改善就停止、按 progress EER 选轮次，以及选模型打分、2019 Dev 和 2021 的打分，都与基线相同。增强只作用于训练批，打分时不做增强，也没有权重平均。本目录只有这份说明、编解码副本缓存的指纹（`codec-cache.json`），以及种子 42、44、45 三个种子的完整训练结果（见“结果”一节）。

## 目的

基线在 2021 LA 上的主要误差来自电话信道的编解码。探索阶段在仓库外做过一轮对比，每个实验固定训练 20 轮，学习率安排与基线相同，只看 2021 progress 子集和 2019 Dev，2021 eval 子集一次也没有打分。本配方在两个种子上的 progress EER（第 11–20 轮平均）为 9.82%（种子 42）和 11.06%（种子 43），同样条件下基线的这两个种子为 13.54% 和 15.34%。两种增强单独使用时都不可靠：只换编解码副本没有可见的改善（种子 42 为 13.49%），只加遮挡时两个种子相差很大（11.16% 和 14.39%）；合在一起两个种子都明显改善。

本目录用正式脚本和基线的完整规则（最多 50 轮、早停、按 progress 选轮）重新训练这个配方。progress 子集用于选模型，上面的数字不是最终评测结果；最终结果仍以 2021 eval 子集的指标为准，与基线用同一个 `la2021_verify.py` 计算。

## 结果

三个种子（42、44、45）都已跑完，均在 Mac（MPS）上训练，用下面“配方”一节的全部参数。种子 42 用代码 `fdb66df`，种子 44、45 用 `2f106eb`，两者的训练脚本相同。结果文件在本目录的 `results/` 和 `la2021/` 下，与基线的结构相同。

2021 LA eval 合并结果（每个种子只评一次）：

| 种子 | 基线 EER % | 新配方 EER % | 基线 min t-DCF | 新配方 min t-DCF |
|---|---:|---:|---:|---:|
| 42 | 12.93 | 9.65 | 0.4643 | 0.3968 |
| 44 | 14.00 | 8.89 | 0.4938 | 0.3562 |
| 45 | 13.35 | 10.31 | 0.4675 | 0.3914 |
| 平均 | 13.43 | 9.62 | 0.4752 | 0.3815 |

训练情况：

| 种子 | 训练轮数 | 选中轮 | progress EER % | 2019 Dev EER % |
|---|---:|---:|---:|---:|
| 42 | 30 | 20 | 8.70 | 3.57 |
| 44 | 19 | 9 | 8.53 | 2.75 |
| 45 | 28 | 18 | 9.79 | 1.85 |

三个种子的 2021 eval 平均 EER 为 9.62%，min t-DCF 为 0.3815，比 LFCC-GMM 三种子平均（10.64%、0.3923）两个指标都低。但仍高于官方 LFCC-LCNN 的 9.26% 和 0.3445（由组织方发布的分数文件复算，见 [official-references.json](../../project-closeout/evidence/official-references.json)；组织方只发布了一次运行的分数）。

下表是 2021 eval 上按信道条件（所有攻击合并）的对照，数字取自各种子 `conditions.csv` 的 `Pooled` 行。第一张是种子 42 的基线与本配方的 EER 和 min t-DCF，第二张是三个种子的平均 EER 和新配方逐种子的 EER。

种子 42：

| 信道条件 | 基线 EER | 本配方 EER | 基线 min t-DCF | 本配方 min t-DCF |
|---|---:|---:|---:|---:|
| none（无编解码） | 10.63% | 8.88% | 0.3285 | 0.2976 |
| alaw | 12.80% | 9.89% | 0.4534 | 0.4011 |
| ulaw | 12.57% | 9.88% | 0.4582 | 0.4125 |
| g722 | 10.59% | 9.03% | 0.3295 | 0.3066 |
| opus | 10.18% | 8.37% | 0.3120 | 0.2876 |
| gsm | 15.41% | 10.53% | 0.5541 | 0.4456 |
| pstn | 15.89% | 10.68% | 0.5743 | 0.4647 |
| 全部 | 12.93% | 9.65% | 0.4643 | 0.3968 |

三个种子平均的 EER，以及本配方各种子的 EER：

| 信道条件 | 基线平均 EER | 本配方平均 EER | 本配方 种子 42 | 本配方 种子 44 | 本配方 种子 45 |
|---|---:|---:|---:|---:|---:|
| none（无编解码） | 11.27% | 8.67% | 8.88% | 8.11% | 9.03% |
| alaw | 13.03% | 9.53% | 9.89% | 8.62% | 10.09% |
| ulaw | 12.89% | 9.59% | 9.88% | 8.53% | 10.36% |
| g722 | 11.32% | 8.88% | 9.03% | 8.25% | 9.34% |
| opus | 10.95% | 8.32% | 8.37% | 7.94% | 8.66% |
| gsm | 14.87% | 10.64% | 10.53% | 9.81% | 11.58% |
| pstn | 15.76% | 10.43% | 10.68% | 9.97% | 10.63% |
| 全部 | 13.43% | 9.62% | 9.65% | 8.89% | 10.31% |

注意：

- 新配方三个种子的合并 EER 在 8.89%–10.31% 之间，相差约 1.4 个百分点，与基线种子间的波动（12.93%–14.00%）在同一量级。三个种子都比各自的基线低，但种子数很少，只能作描述性比较，不能据此得出稳定的总体方差或显著性结论。
- 基线的种子 44、45 是在 Windows（CUDA）上训练的，新配方的 44、45 在 Mac（MPS）上，所以逐种子的差值不是同一台机器上的配对比较；平台差异也可能影响组均值，取平均不能消除这个混杂。
- 平均 EER 9.62% 仍高于官方 LFCC-LCNN 的 9.26%（由组织方发布的分数文件复算，只有一次运行；见 [official-references.json](../../project-closeout/evidence/official-references.json)），min t-DCF 0.3815 也高于官方的 0.3445。
- 本配方的 2021 eval 只在配方选定之后每个种子评了一次。前置的 GMM 频带与归一化探索已经看过 eval，因此整个研究不能称为完全未接触 eval 的盲测。
- 基线种子 42 是在训练记录代码版本等信息之前跑的，它的 `summary.json` 没有 `os`、`commit` 等字段。

## 配方

| 选项 | 值 | 含义 |
|---|---|---|
| `--codec-aug-cache` | 副本缓存目录 | 2019 Train 的编解码副本，每条语音一份（见下文“编解码副本缓存”） |
| `--codec-aug-p` | 0.5 | 每一轮里，每条 Train 语音以 0.5 的概率换成它的编解码副本 |
| `--time-masks`、`--time-mask-max` | 2、40 | 每个训练样本（400 帧）加 2 段时间遮挡，每段宽度在 0–40 帧中均匀抽取 |
| `--ceps-masks`、`--ceps-mask-max` | 2、3 | 再加 2 段倒谱遮挡，每段 0–3 个相邻的倒谱系数，静态、一阶差分和二阶差分中同一组系数一起遮挡 |

五个数值选项默认都是 0（关闭）。增强全部关闭时，训练与基线代码逐位相同，已有的基线种子照旧可以复现。

- **顺序**：先对整句做 `cmvn`，再按基线的规则裁剪或重复到 400 帧，最后加遮挡。遮挡处写 0，也就是该语音在 `cmvn` 之后的均值。换成副本时，副本按原语音的裁剪位置取帧；副本与原语音帧数相同，这一点由缓存的构建方式保证，训练开始前还会再核对一遍。
- **随机性**：样本顺序和裁剪位置与基线相同，用的是同一个 `(种子, 轮次)` 生成器。是否换成副本由 `(种子, 轮次, 1)` 生成器决定，遮挡的宽度和位置由 `(种子, 轮次, 2)` 生成器决定，三者互不影响。所以每一轮仍然只取决于种子和轮次，中断续训与不中断训练逐位相同。
- **记录**：`summary.json` 比基线多一个 `augment` 字段，含上述五个值和副本中各编解码的条数；`caches` 里多一项 `codec_aug`，即副本缓存 `cache.json` 的 SHA-256。检查点的配置里也记录了 `augment`，增强参数不同时拒绝续训。如果运行目录里同一种子已经用另一种增强设置（包括不加增强）训练完成，脚本会报错，不会跳过。所以本配方要用一个新的运行目录，不要与基线共用。

## 编解码副本缓存

### 怎么生成

`la_lcnn.py prepare-codec` 为 2019 Train 的 25,380 条语音各生成一份编解码副本。每条语音的处理过程是：用 soundfile 读成 16 kHz int16 PCM，经 ffmpeg 编码、再解码回 16 kHz int16（全程走管道，不写音频文件），把解码结果截断或补零到原来的样点数，最后用与原始缓存相同的 `lfcc-4k` 前端提取特征。因为样点数不变，副本的帧数与原语音相同。

每条语音用哪种编解码是固定的：按 Train 协议的（标签, 攻击类型）分层，每层内用 numpy `default_rng(2019)` 打乱，再依次轮流分配 alaw、ulaw、g722、opus，计数器跨层连续。这样四种编解码各占四分之一，每层内各编解码的条数最多差 1。

| 编解码 | ffmpeg 编码器 | 设置 |
|---|---|---|
| alaw | `pcm_alaw` | 降到 8 kHz，G.711 A 律 |
| ulaw | `pcm_mulaw` | 降到 8 kHz，G.711 μ 律 |
| g722 | `g722` | 16 kHz，G.722 |
| opus | `libopus` | 降到 8 kHz（窄带），8 kbit/s，`-application voip`，`-fflags +bitexact` |

解码器也显式指定为 ffmpeg 自带的那一个，避免同时带有 libopus 解码器或 AudioToolbox 的构建自动选到别的实现。完整命令写在缓存 `cache.json` 的 `codec_copy.commands` 里，同一处还记录了 ffmpeg 的版本和库版本、构建所用的系统和 CPU 架构，以及各编解码的条数和长度修正的次数；`manifest.csv.gz` 逐条记录原始样点数、解码后的样点数，以及做的是截断还是补零。这些文件都不含路径、主机名和用户名。

缓存与 2019 Train 缓存的格式相同（`bonafide`、`spoof` 两组），索引的 `codec` 列记录每条语音的编解码。缓存共 1.4 GB，在 Apple M4 上开 6 个进程约需 4 分钟。训练时副本和原始 Train 都整体读进内存，合计约 2.8 GB。

### 需要的工具

只需要 ffmpeg，并且要带 `libopus` 编码器。本目录的指纹和探索阶段的缓存都是用 ffmpeg 8.1.1 生成的（libavcodec 62.28.101、libswresample 6.3.101、libopus 1.6.1，macOS arm64）。先检查：

```sh
ffmpeg -version
ffmpeg -hide_banner -encoders     # 应含 pcm_alaw、pcm_mulaw、g722、libopus
```

缺少任何一个编码器或解码器时，`prepare-codec` 会直接报错，不会跳过。

Windows 上可以用 [ffmpeg.org 下载页](https://ffmpeg.org/download.html#build-windows) 列出的 Windows 构建（gyan.dev 或 BtbN），它们都带 libopus。尽量选 8.1.x 版本。解压后把 `bin` 目录加进 `PATH`，或者用 `--ffmpeg <工具目录>\ffmpeg.exe` 指定完整路径。脚本以参数列表的形式调用 ffmpeg，不经过 shell，也不依赖 bash。在 PowerShell 里检查编码器：

```powershell
ffmpeg -hide_banner -encoders | Select-String "alaw|mulaw|g722|libopus"
```

### 能否逐位复现

- **一定相同**：编解码分配、ID 顺序和每条语音的帧数只取决于 2019 协议和种子 2019。所以 `bonafide-index.csv` 和 `spoof-index.csv` 在任何机器上都应与 `codec-cache.json` 中的 `index_sha256` 一致。
- **同一版本、同一类机器上相同**：在本机（ffmpeg 8.1.1、macOS arm64）用 `prepare-codec` 从原始音频重新生成全部 25,380 条，与探索阶段的缓存逐字节相同，`codec-cache.json` 里的哈希就取自这份缓存。
- **其他版本或其他机器上不保证相同**：A 律、μ 律和 G.722 本身是整数运算，但前后经过 ffmpeg 的重采样；Opus 编码器是浮点实现，不同 CPU 架构（x86 与 ARM）、编译选项和 libopus 版本都可能让输出不同。这些情况都还没有实测，Windows 上也没有试过。如果副本不同，配方本身不变（同样的分配和编解码设置），只是训练结果不再能和本目录中同一种子的结果逐位比较。不过不同设备训练出的结果本来也不逐位相同，见基线说明。

### 核对

```sh
python scripts/la_lcnn.py check-codec-cache --cache "$CACHE/la2019-codec-train" \
  --data-root "$LA2019" --train-cache "$CACHE/la2019"
```

输出是一份 JSON 报告：

- **结构**（不通过时以非零状态退出）：ID、标签和攻击类型与 Train 协议的顺序一致，`codec` 列与上述分配一致，帧数与原始 Train 缓存（`--train-cache`）一致，索引的哈希与 `codec-cache.json` 一致。
- **`fresh_samples`**：每组取首、中、末各 1 条，另加 20 条随机语音，用本机的 ffmpeg 重新编解码和提取，再按编解码分别报告与缓存是否逐位相同。核对自己生成的缓存时应全部相同；核对别人给的缓存时，可以看出本机的 ffmpeg 能否复现哪几种编解码。
- **`reference`**：逐个编解码报告特征哈希是否与本目录的 `codec-cache.json` 相同。这一项只作参考，不同不会导致失败。

也可以直接拿现成的副本缓存，与基线说明中的途径 A 相同，这样最省事，也能保证逐位一致。收到后先核对 `bonafide.bin`、`spoof.bin` 的 SHA-256 是否等于 `codec-cache.json` 中各组的 `data_sha256`（Windows 上用 `Get-FileHash -Algorithm SHA256 <文件>`）。没有原始音频时无法运行 `check-codec-cache`，但训练开始前仍会核对 ID、协议顺序和帧数。

## 步骤

在仓库根目录运行，占位变量与基线说明相同。`$CACHE/la2019` 和 `$CACHE/la2021` 是基线已用过的缓存，不需要重建。`$RUN` 是仓库外的新目录，不要用基线的运行目录。

### macOS / Linux

```sh
python scripts/la_lcnn.py prepare-codec --data-root "$LA2019" --out "$CACHE/la2019-codec-train"
python scripts/la_lcnn.py check-codec-cache --cache "$CACHE/la2019-codec-train" \
  --data-root "$LA2019" --train-cache "$CACHE/la2019"

python scripts/la_lcnn.py seed --data-root "$LA2019" --train-cache "$CACHE/la2019" \
  --la2021-cache "$CACHE/la2021" --keys "$KEYS" --run-dir "$RUN" --seed 42 \
  --codec-aug-cache "$CACHE/la2019-codec-train" --codec-aug-p 0.5 \
  --time-masks 2 --time-mask-max 40 --ceps-masks 2 --ceps-mask-max 3
```

### Windows（PowerShell）

环境和占位变量按基线说明的“在 Windows（CUDA）或其他电脑上训练一个种子”一节准备；`prepare-codec` 和 `check-codec-cache` 需要 GMM 环境的依赖（即途径 B 的 `requirements-gmm.txt`）和 ffmpeg。

```powershell
& $PY scripts\la_lcnn.py prepare-codec --data-root $LA2019 --out "$CACHE\la2019-codec-train"
& $PY scripts\la_lcnn.py check-codec-cache --cache "$CACHE\la2019-codec-train" `
  --data-root $LA2019 --train-cache "$CACHE\la2019"

& $PY scripts\la_lcnn.py seed --data-root $LA2019 --train-cache "$CACHE\la2019" `
  --la2021-cache "$CACHE\la2021" --keys $KEYS --run-dir $RUN --seed $SEED --device cuda `
  --codec-aug-cache "$CACHE\la2019-codec-train" --codec-aug-p 0.5 `
  --time-masks 2 --time-mask-max 40 --ceps-masks 2 --ceps-mask-max 3
```

`seed` 依次完成训练、2021 打分、2021 指标和交回目录，与基线相同。分开运行时，`train` 带上同样的增强选项；`score` 和 `la2021_verify.py` 的命令与基线完全相同，不需要增强选项。断点续训：用原来的命令加 `--resume` 重跑。

### 交回与归档

`seed` 把文件收集到 `$RUN/handback/la2021-lfcc-4k-cmvn-lcnn-codec-mask/`，交回清单 `$RUN/handback/lcnn-seed-<种子>.json` 多一个 `augment` 字段。只有除 `--seed`、`--device` 和路径以外的参数都与上面的命令相同时，清单里的 `default_recipe` 才是 `true`。交回的文件和大小与基线相同（每个种子约 6–7 MB）。收到后合并进本目录，再复算：

```sh
D=docs/experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask
python scripts/la2021_verify.py --keys "$KEYS" --results "$D/la2021/lcnn-seed-42"
```

### 种子约定

种子 42、44、45 都已跑完，均在 Mac（MPS）上训练；种子 42 用代码 `fdb66df`，种子 44、45 用 `2f106eb`，两者训练脚本相同。这个配方没有跑过其他种子。如果有人想再补一个种子，应选一个不同于 42、44、45 的值，仍沿用基线的做法：每台电脑各用一个不同的种子，避免重复。除 `--seed` 和 `--device` 外，所有参数按上面的命令保持不变；`--train-limit`、`--epochs` 之类只用于冒烟测试，这样的结果不要交回。

## 预计耗时

| 步骤 | Apple M4（MPS） | 依据 |
|---|---:|---|
| `prepare-codec`（6 个进程） | 约 4 分钟 | 实测 |
| `check-codec-cache` | 约 5 秒 | 实测 |
| 每轮训练 + 选模型打分 | 约 2.2 + 0.6 分钟 | 探索阶段同一配方 20 轮的平均 |
| 全部 2021 打分 | 约 2–3 分钟 | 与基线相同 |

增强本身只在准备批时多做一些数组操作，每轮的耗时与基线（约 2.4 + 0.7 分钟）相当。探索阶段的种子 42 到第 20 轮仍在改善，所以早停可能比基线来得晚；按最多 50 轮计，每个种子在 MPS 上最坏约 2.5 小时。CUDA 上的耗时参照基线说明的估算（未实测）。

## 已验证与未验证

已验证（本机，torch 2.13.0）：

- 增强全部关闭时，用同样的参数在 CPU 上做一次小训练，与改动前的代码（`01c6459`）相比，`params.npz`、Dev 分数和每轮记录逐字节相同；单元测试也比较了关闭增强时生成的训练批与改动前逐位相同。
- 打开增强时，与探索阶段训练脚本的同一配方比较了小规模运行：Train 和选模型集合取相同的等距子集，种子和设备也相同。CPU 上比较了只换副本、只加遮挡和两者合用三种情形，MPS 上比较了两者合用。导出的权重、Dev 分数、每轮的损失和 EER、最后一轮的检查点都逐位相同。探索阶段的结论因此可以直接沿用；剩下的区别只有训练轮数和早停规则（探索固定 20 轮，这里沿用基线的最多 50 轮、耐心值 10）。前 20 轮的训练过程与轮数上限无关。
- `prepare-codec` 从原始音频重新生成的完整副本缓存与探索阶段的缓存逐字节相同；`check-codec-cache` 在这份缓存上通过，抽样重编码逐位相同。
- `seed` 带全部增强选项，在真实 2019 Train 的小子集、真实 2019 Dev 和一份随机特征的合成 2021 缓存（真实 trial ID）上跑通了训练、2021 打分、指标和交回目录，重跑会跳过已完成的步骤；`score --split dev` 重打的 Dev 分数与训练写出的逐字节相同。
- `tests/test_lcnn_augment.py` 覆盖：关闭增强时训练批不变；打开时与探索阶段的算法逐位相同；遮挡只把整帧和三组差分中同一批系数置零；参数校验；编解码分配的均衡和确定性；ffmpeg 往返保持样点数；在合成的小 2019 目录上构建、重复构建逐字节相同，以及核对能发现改动过的分配和特征；带增强的训练、续训、`summary.json` 记录和重新打分；运行目录和交回目录与增强设置不符时报错。

未验证：

- 只有三个种子，种子间的方差估计很粗；没有安排其他种子。
- Windows 真机：ffmpeg 的 Windows 构建能否逐位复现本目录的副本、`prepare-codec` 在 Windows 上的耗时，都没有实测。
- 不同 ffmpeg 版本或 CPU 架构下副本的差异有多大，以及这种差异对结果的影响。
