# 真实 0–4 kHz LFCC 与逐句归一化：2019 LA Train 训练、2021 LA 评测

本配置只改动 LFCC-GMM 的两处：滤波器组改在真实 0–4000 Hz 频带上（`--features lfcc-4k`），每条语音的 60 维特征做均值方差归一化（`--normalization cmvn`）。每类 512 个分量，在完整 2019 LA Train 上训练，对 2021 LA 全部 181,566 条试验打分。种子 42、43、44 的 2021 eval 合并 EER 为 10.77、10.50、10.65（%），均值 10.64；min t-DCF 依次为 0.3918、0.3925、0.3926，均值 0.3923。仓库此前的 2021 结果使用旧特征、不归一化，K=128 的合并 EER 为 30.16%，K=512 为 33.52%。

## 配置

- **前端**：`lfcc-4k` 与旧特征的分帧、窗、FFT、对数、DCT、差分和维数完全相同，即 30 ms 汉明窗、15 ms 帧移、1024 点 FFT、70 个线性三角滤波器，保留 20 个倒谱系数，加一阶、二阶差分共 60 维。唯一的区别是滤波器位置。旧特征 `lfcc-spafe` 仍是默认值，名义上传入 0–4000 Hz，但 spafe 0.3.3 把 513 个 FFT 频点标为 `linspace(0, 4000, 513)`，而不是真实频率 `k × 16000 / 1024`。16 kHz 音频上，旧特征的 70 个滤波器因此铺满真实 0–8000 Hz，滤波器间距约 113 Hz。`lfcc-4k` 按真实频率放置同样形状的 70 个滤波器，间距约 56 Hz，4000 Hz 以上的频点权重为 0。官方 LFCC-GMM 基线的设定是分析频带上限 4 kHz（基线代码也是传入 `high_freq=4000`）；官方分数文件由组织方的实现生成，这里没有核对其实现细节。`lfcc-4k` 只按真实频率恢复了 0–4 kHz 频带，其余实现细节沿用本仓库。
- **逐句归一化**：`cmvn` 对每条语音的 60 列分别减去该句均值，再除以该句总体标准差（ddof=0）与 1e-8 之和。训练和打分脚本还提供 `cms`，只对 20 个静态倒谱系数减去该句均值。默认 `none` 即不归一化。
- **GMM 训练**：与[完整 Train / Dev 的 K 网格实验](../la-full-k-grid/README.md)相同，只换特征并改用三个种子。每类在官方协议顺序下取下标 0、10、20 等音频的归一化帧初始化，最多 10 轮。之后在全部训练帧上做 EM，相邻两轮平均每帧对数似然之差的绝对值小于 0.001 时停止。协方差正则项为 1e-6，后端为 Accelerate。
- **配置一致性**：训练命令把 `features` 写入 `results/cache.json`，把 `seed`、`features` 和 `normalization` 写入每个模型的 `summary.json`。`la2021_score.py --model` 从同一份 `summary.json` 读取特征与归一化，不另设命令行参数，所以打分配置不会与训练配置不一致。`la2021_verify.py --write` 把这些字段和模型的 SHA-256 记入 2021 结果的 `metrics.json`，复算时逐项核对。

## 结果

2021 LA eval 子集共 148,176 条试验，其中真人 14,816 条、伪造 133,360 条。EER 单位为 %，各编解码列为全部攻击合并后该编解码条件的 EER。`none` 即无编解码条件。min t-DCF 由官方评测包 `evaluation_API` 和官方 C012 系数计算。2019 Dev EER 为同一模型在 24,844 条原始 Dev 上的结果。

| 种子 | 合并 EER | none（无编解码） | alaw | pstn | g722 | ulaw | gsm | opus | min t-DCF | 2019 Dev EER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 10.77 | 8.57 | 11.12 | 13.26 | 9.70 | 10.31 | 11.96 | 9.42 | 0.3918 | 10.13 |
| 43 | 10.50 | 8.63 | 10.86 | 13.77 | 9.49 | 9.93 | 11.33 | 9.00 | 0.3925 | 10.00 |
| 44 | 10.65 | 8.67 | 10.82 | 13.67 | 9.44 | 10.31 | 11.63 | 8.91 | 0.3926 | 10.12 |
| 均值 | 10.64 | 8.62 | 10.94 | 13.57 | 9.54 | 10.18 | 11.64 | 9.11 | 0.3923 | 10.08 |

完整精度见各模型的 `la2021/<模型目录名>/metrics.json`、`conditions.csv` 和 `results/comparison.csv`。三个种子的 EM 轮数（真人/伪造）分别为 57/44、54/48、56/50，两类训练合计 583、594、609 秒。

参照：

| 系统 | 合并 EER | none（无编解码） | alaw | pstn | g722 | ulaw | gsm | opus | min t-DCF | 2019 Dev EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧特征、不归一化、K=128（种子 42） | 30.16 | 4.73 | 24.58 | 34.84 | 10.38 | 21.56 | 23.09 | 24.07 | 0.8040 | 0 |
| 旧特征、不归一化、K=512（种子 42） | 33.52 | 3.80 | 30.86 | 42.77 | 8.52 | 23.60 | 26.45 | 24.44 | 0.8875 | 0.00224 |
| 官方 LFCC-GMM 分数文件 | 19.30 | 12.72 | 21.21 | 35.55 | 15.28 | 18.76 | 18.46 | 12.73 | 0.5758 | – |

旧特征的数值来自 [la2021-lfcc-gmm](../la2021-lfcc-gmm/) 和 [la-full-k-grid](../la-full-k-grid/results/comparison.csv)，官方数值由本仓库用同一评测包对组织方发布的 `LA/CM/LFCC-GMM/score.txt` 复算得到。

## 解读时的限定

- **与官方 19.30% 不是同配置对照**。官方数值来自组织方发布的分数文件，本仓库没有复现官方训练。两者的实现细节和训练流程均不相同，表中只能并列，不能把差值归因于这里的两处改动。
- **选择过程看过 eval 指标**。K 在 {64, 128, 256, 512} 中按 2021 progress 子集 EER 选取，并用带编解码副本的 2019 Dev 作辅助判据，选择时没有读 eval 子集。K=512 是这个网格内的最优值，网格外的 K 没有做系统比较。频带和归一化方式的选择过程中 eval 指标是可见的，因此本表的 eval 数值不是严格意义上的留出测试结果。带编解码副本的 2019 Dev 由仓库外的探索代码生成，本目录不含该集合。选 K 所依据的数值见 [k-selection](k-selection/README.md)。
- **代价是干净条件变差**。三个种子的无编解码 EER 均值为 8.62%，旧特征 K=128 和 K=512 分别为 4.73% 和 3.80%。2019 Dev EER 均值为 10.08%，旧特征 K=128 和 K=512 分别为 0 和 0.00224%。增益主要来自带编解码的条件。
- **三个种子只反映初始化的随机性**。三次运行使用相同的训练数据、特征和初始化子集，只有 sklearn 初始化的随机数不同。表中的波动不包含数据划分、特征实现或评测集抽样带来的不确定性。
- **固定阈值的跨库表现**。沿用 2019 Dev 的 EER 阈值时，三个种子在 2021 eval 上的误拒率为 17.94% / 18.01% / 16.87%，误接收率为 7.50% / 7.29% / 7.76%。旧配置（[la2021-lfcc-gmm](../la2021-lfcc-gmm/)）K=128 / 256 / 512 的同一组数字是误拒 69.17% / 56.32% / 40.84%，误接收 11.91% / 15.19% / 27.09%；其中 K=128 和 K=256 的 Dev 分数两类不重叠，阈值取的是中点，K=512 和新配置取的是 Dev EER 点，取法不完全相同。固定阈值从 2019 搬到 2021 的失效程度明显减轻，但误拒和误接收仍不对称，阈值没有校准好，跨库结论仍应以 EER 和 min t-DCF 为准。
- 编解码增强训练和多系统分数融合可以作为后续方向，本目录没有实现这两项。编解码增强对 GMM 路线仍未做；LCNN 路线后来做了编解码副本替换，见[该实验说明](../la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)。

## 与探索结果的差异

三个模型都由本仓库脚本从原始音频重新提取特征并训练，没有导入外部参数。仓库外的探索代码对同一配置给出的 eval 合并 EER 为 10.86、10.50、10.65（%，种子 42、43、44）。

- 种子 43 和 44 与探索结果一致：eval 合并 EER、min t-DCF、无编解码 EER 和 2019 Dev EER 全部有效位相同，EM 轮数也相同。两边参数的最大绝对差分别为 5.6e-6 和 2.6e-6，来源见下一条。
- 种子 42 的合并 EER 为 10.77%，比探索结果低 0.09 个百分点。两边参数不同，最大绝对差为 2.5，属于另一个局部最优。原因是探索代码把特征缓存为 float32，本仓库沿用 float64 缓存。两种前端的提取结果逐位相同，探索缓存恰好等于本仓库全部 2019 特征舍入到 float32 的值。种子 42 的 sklearn 初始化对这一舍入敏感，第一轮 EM 前的平均每帧对数似然已经不同（-75.05394 与 -75.05414）。
- 验证方法：把本仓库的 float64 特征舍入到 float32 再转回 float64，用本仓库训练代码重训种子 42。得到的参数、两类 EM 日志和 2019 Dev EER（10.1573%）都与探索结果逐位一致。再用 `la2021_score.py` 对这组参数打分，eval 合并 EER、min t-DCF 和无编解码 EER 分别为 10.859229746923186%、0.3956231052625059 和 8.97952299432225%，与探索结果全部有效位相同。这组诊断模型不归档。
- 正式结果采用本仓库的 float64 流程。0.09 个百分点的差异小于三个种子之间 0.26 个百分点的极差，与初始化随机性处于同一量级。

## 复现

在仓库根目录运行，依赖安装与 [K 网格实验](../la-full-k-grid/README.md#从原始音频训练)相同。下面四个路径分别是解压后的 2019 LA 目录、2021 LA eval 的 FLAC 目录、官方 keys 目录（其下含 `LA/`），以及本次新建的输出目录。

```sh
LA2019="/path/to/LA"
FLAC2021="/path/to/ASVspoof2021_LA_eval/flac"
KEYS="/path/to/keys"
OUT="../la2021-lfcc-4k-cmvn-run"
python scripts/la_full_grid.py train --data-root "$LA2019" --run-dir "$OUT/train" \
  --k 512 --seed 42 43 44 --features lfcc-4k --normalization cmvn
```

训练命令提取特征，依次训练三个种子并为 Dev 打分，写入 `$OUT/train/results/comparison.csv`，再从 21 条原始 Dev 音频复核分数。三个种子在原机上各用约 10 分钟训练。`$OUT/train/results` 与本目录的 `results/` 对应。CSV 文件归档时统一为 LF 换行。

2021 打分先按 [la2021_score.py](../../../scripts/la2021_score.py) 的说明编译 `scripts/la2021_flac_recover.cpp`，并设置 `LA_FLAC_RECOVER`。所有音频都按 FLAC STREAMINFO 中的 MD5 校验 PCM。`--model` 指向训练输出中的模型目录：

```sh
export LA_FLAC_RECOVER="/path/to/la2021_flac_recover"
for name in k-512 k-512-seed-43 k-512-seed-44; do
  python scripts/la2021_score.py --model "$OUT/train/results/$name" \
    --audio-dir "$FLAC2021" --keys "$KEYS" --output "$OUT/la2021/$name/scores.txt.gz"
done
```

把训练输出的 `results/` 和打分输出的 `la2021/` 按本目录的结构放好后，用 `--write` 由分数生成 `metrics.json`、`conditions.csv`、`errors.csv.gz` 和 `verification.json`。之后可以随时复算：

```sh
D=docs/experiments/la2021-lfcc-4k-cmvn
python scripts/la2021_verify.py --keys "$KEYS" --write \
  --results "$D/la2021/k-512" "$D/la2021/k-512-seed-43" "$D/la2021/k-512-seed-44"
python scripts/la2021_verify.py --keys "$KEYS" \
  --results "$D/la2021/k-512" "$D/la2021/k-512-seed-43" "$D/la2021/k-512-seed-44"
python scripts/la_full_grid.py verify --results "$D/results" --k 512 --seed 42 43 44
```

不带 `--results` 时，`la2021_verify.py` 仍只复算旧特征的三组冻结模型和官方分数。默认参数下的训练与打分命令不变，仍复现旧结果。

## 文件

- `results/`：2019 训练输出，结构同 [la-full-k-grid/results](../la-full-k-grid/results/)。`train.txt`、`dev.txt`、`init-*.txt` 是协议与初始化清单。`*-frames.csv` 是各语音在特征缓存中的帧区间；两种前端的帧数相同，内容与旧目录一致。`cache.json`、`comparison.csv` 和 `audio-verification.json` 分别为缓存摘要、Dev 汇总表和原始音频复核记录。种子 42 的模型目录沿用 `k-512` 的命名，其他种子为 `k-512-seed-<种子>`。每个模型目录含 `params.npz`、Dev `scores.txt`、两类 EM 日志和 `summary.json`。
- `la2021/<模型目录名>/`：与 [la2021-lfcc-gmm](../la2021-lfcc-gmm/) 各 K 的文件相同。`scores.txt.gz` 为 181,566 条逐条分数，按官方协议顺序排列，含 progress 和 hidden 子集。`metrics.json` 为 eval 汇总，`conditions.csv` 为各攻击 × 编解码条件的 EER 与 min t-DCF，`errors.csv.gz` 为 eval EER 阈值下的误判试验。`verification.json` 记录独立复算的数值，以及 2019 Dev EER 阈值下的 eval 误拒和误接收。
