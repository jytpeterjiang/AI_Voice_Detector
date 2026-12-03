# LFCC-GMM 与 LFCC-LCNN 的训练节点和数据

本页按时间顺序汇总 LFCC-GMM 和 LFCC-LCNN 两条线每次训练的关键节点和数据。没有特别说明时，2021 的数字指 2021 LA eval（148,176 条）的合并 EER 和 min t-DCF。所有数字均取自各实验目录的说明和结果文件，本页不产生新结果。更完整的核验记录、完整精度数据和证据文件见 [PROJECT_EXPERIMENT_REPORT.md](PROJECT_EXPERIMENT_REPORT.md)，本页是按训练节点排列的精简版。

# 一、LFCC-GMM

## 1. 小规模试跑

- 120 条训练、60 条 Dev，K=2，60 维 LFCC，种子 42。
- Dev EER 6.67%。只验证流程能跑通，不作性能基准。

来源：[LA_SMALL_RUN_PLAN.md](LA_SMALL_RUN_PLAN.md)

## 2. EM 收敛实验

- 120 条训练、1,200 条 Dev，K=2，停止条件是相邻两轮平均每帧对数似然之差的绝对值小于 0.001。
- EM 上限 10 轮时 EER 为 11.67%，上限 20 或 30 轮时为 12.17%。真人模型第 5 轮收敛，伪造模型第 14 轮收敛。
- 结论：训练似然继续改善不代表 EER 改善。

来源：[experiments/la-em-convergence/](experiments/la-em-convergence/README.md)

## 3. 在 2019 上扫 K

小网格使用 2,400 条训练、1,200 条 Dev，种子 42，每个 K 训练一次：

| K | Dev EER % |
|---:|---:|
| 2 | 12.50 |
| 4 | 8.67 |
| 8 | 1.67 |
| 16 | 0.33 |

完整网格使用全部 Train（2,580 条真人、22,800 条伪造）和全部 Dev（24,844 条），特征是旧的 `lfcc-spafe`（名义上 0–4 kHz，实际覆盖真实 0–8 kHz），不做逐句归一化，种子 42：

| K | 2019 Dev EER % | 真人 EM 轮数 | 伪造 EM 轮数 | 训练耗时 s |
|---:|---:|---:|---:|---:|
| 2 | 10.75 | 4 | 3 | 2.27 |
| 4 | 6.99 | 11 | 46 | 12.22 |
| 8 | 2.66 | 6 | 23 | 8.65 |
| 16 | 0.56 | 17 | 45 | 20.43 |
| 32 | 0.08 | 30 | 58 | 40.81 |
| 64 | 0.04 | 76 | 56 | 77.11 |
| 128 | 0 | 54 | 73 | 180.40 |
| 256 | 0 | 66 | 62 | 331.00 |
| 512 | 0.002 | 76 | 79 | 862.58 |

K=512 的 Dev EER 为 0.00224%，对应 0 条真人误拒、1 条伪造误接收。结论：K≥128 时 Dev 已经饱和，无法再用它选 K。

来源：[experiments/la-gmm-complexity/](experiments/la-gmm-complexity/README.md)、[experiments/la-full-k-grid/](experiments/la-full-k-grid/README.md)

## 4. 第一次上 2021（旧特征，种子 42）

| K | EER % | min t-DCF |
|---:|---:|---:|
| 128 | 30.16 | 0.8040 |
| 256 | 28.98 | 0.8301 |
| 512 | 33.52 | 0.8875 |

K=128 按信道条件的 EER（%）：

| none | g722 | ulaw | gsm | opus | alaw | pstn |
|---:|---:|---:|---:|---:|---:|---:|
| 4.73 | 10.38 | 21.56 | 23.09 | 24.07 | 24.58 | 34.84 |

官方 LFCC-GMM 分数文件由本仓库用同一评测包复算，为 19.30% / 0.5758。

结论：干净条件很好，过电话信道后崩到 30% 左右。原因是特征频带和 2021 的窄带信道对不上，加上信道造成的分数偏移。

来源：[experiments/la2021-lfcc-gmm/](experiments/la2021-lfcc-gmm/README.md)（`k-128/`、`k-256/`、`k-512/` 下的 `metrics.json` 和 `conditions.csv`）、[官方分数复算](experiments/la2021-lfcc-gmm/official/metrics.json)、[experiments/la2021-lfcc-4k-cmvn/](experiments/la2021-lfcc-4k-cmvn/README.md)

## 5. 换 0–4 kHz 前端加逐句 CMVN（K=512，最终配置）

滤波器组改在真实 0–4000 Hz 上（`lfcc-4k`），每条语音的 60 维特征做逐句均值方差归一化（`cmvn`）。

| 种子 | EER % | min t-DCF | none | pstn | 2019 Dev EER % | EM 轮数（真人 / 伪造） | 训练耗时 s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 10.77 | 0.3918 | 8.57 | 13.26 | 10.13 | 57 / 44 | 583 |
| 43 | 10.50 | 0.3925 | 8.63 | 13.77 | 10.00 | 54 / 48 | 594 |
| 44 | 10.65 | 0.3926 | 8.67 | 13.67 | 10.12 | 56 / 50 | 609 |
| 平均 | 10.64 | 0.3923 | 8.62 | 13.57 | 10.08 | | |

其余信道条件的三种子平均 EER（%）：opus 9.11，g722 9.54，ulaw 10.18，alaw 10.94，gsm 11.64。

代价：无编解码条件的 EER 从 3.80–4.73% 升到 8.62%，2019 Dev EER 从 0 升到 10.08%。

来源：[experiments/la2021-lfcc-4k-cmvn/](experiments/la2021-lfcc-4k-cmvn/README.md)

## 6. 新前端下重新选 K（种子 42，按 2021 progress 选）

| K | progress EER % | 带编解码副本的 Dev EER % | 原始 Dev EER % |
|---:|---:|---:|---:|
| 64 | 13.01 | 13.11 | 12.83 |
| 128 | 11.81 | 12.24 | 11.97 |
| 256 | 11.34 | 11.95 | 11.54 |
| 512 | 11.02 | 10.52 | 10.16 |

三个种子（42 / 43 / 44）的 progress EER：K=128 为 11.81 / 11.88 / 11.99，K=512 为 11.02 / 10.45 / 10.79。

网格外的 K=1024 为 10.20%（种子 42），所以 512 是网格内最优，不是曲线最低点。这组数字由仓库外的探索代码生成，与仓库脚本的结果有约 0.1 个百分点的差异（K=512、种子 42 的 eval EER：探索代码 10.86%，仓库归档 10.77%）。

来源：[experiments/la2021-lfcc-4k-cmvn/k-selection/](experiments/la2021-lfcc-4k-cmvn/k-selection/README.md)（含 `k-selection.csv`）

## 7. 频带与 CMVN 的 2×2 消融（K=512，种子 42）

| 配置 | EER % | min t-DCF | 2019 Dev EER % | none | pstn |
|---|---:|---:|---:|---:|---:|
| 原始（`lfcc-spafe`，不归一化） | 33.52 | 0.8875 | 0.00 | 3.80 | 42.77 |
| 只改频带（`lfcc-4k`） | 20.94 | 0.6087 | 6.80 | 13.60 | 33.03 |
| 只加 CMVN | 16.81 | 0.5112 | 3.77 | 8.01 | 18.11 |
| 两项都开 | 10.77 | 0.3918 | 10.13 | 8.57 | 13.26 |

只改频带降 12.57 个百分点，只加 CMVN 降 16.71，两项都开降 22.75，小于两个单项之和 29.29，说明两项的收益有重叠。

来源：[experiments/la2021-lfcc-ablation/](experiments/la2021-lfcc-ablation/README.md)

# 二、LFCC-LCNN

## 共同设置

- 输入：前端设计与 GMM 最终配置相同（`lfcc-4k` 60 维加逐句 CMVN），但缓存精度、训练目标与帧使用方式不同。
- 定长：训练时每条取 400 帧（6.0 秒），长的随机裁剪，短的循环补足；打分不裁剪。
- 网络：9 个卷积层加 MFM、4 次最大池化、两层 BLSTM、时间平均、一个线性输出，共 269,729 个参数。
- 训练：加权 BCE（真人权重约 8.84），Adam，学习率 3e-4、每 10 轮减半，batch 64，最多 50 轮，早停耐心 10。
- 选轮：按 2021 progress（16,464 条）的 EER；eval 每个种子只评一次。

## 1. 基线 LCNN

| 种子 | 跑了 / 选中轮 | progress EER % | 2019 Dev EER % | eval EER % | min t-DCF | 设备 | 训练耗时 s |
|---:|---:|---:|---:|---:|---:|---|---:|
| 42 | 27 / 17 | 11.99 | 4.40 | 12.93 | 0.4643 | Mac MPS | 5037 |
| 44 | 23 / 13 | 12.66 | 3.38 | 14.00 | 0.4938 | Windows CUDA | 1542 |
| 45 | 27 / 17 | 12.71 | 3.81 | 13.35 | 0.4675 | Windows CUDA | 1796 |
| 平均 | | | | 13.43 | 0.4752 | | |

训练曲线：训练损失从第 1 轮的 0.44–0.51 降到选中轮的 0.0003–0.0007；progress EER 从第 1 轮的 13.7–16.5% 降到选中轮的 12.0–12.7%，之后回升到 13.3–13.7%（早停轮），触发早停。

结论：同一前端设计下，LCNN 基线比 GMM（10.64%）差。训练损失接近 0，说明模型对 2019 的干净数据过拟合。

来源：[experiments/la2021-lfcc-4k-cmvn-lcnn/](experiments/la2021-lfcc-4k-cmvn-lcnn/README.md)（`results/lcnn-seed-*/summary.json`、`history.csv`，`la2021/lcnn-seed-*/metrics.json`）

## 2. 探索阶段（仓库外，只看 progress，未打 eval）

每个实验固定跑 20 轮，比较第 11–20 轮 progress EER 的平均值（%）：

| 方案 | 种子 42 | 种子 43 |
|---|---:|---:|
| 基线 | 13.54 | 15.34 |
| 只换编解码副本 | 13.49 | 未给出 |
| 只加遮挡 | 11.16 | 14.39 |
| 两项都加 | 9.82 | 11.06 |

结论是两种增强单独使用都不可靠，合用才稳定改善。

来源：[experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/](experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)（“目的”一节）、[LCNN 探索记录](project-closeout/evidence/exploratory-lcnn-selection.md)（逐实验的种子对应）

## 3. 最终配方：编解码副本替换加遮挡

- 编解码副本：每条 Train 语音每轮以 0.5 的概率换成它的编解码副本。副本共 25,380 条，alaw、ulaw、g722、opus 各 6,345 条。
- 遮挡：时间遮挡 2 段，每段 0–40 帧；倒谱遮挡 2 段，每段 0–3 个系数。
- 其余与基线完全相同，三个种子都在 Mac MPS 上跑。

| 种子 | 跑了 / 选中轮 | progress EER % | 2019 Dev EER % | eval EER % | min t-DCF | 训练耗时 s |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 30 / 20 | 8.70 | 3.57 | 9.65 | 0.3968 | 5333 |
| 44 | 19 / 9 | 8.53 | 2.75 | 8.89 | 0.3562 | 3460 |
| 45 | 28 / 18 | 9.79 | 1.85 | 10.31 | 0.3914 | 4720 |
| 平均 | | | | 9.62 | 0.3815 | |

训练曲线：训练损失从第 1 轮的 0.63–0.67 降到选中轮的 0.04–0.11，约为基线的 100–160 倍（两个数量级），说明增强压住了过拟合；progress EER 从第 1 轮的 15.8–17.4% 降到选中轮的 8.5–9.8%。

按信道条件的三种子平均 EER（%，基线 → 新配方）：none 11.27 → 8.67；g722 11.32 → 8.88；opus 10.95 → 8.32；alaw 13.03 → 9.53；ulaw 12.89 → 9.59；gsm 14.87 → 10.64；pstn 15.76 → 10.43。

按攻击的三种子平均 EER（%，合并所有信道条件，取自各种子 `conditions.csv` 中信道为 `Pooled` 的行）：

| 攻击 | 基线 | 新配方 |
|---|---:|---:|
| A07 | 4.90 | 2.60 |
| A08 | 6.57 | 3.47 |
| A09 | 2.39 | 0.78 |
| A10 | 5.18 | 2.83 |
| A11 | 3.86 | 1.68 |
| A12 | 5.90 | 2.20 |
| A13 | 4.43 | 1.60 |
| A14 | 14.74 | 5.12 |
| A15 | 8.25 | 2.25 |
| A16 | 9.53 | 3.30 |
| A17 | 27.74 | 19.70 |
| A18 | 27.14 | 27.05 |
| A19 | 24.57 | 15.10 |

A18 几乎没有改善，A17 和 A19 仍在 15% 以上，是剩余误差的主要来源。

限定：

- 新配方三个种子的 eval EER 相差约 1.4 个百分点（8.89%–10.31%）。只有三个种子，不能据此给出方差估计。
- 基线的种子 44、45 在 Windows CUDA 上跑，新配方的三个种子都在 Mac MPS 上跑，所以逐种子的差值不是同机配对。三个种子平均值的比较不受影响。
- 基线种子 42 是在训练记录代码版本和系统信息之前跑的，`summary.json` 里没有这些字段。

来源：[experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/](experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)（`results/lcnn-seed-*/summary.json`、`history.csv`，`la2021/lcnn-seed-*/metrics.json`、`conditions.csv`），基线数字见 [experiments/la2021-lfcc-4k-cmvn-lcnn/](experiments/la2021-lfcc-4k-cmvn-lcnn/README.md)

# 三、最终对照

| 模型 | EER % | min t-DCF |
|---|---:|---:|
| LFCC-GMM，旧特征 K=128 | 30.16 | 0.8040 |
| LFCC-GMM，最终配置（三种子平均） | 10.64 | 0.3923 |
| LFCC-LCNN 基线（三种子平均） | 13.43 | 0.4752 |
| LFCC-LCNN 加增强（三种子平均） | 9.62 | 0.3815 |
| 官方 LFCC-GMM（分数文件复算） | 19.30 | 0.5758 |
| 官方 LFCC-LCNN（组织方分数文件复算，单次运行） | 9.26 | 0.3445 |

官方 LFCC-LCNN 的数字由组织方发布的分数文件复算，见 [official-references.json](project-closeout/evidence/official-references.json)。官方 LFCC-GMM 是本仓库用同一评测包对组织方发布的分数文件复算的结果，不是同配置对照，只能并列。

来源：[experiments/la2021-lfcc-gmm/](experiments/la2021-lfcc-gmm/README.md)、[experiments/la2021-lfcc-4k-cmvn/](experiments/la2021-lfcc-4k-cmvn/README.md)、[experiments/la2021-lfcc-4k-cmvn-lcnn/](experiments/la2021-lfcc-4k-cmvn-lcnn/README.md)、[experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/](experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)、[NEXT_STAGE_PLAN.md](NEXT_STAGE_PLAN.md)

# 四、数据来源上的说明

- 旧特征上 2021 的三个 K 的结果和组织方 LFCC-GMM 的复算见 [experiments/la2021-lfcc-gmm/](experiments/la2021-lfcc-gmm/README.md)。
- 选 K 一节、第一次 GMM 前端筛选和 LCNN 探索阶段的数字来自仓库外的探索代码，生成这些数字的脚本不在仓库。已归档的记录：选 K 见 [k-selection](experiments/la2021-lfcc-4k-cmvn/k-selection/README.md)（含 `k-selection.csv` 和 `selected_k.json`）；K=128、种子 42 的 GMM 前端筛选共 15 次运行，汇总表见 [exploratory-gmm-screening.md](project-closeout/evidence/exploratory-gmm-screening.md)，其中 9 次（raw、cms、cmvn、vadcmvn、sw3s、aug-cmvn、4k-cmvn、4k-aug-cmvn、tel-aug-cmvn）的 `metrics.json` 和 `config.json` 在 [exploratory-gmm/](project-closeout/evidence/exploratory-gmm/)，另 6 次只有汇总表里的数字；LCNN 探索阶段的逐实验汇总（选中轮、progress 与 Dev EER、第 11–20 轮窗口均值、配方对比）见 [exploratory-lcnn-selection.md](project-closeout/evidence/exploratory-lcnn-selection.md)，只有汇总表，没有逐轮曲线，也没有对应的训练和汇总脚本。
- 各节点用的 Dev 规模不同（60 / 1,200 / 24,844 条），不同节点之间的 Dev EER 不能直接比较。
