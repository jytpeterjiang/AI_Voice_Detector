# LA 小样本训练与评分计划及后续研究路线

> **说明：** 本文是早期小规模试跑阶段的规划与记录，正文保留原样。后续阶段的结果见 [关键节点实验报告](PROJECT_EXPERIMENT_REPORT.md) 和 [训练里程碑](TRAINING_MILESTONES.md)。

首轮已用 LFCC-GMM 跑通真实语音的训练与开发集评分。参与者应能沿着音频 ID，从协议找到音频和标签，再解释一条开发集音频的最终分数。

为便于团队复现，每次实验记录代码提交和抽样清单，数据目录在运行时指定。

## 首轮抽样方案

从 ASVspoof 2019 LA 官方训练集和开发集协议中分别无放回抽样，共 180 条音频。

| 官方划分 | 真人（bonafide） | 伪造（spoof） | 合计 | 用途 |
| --- | ---: | ---: | ---: | --- |
| 训练集 | 60 | 60（A01–A06 各 10 条） | 120 | 提取 LFCC，分别拟合真人和伪造 GMM |
| 开发集 | 30 | 30（A01–A06 各 5 条） | 60 | 用已训练的两个模型逐条评分，计算 EER |

1. 以官方协议中的音频 ID 为准。真人单独抽样，伪造按攻击类型分六组。每组内按说话人轮流抽取，尽量覆盖不同说话人。
2. 固定抽样种子为 `42`。抽样前按 ID 排序，再用该种子打乱说话人顺序和各说话人的候选音频。选满配额后用同一随机数生成器打乱各划分的输出顺序，避免训练协议按说话人或攻击类型成块排列。
3. 保存两份有序子协议，保留原协议字段，以便从 ID 查回说话人、攻击类型和真假标签。核对配额、ID 唯一性、对应音频可读，以及训练集和开发集的说话人无交集。后续复跑直接使用同一份清单和顺序。

### 为什么选 120 条训练、60 条开发

LA 的 LFCC-GMM 代码按类别筛选训练协议，从该类第 1 条起每隔 10 条取一条，用这些音频的特征帧初始化模型。每类 60 条可给各自的 GMM 提供 6 条初始化音频，随后 EM 迭代会使用该类全部 60 条。把较多样本留给训练，有助于观察初始化和完整迭代之间的区别。

开发集每类 30 条，便于逐条对照两个模型的分数。真假等量方便检查两类错误，伪造样本等额分配可让六种攻击都进入训练和评分。每类 30 条意味着一条音频就占该类的 1/30（约 3.3%），因此本轮 EER 只用于核验评分与评测流程，正式性能结论留待完整评测。

## 分步观察与验收

| 阶段 | 观察内容 |
| --- | --- |
| 核对样本 | 按上表核对两份子协议，并各选一条真人和伪造音频，从 ID 查回标签和文件。 |
| 提取特征 | 核对 `feature-example.json` 的 `shape_coefficients_frames`。例如 `[60, 139]` 表示 60 个系数、139 帧，每一列是一帧。转置后为 `[139, 60]`，GMM 按行对每帧的 60 维特征打分。 |
| 训练模型 | 分别用真人和伪造训练音频拟合两个 GMM，观察初始化、EM 迭代和最终保存的模型。 |
| 开发集评分 | 跟踪一条开发音频在两个模型下的平均对数似然及两者之差，再把整批分数按 ID 对回开发集标签并计算 EER。 |

建议的跑通标准是每条开发音频恰好对应一个有限分数，并能用两个模型的得分复核其中一条。小样本 EER 用于理解评测流程。

## 分步运行

在仓库根目录使用 Python 3.13 环境。下面的 `/path/to/LA` 表示包含 `ASVspoof2019_LA_cm_protocols`、`ASVspoof2019_LA_train` 和 `ASVspoof2019_LA_dev` 的目录。将其替换为数据所在位置，三个阶段使用同一数据目录和实验输出目录。

```sh
python -m pip install -r ASVspoof_2021/requirements-gmm.txt
python scripts/la_small_run.py prepare --data-root "/path/to/LA" --run-dir "../la-run-01"
python scripts/la_small_run.py train   --data-root "/path/to/LA" --run-dir "../la-run-01"
python scripts/la_small_run.py score   --data-root "/path/to/LA" --run-dir "../la-run-01"
```

| 运行后 | 可以查看的输出（相对于实验输出目录） |
| --- | --- |
| `prepare` | `prepare/train.txt` 和 `prepare/dev.txt` 保留官方五列及抽样顺序。该阶段会解码所有入选音频；`prepare/feature-example.json` 给出一条训练音频的 ID、时长、特征矩阵形状及前两帧的系数。 |
| `train` | 终端显示 GMM 初始化和 EM 迭代日志。`train/model.pkl` 保存两类模型的最终参数，`train/config.json` 记录种子、分量数和 Git 提交。首轮每个模型使用 **2 个高斯分量**以便快速观察流程，LA 完整基线配置为 512 个。 |
| `score` | `score/scores.txt` 每行是开发音频 ID 与分数。`score/score-examples.json` 各给一条真人和伪造样本，真人模型的平均对数似然减去伪造模型的平均对数似然即为最终分数。`score/metrics.json` 记录评分条数、开发集 EER（百分数）以及对应阈值。 |

每个阶段成功后才发布对应输出目录。中途报错可以修正后重跑该阶段；要重做已完成的实验，请另选一个新的实验输出目录。

## LFCC-GMM｜小样本测试后的研究路线与阶段验收

当前已经跑通 ASVspoof 2019 LA → LFCC → Bona fide/Spoof GMM → 开发集评分 → EER 的真实数据流程。

**下一阶段建议先完成 LFCC-GMM 的模型分析、正式 Baseline 和泛化评估，再扩展 CQCC 与深度学习模型。**

> **更新（2026-11-21）：** 下面 A/B/C 各项除 B3 外均已完成，LFCC-GMM 这条线到此收尾。后续的深度模型对照、Demo 和展示安排见 [NEXT_STAGE_PLAN.md](NEXT_STAGE_PLAN.md)。原有规划内容保留不动，各项的现状写在对应位置，规划与实际的出入见文末“规划与实际的出入”。

| 项目 | 状态 | 依据 |
| --- | --- | --- |
| A 小样本验证 | 已完成 | 本文前半部分的小样本流程与 K=2 结果 |
| B1 EM 收敛 | 已完成 | [la-em-convergence](experiments/la-em-convergence/README.md) |
| B2 K 复杂度 | 已完成 | [la-gmm-complexity](experiments/la-gmm-complexity/README.md)、[la-full-k-grid](experiments/la-full-k-grid/README.md)（K=2–512） |
| B3 数据量–EER | 未做，可选 | 不影响结论，时间不够只在报告的后续工作里提 |
| C1 中等规模标定 | 没有单独做 | 直接做了全量，见 C2 |
| C2 完整 K=512 基线 | 已完成 | [la-full-k-grid](experiments/la-full-k-grid/README.md) |
| C3 2021 LA 评测 | 已完成 | [la2021-lfcc-gmm](experiments/la2021-lfcc-gmm/)、[la2021-lfcc-4k-cmvn](experiments/la2021-lfcc-4k-cmvn/README.md) |

### A. 小样本验证（Feasibility）

已完成基本训练和评估流程：

- LFCC 特征提取与 GMM 训练可运行。
- 120 Train / 60 Dev、K=2 的首轮 EER 为 6.67%。
- 已能保存模型参数、逐条分数、实验配置及日志。
- LFCC 特征形状为 `[60, T]`，输入 GMM 前转置为 `[T, 60]`。

目前的小样本结果主要用于验证实验链路，不作为正式基准性能。

**现状：已完成。** 本文前半部分的小样本流程已跑通。

### B. 模型分析（Model Study）

| 任务                  | 研究内容                                   | 产出            |
| ------------------- | -------------------------------------- | ------------- |
| B1 · EM Convergence | 改变 EM 迭代上限，分析 Log-Likelihood 与 Dev EER | 收敛曲线、EER 对照   |
| B2 · GMM Complexity | 改变高斯分量数 K，分析模型复杂度                      | K–EER 曲线、训练成本 |
| B3 · Dataset Size   | 增加训练样本，分析性能与稳定性                        | 数据量–EER 曲线    |

**B1 已有初步结果：**

使用 120 条训练音频和固定的 1,200 条开发音频：

| EM 上限 | Real 实际轮数 | Fake 实际轮数 | Dev EER |
| ----- | --------- | --------- | ------- |
| 10    | 5         | 10        | 11.67%  |
| 20    | 5         | 14        | 12.17%  |
| 30    | 5         | 14        | 12.17%  |

Spoof GMM 在第 14 轮满足收敛条件，但充分收敛并没有降低 Dev EER。

这说明 **训练 Log-Likelihood 的改善不保证泛化指标改善**。该实验与此前 60 条 Dev 的结果不是同一评价规模，不能直接比较 EER。

接下来优先进行 B2，并根据资源情况完成必要的 B3。

**现状（2026-11-21 更新）：**

- **B1 已完成。** 结果与图见 [la-em-convergence](experiments/la-em-convergence/README.md)。
- **B2 已完成。** 2,400 条训练、1,200 条开发音频的 K=2–16 对照见 [la-gmm-complexity](experiments/la-gmm-complexity/README.md)；完整 Train / Dev 的 K=2–512 网格见 [la-full-k-grid](experiments/la-full-k-grid/README.md)，其中 K=128 和 K=256 的 Dev EER 为 0，K=512 为 0.00224%。
- **B3 未做，定为可选。** 它不影响结论，时间不够就只在报告的后续工作里提。

### C. 正式 LFCC-GMM Baseline

**C1 · 中等规模资源标定**

建议先使用约 2,000 Train / 1,000 Dev、K=64 的配置，检查特征提取和模型训练的耗时、内存及磁盘需求。

**现状：没有单独做。** 直接做了全量训练，资源需求在 C2 中一并记录。

**C2 · 完整 Baseline 训练**

使用 ASVspoof 2019 LA 官方 Train/Dev，参考官方 LFCC-GMM 的完整配置（K=512）。

需要确保：

- 执行完整 EM，而非仅初始化。
- 保存并加载最终模型参数，不使用初始化 checkpoint 作为最终模型。
- 固定训练配置、随机种子和数据协议。
- 保存完整实验记录，确保可复现。

**现状：已完成。** 完整 Train / Dev 的 K=2–512 全部训练完成，每个 K 运行一次，种子 42，记录和复算命令见 [la-full-k-grid](experiments/la-full-k-grid/README.md)。

**C3 · 独立泛化评估**

冻结模型和超参数后，使用 ASVspoof 2021 LA Evaluation：

- 计算 EER。
- 使用必要的官方评估信息计算 min t-DCF。
- 与适用的官方 Baseline 结果比较。
- 分析不同攻击类型和音频条件下的错误。

2021 Evaluation 不应参与模型选择和超参数调整。

**现状：已完成。** 旧特征（K=128 / 256 / 512）的评测见 [la2021-lfcc-gmm](experiments/la2021-lfcc-gmm/)，真实 0–4 kHz 特征加逐句归一化的 K=512（三个种子）见 [la2021-lfcc-4k-cmvn](experiments/la2021-lfcc-4k-cmvn/README.md)。官方 LFCC-GMM 分数文件由本仓库用同一评测包复算，见 [official](experiments/la2021-lfcc-gmm/official/metrics.json)。

## 规划与实际的出入

以下数字以各实验目录的 README 和 `metrics.json` 为准。

1. **特征频带与归一化。** 原规划按“参考官方完整配置”假设特征是 0–4 kHz。实际上旧特征因 spafe 0.3.3 的频点标注问题，滤波器覆盖真实 0–8 kHz。改为真实 0–4 kHz 并加逐句均值方差归一化后，2021 LA eval 合并 EER 从旧特征 K=128 的 30.16%（K=512 为 33.52%）降到三个种子平均 10.64%（K=512，min t-DCF 均值 0.3923）。官方 LFCC-GMM 分数文件的合并 EER 为 19.30%（min t-DCF 0.5758），它不是同配置对照，只能并列参考。代价是干净条件变差：无编解码 EER 从旧特征 K=128 的 4.73% 升到 8.62%。详见 [la2021-lfcc-4k-cmvn](experiments/la2021-lfcc-4k-cmvn/README.md)。
2. **选择过程与“冻结后再评测”不完全一致。** 2019 Dev 在 K≥128 时已饱和（K=128、256 的 EER 为 0，K=512 为 0.00224%），无法用来选 K。新配置的 K 是按 2021 progress 子集和带编解码副本的 2019 Dev，在 {64, 128, 256, 512} 内选的；频带和归一化方式的选择过程中 eval 指标是可见的。这与上文“2021 Evaluation 不应参与模型选择和超参数调整”的要求不完全一致，所以新配置的 eval 数值不是严格意义上的留出测试结果。
3. **固定阈值的跨库问题只是减轻，没有解决。** 沿用 2019 Dev 的 EER 阈值，新配置三个种子在 2021 eval 上的误拒率为 17.94% / 18.01% / 16.87%，误接收率为 7.50% / 7.29% / 7.76%（见新目录 README 和各模型的 `verification.json`）。旧配置 K=128 / 256 / 512 的误拒率为 69.17% / 56.32% / 40.84%，误接收率为 11.91% / 15.19% / 27.09%。真人被大量误拒的现象明显减轻，但误拒和误接收仍不对称，阈值没有校准好。

**结论：LFCC-GMM 这条线到此收尾，不再继续调参。**
