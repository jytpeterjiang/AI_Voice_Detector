# AI Voice Detector 关键节点实验数据与项目收尾报告

核验日期：2026-11-30（Asia/Taipei）。原仓库：[jytpeterjiang/AI_Voice_Detector](https://github.com/jytpeterjiang/AI_Voice_Detector)。

本项目的可核验主线已经完成从 LFCC-GMM 流程验证、完整数据训练、跨年泛化诊断，到频带与归一化消融、LCNN 多种子对照和训练增强。核心结论是：2019 Dev 上接近零的错误率不能代表跨年和信道变化下的表现；真实频带修正与 CMVN 明显改善 GMM，LCNN 还需要适合自身的训练增强。**目前可从仓库逐条分数复算的增强 LCNN 三种子平均 EER 为 9.61640%，min t-DCF 为 0.381453。** WavLM 的 3.49% 是另一条实验线的提交者报告值，因原始产物未提交，本次没有将它列为已复算最佳结果。

这份文档是实验数据与证据汇总，不等同于课程论文、展示幻灯片或 Demo 已完成。原计划中的这些交付物没有在本次审阅范围内找到完整可交付版本。

## 1 审阅范围与数据口径

审阅覆盖原仓库主分支、当时开放的 PR #16/#17/#19/#20 及相关历史提交；项目目标、文献与数据说明；GMM/LCNN 训练、特征、评分、验证、跨平台和增强代码；归档模型、协议、分数、日志；本地探索目录及历史运行。审阅时仓库中的官方 LA/PA/DF 基线包与 Conformer 教学笔记本属于参考实现，不能直接把其附带输出当作本项目实测结果；该笔记本后来已从仓库移除。独立 PR #17 的 LCNN 和 WavLM 源码也已审阅，但缺少评分数据，证据等级不同。

| 集合 | 试验数 | 用途与边界 |
|---|---:|---|
| ASVspoof 2019 LA Train | 25,380（真人 2,580；伪造 22,800） | 主线完整训练；与 Dev 说话人不重叠 |
| ASVspoof 2019 LA Dev | 24,844（真人 2,548；伪造 22,296） | 开发指标、固定阈值；不能代替跨年评测 |
| ASVspoof 2021 LA 全协议 | 181,566 | 每个归档模型的评分覆盖范围 |
| 2021 LA progress | 16,464 | 改进 GMM 选 K、主线 LCNN 选轮次与配方探索 |
| 2021 LA eval | 148,176（真人 14,816；伪造 133,360） | 本报告主要 EER 和 min t-DCF 的统一分母 |
| 2021 LA hidden | 16,926 | 有分数；本报告不计算该子集性能 |

EER 单位均为百分数，越低越好；min t-DCF 无量纲，越低越好。pooled EER 是合并所有试验后计算的 EER，不是各信道 EER 的算术均值。多种子均值是各次 EER 的算术均值，不是分数融合后的 EER。分数越高越像真人。除明确说明，本报告保留 2–5 位小数；完整精度见 [verified-results.csv](project-closeout/verified-results.csv)。

**证据分层：**“本次复算”指读取保存的协议、模型哈希和逐条分数重新核对指标，不代表重新训练全部模型；“探索记录”来自本地历史实验，口径与正式归档不同；“提交者报告”只有代码和文字数值，尚不能独立复算。不对缺失数据补值。

## 2 关键节点时间线

日期按提交记录整理，反映归档时间，不一定是实际训练开始时间。

| 时间 | 节点 | 证据或提交 | 实际产出 |
|---|---|---|---|
| 11 月 16–18 日 | 文献、数据与运行基础 | PR #1/#3；`1ecd13d`、`17f9930` | 修复共享模块、LFCC/CQCC 依赖与评测入口；不是全量官方复现 |
| 11 月 19 日 | 180 条真实音频流程 | PR #5；`bb40557` | 120 Train / 60 Dev，K=2，EER 6.66667% |
| 11 月 20 日 | EM 收敛与复杂度 | PR #6/#9；`cc2ca6e`、`355fceb` | 训练似然改善不保证 Dev EER 改善；固定划分对比 K |
| 11 月 20 日 | 完整 Train/Dev 网格 | `4eff11b` | 九组 K；K=128/256 的 Dev EER 为 0 |
| 11 月 20–21 日 | 跨年失效与 PCM 修正 | PR #11；`c80a208`、`5c8f18c` | 181,566 条 PCM 核验；修正后旧 GMM eval EER 约 29–34% |
| 11 月 21 日 | 真实 4 kHz 加 CMVN | `0d46a70`、`41e7505` | GMM 三种子平均 EER 10.63939% |
| 11 月 23–25 日 | 主线 LCNN 与增强 | PR #16；`6858924` | 两种配方各三个种子，增强平均 EER 9.61640% |
| 11 月 30 日合并 | 独立消融与 K 选择归档 | PR #19 `4abf5aa`；PR #20 `e8c05b5` | 分离频带/CMVN 贡献；保留 K 选择依据 |
| 11 月 23 日记录 | 独立 LCNN 与 WavLM | PR #17 `dac6aff` | 已提交实验说明与代码；原始评分产物缺失 |

## 3 小样本流程与 EM 收敛

首次真实运行用 120 条训练音频（真人/伪造各 60）、60 条 Dev（各 30），每类 K=2，seed 42，Dev EER 为 **6.66667%**。这用于验证协议、特征、两个 GMM、保存和评分链路；单个样本占一类的 3.33%，不适合据此评价最终性能。本次从历史运行复制了小体积的协议、分数及指标到 [first-real-run](project-closeout/evidence/first-real-run/)，并重新计算 EER。

EM 实验固定 120 Train、1,200 Dev、K=2、seed 42：

| EM 上限 | 真人实际更新 | 伪造实际更新 | Dev EER % |
|---:|---:|---:|---:|
| 10 | 5 | 10 | 11.66667 |
| 20 | 5 | 14 | 12.16667 |
| 30 | 5 | 14 | 12.16667 |

伪造模型第 14 轮达到 `abs(ΔLL) < 0.001`；继续优化训练似然使 Dev EER 上升 0.50 个百分点。20 与 30 轮上限实际使用相同最终模型。不能把这组 1,200 条 Dev 的 12.17% 与首次 60 条 Dev 的 6.67% 直接解释为退化。来源：[收敛配置](experiments/la-em-convergence/summary.json)、[逐轮轨迹](experiments/la-em-convergence/trajectory.csv)、[评分文件](experiments/la-em-convergence/)。本次从两份评分文件独立复算通过。

另一个重要工程节点是 PR #8：正式 LFCC-GMM 入口执行全量 EM 并导出最终参数，避免评分误用初始化模型。合成数据回归测试只证明链路可用，不列入真实性能表。

## 4 GMM 复杂度与完整数据训练

中等规模实验固定 2,400 Train、1,200 Dev，每类用同一组 6 条音频初始化，seed 42。K=2/4/8/16 的 Dev EER 分别为 **12.50% / 8.66667% / 1.66667% / 0.33333%**，两类训练耗时分别为 1.51/3.04/5.99/8.64 秒。本次复算全部 4,800 个 Dev 分数。初始化达到迭代上限等警告已在原记录中保留，不能隐去。来源：[完整精度复杂度表](experiments/la-gmm-complexity/comparison.csv)。

完整 25,380 Train / 24,844 Dev，旧 `lfcc-spafe` 前端、不归一化、seed 42：

| 每类 K | Dev EER % | 真人 / 伪造 EM 更新 | 两类训练秒 |
|---:|---:|---:|---:|
| 2 | 10.74993 | 4 / 3 | 2.27 |
| 4 | 6.98684 | 11 / 46 | 12.22 |
| 8 | 2.66421 | 6 / 23 | 8.65 |
| 16 | 0.55504 | 17 / 45 | 20.43 |
| 32 | 0.07961 | 30 / 58 | 40.81 |
| 64 | 0.04429 | 76 / 56 | 77.11 |
| 128 | 0 | 54 / 73 | 180.40 |
| 256 | 0 | 66 / 62 | 331.00 |
| 512 | 0.00224 | 76 / 79 | 862.58 |

来源：[comparison.csv](experiments/la-full-k-grid/results/comparison.csv)。训练耗时只含两类初始化与全量 EM，不含特征准备、评分；测于 Apple M4 环境，不是通用硬件基准。九组共 **223,596 条 Dev 分数**本次复算通过。K=128 是这批中达到 0% 的最小配置；这仅对该 Dev 成立。K=512 的 0.00224% 对应 EER 工作点 0 条真人误拒、1 条伪造误接收。

## 5 跨年失效与音频真实性核验

冻结上述模型，评分 2021 LA，再在 eval 子集计算：

| 旧前端 K | 2019 Dev EER % | 2021 eval EER % | min t-DCF |
|---:|---:|---:|---:|
| 128 | 0 | 30.15665 | 0.804005 |
| 256 | 0 | 28.98232 | 0.830077 |
| 512 | 0.00224 | 33.51768 | 0.887508 |

这证实本实验中开发集近乎完美并不能预测跨年性能；2021 的攻击组成、语音及信道条件同时变化，不能把全部差值单独归因于电话信道。各信道分解支持继续研究信道鲁棒性。来源：[旧模型评测目录](experiments/la2021-lfcc-gmm/)。

PCM 核验发现此前 **19,839 个文件**存在解码不一致。修复后 181,566 条全部以 FLAC STREAMINFO MD5 核对；来源分别为 soundfile 101,921 条、predictor-1 恢复 79,607 条、predictor-4 35 条、predictor-8 3 条。K=128/256/512 的 EER 从 30.23127/28.97632/33.49781 修正为上表数值。本文只使用修正后的结果。来源：[pcm-audit.json](experiments/la2021-lfcc-gmm/pcm-audit.json) 和 [逐条 PCM 清单](experiments/la2021-lfcc-gmm/pcm-manifest.csv.gz)。本次核验清单哈希与协议覆盖，并补跑真实文件解码测试；没有重新解码全部 181,566 条音频。

## 6 真实频带修正与 CMVN 独立消融

旧实现把 513 个 FFT 频点标成 `linspace(0,4000)`，实际对 16 kHz 音频覆盖 0–8 kHz。新实现按真实 FFT 频率布置 70 个三角滤波器，使 4 kHz 以上权重为零。分帧仍为 30 ms / 15 ms，FFT 1024，20 个倒谱加一、二阶差分，共 60 维。CMVN 对每条语音每维减均值，再除以总体标准差加 1e-8。

以下四组固定完整训练集、每类 K=512、seed 42：

| 配置 | 特征 / 归一化 | 2019 Dev EER % | 2021 eval EER % | min t-DCF |
|---|---|---:|---:|---:|
| 原始 | lfcc-spafe / none | 0.00224 | 33.51768 | 0.887508 |
| 只修正频带 | lfcc-4k / none | 6.79902 | 20.94344 | 0.608653 |
| 只做 CMVN | lfcc-spafe / cmvn | 3.77206 | 16.80627 | 0.511161 |
| 两者结合 | lfcc-4k / cmvn | 10.12648 | 10.76662 | 0.391840 |

频带单项下降 12.57424 个百分点，CMVN 单项下降 16.71141 个百分点，结合下降 22.75106 个百分点。两个单项收益不能相加；描述性交互差值为 −6.53459 个百分点。只做了一个种子的独立消融，不能据此宣称统计显著交互或严格因果解释。来源：[消融归档](experiments/la2021-lfcc-ablation/README.md)。

![已复算消融及三种子比较](project-closeout/verified-results.png)

图左是同 K 同种子的消融；图右每个点代表一次运行，竖线表示均值，不是置信区间。

改进 GMM 三种子正式归档数据如下：

| 种子 | 2019 Dev EER % | 2021 eval EER % | min t-DCF | 训练秒 |
|---|---|---|---|---|
| 42 | 10.12648 | 10.76662 | 0.391840 | 583.28 |
| 43 | 10.00482 | 10.50228 | 0.392459 | 593.90 |
| 44 | 10.11751 | 10.64926 | 0.392641 | 608.78 |

均值 EER **10.63939%**，min t-DCF **0.392313**。来源：[改进 GMM](experiments/la2021-lfcc-4k-cmvn/README.md)。代价是干净 Dev 与无编解码条件变差：无编解码三种子平均 EER 为 8.62%，旧 K=512 为 3.80%。这不是所有条件下均有收益。

## 7 K 选择与探索结果不能混为一套数据

前端确定之后，在探索代码中按 2021 progress EER 选择 K；相差不超过 0.05 个百分点才比较带编解码副本的 2019 Dev，再并列选小 K。

| K | progress EER % | 带编解码 Dev pooled EER % |
|---:|---:|---:|
| 64 | 13.01 | 13.11 |
| 128 | 11.81 | 12.24 |
| 256 | 11.34 | 11.95 |
| 512 | 11.02 | 10.52 |

选中 512；后续网格外 K=1024 的 progress 为 10.20%，所以不能称 512 为全局最优。来源：[K 选择 CSV](experiments/la2021-lfcc-4k-cmvn/k-selection/k-selection.csv)、[选择规则原件](experiments/la2021-lfcc-4k-cmvn/k-selection/selected_k.json)。

探索缓存使用 float32，正式 GMM 缓存使用 float64。seed 42 因初始化对舍入敏感进入不同局部最优，探索 eval 为 **10.85923%**，正式归档为 **10.76662%**；不能择优拼接。seed 43/44 的指标一致。探索代码的带编解码 Dev 不是当前仓库可直接重建的正式集合。

探索阶段 K=128、seed 42 的负结果也应保留：

| 探索运行 | eval EER % | min t-DCF |
|---|---|---|
| raw-k128-s42 | 30.16 | 0.8040 |
| cms-k128-s42 | 18.14 | 0.5345 |
| cmvn-k128-s42 | 16.12 | 0.4844 |
| vadcmvn-k128-s42 | 36.06 | 0.9395 |
| sw3s-k128-s42 | 17.37 | 0.5578 |
| aug-cmvn-k128-s42 | 15.90 | 0.4501 |
| 4k-cmvn-k128-s42 | 12.06 | 0.4020 |
| 4k-aug-cmvn-k128-s42 | 12.53 | 0.4090 |
| tel-aug-cmvn-k128-s42 | 12.54 | 0.4459 |

这些值来自 [探索指标原件](project-closeout/evidence/exploratory-gmm/) 与 [筛选记录](project-closeout/evidence/exploratory-gmm-screening.md)，不与正式 float64 结果混用。本次保存了 metrics/config 内容（仅替换机器路径前缀，原件哈希另存于 exploratory-source-provenance.json），未重新复算这些探索分数。VAD 加 CMVN 明显变差；更复杂增强并非自动更好。**频带与归一化的选择过程已经看过 eval，整个主线不能描述成完全未接触测试集的盲测。**

## 8 LCNN 基线与编解码加遮挡增强

主线 LCNN 使用相同名称的真实 4 kHz、60 维 LFCC 和逐句 CMVN；缓存为 float32。模型为九卷积 MFM、四次池化、两层 BLSTM 残差、时间均值与线性输出，共 **269,729 参数**。训练随机截取/重复到 400 帧，评分使用全句或循环补足；这与 GMM 的帧级密度建模、全帧使用和 float64 缓存不同，因此是同前端设计的系统比较，不能把差值完全解释为“仅替换分类器”。

Adam lr 3e-4，每 10 轮减半，batch 64，最多 50 轮，patience 10；按 progress EER 保存最优轮。原始 Train 中真人较少，BCE 的真人权重为 22800/2580。增强版每轮以 0.5 概率把语音换成其固定编解码副本（alaw/ulaw/g722/opus 各 6,345 条），加 2 段最多 40 帧时间遮挡和 2 段最多 3 个倒谱系数遮挡；增强仅作用于训练。

| 系统 | 种子 | 2019 Dev EER % | 选中轮 / 实际轮 | 2021 eval EER % | min t-DCF | 训练及选模型分钟 |
|---|---|---|---|---|---|---|
| LCNN 基线 | 42 | 4.3955 | 17 / 27 | 12.9319 | 0.464285 | 84.0 |
| LCNN 基线 | 44 | 3.3762 | 13 / 23 | 13.9983 | 0.493815 | 25.7 |
| LCNN 基线 | 45 | 3.8074 | 17 / 27 | 13.3519 | 0.467491 | 29.9 |
| LCNN 编解码加遮挡 | 42 | 3.5708 | 20 / 30 | 9.6455 | 0.396751 | 88.9 |
| LCNN 编解码加遮挡 | 44 | 2.7483 | 9 / 19 | 8.8904 | 0.356194 | 57.7 |
| LCNN 编解码加遮挡 | 45 | 1.8507 | 18 / 28 | 10.3133 | 0.391414 | 78.7 |

| 系统与口径 | 种子数 | EER 均值 % | 种子极差 % | min t-DCF 均值 |
|---|---|---|---|---|
| GMM 4 kHz 加 CMVN | 3 | 10.63939 | 10.50228–10.76662 | 0.392313 |
| 同前端 LCNN 基线 | 3 | 13.42737 | 12.93194–13.99829 | 0.475197 |
| 同前端 LCNN 编解码加遮挡 | 3 | 9.61640 | 8.89038–10.31331 | 0.381453 |

增强相对同前端 LCNN 基线均值下降 **3.81097 个百分点（相对下降 28.38%）**。与改进 GMM 均值相比低约 1.02 个百分点，但前端数值精度、训练目标、模型选择与数据增强均存在差异，不是单因素对照。

基线 seed 42 用 Mac MPS，44/45 用 Windows CUDA；增强三个种子均用 Mac MPS。平台差异会影响逐种子对照和组均值的归因；平均不会消除这个混杂。三个种子只提供描述性稳定性信息，不能据此宣称普遍显著优势。基线 seed 42 没有完整代码版本/系统字段，需保留这个溯源缺口。来源：[基线](experiments/la2021-lfcc-4k-cmvn-lcnn/)、[增强](experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/)。

LCNN 探索使用 progress 和 Dev。两轮记录显示：完整频带单独使用的后十轮 progress 平均 EER 为 19.01%，并未改善；4 kHz 下编解码加遮挡两个种子的该均值为 9.82%/11.06%。这些是“11–20 轮 progress 的均值”，不是最终 eval EER。详见 [LCNN 配方选择记录](project-closeout/evidence/exploratory-lcnn-selection.md)。增强配方的最终 eval 是配方确定后的评分，但整体研究仍继承前端探索看过 eval 的限制。

## 9 信道与固定阈值

下表是每种系统三个种子的分信道 EER 算术均值，单位 %，来源为各自的 `conditions.csv`：

| 信道 | 改进 GMM 三种子均值 | LCNN 基线三种子均值 | LCNN 增强三种子均值 |
|---|---|---|---|
| none | 8.62 | 11.27 | 8.67 |
| alaw | 10.94 | 13.03 | 9.53 |
| pstn | 13.57 | 15.76 | 10.43 |
| g722 | 9.54 | 11.32 | 8.88 |
| ulaw | 10.18 | 12.89 | 9.59 |
| gsm | 11.64 | 14.87 | 10.64 |
| opus | 9.11 | 10.95 | 8.32 |

PSTN 仍是较难条件。不能将七信道平均替代 pooled EER；progress 只含部分信道，也不能和 eval 的七信道均值直接相比。

把原始 2019 Dev 阈值直接搬到 2021 eval，改进 GMM 三种子的 FRR 为 **17.94% / 18.01% / 16.87%**，FAR 为 **7.50% / 7.29% / 7.76%**。旧 K=128/256/512 的 FRR 为 69.17%/56.32%/40.84%，FAR 为 11.91%/15.19%/27.09%。阈值迁移已有改善，但两类错误仍不对称；这不等同于可部署阈值已校准。旧 K=128/256 使用 Dev 两类分数间中点，其余使用 Dev EER 阈值，比较需保留该差异。来源为各结果目录的 `verification.json`，本次逐项复核。

## 10 组织方参考系统

以下由组织方发布的分数重新计算；不是本项目训练所得，也不是与本项目同配方的消融。

| 组织方发布系统 | eval EER % | min t-DCF |
|---|---|---|
| LFCC-GMM | 19.29667 | 0.575787 |
| CQCC-GMM | 15.61806 | 0.497418 |
| LFCC-LCNN | 9.26008 | 0.344510 |
| RawNet2 | 9.50192 | 0.425745 |

本次从四份完整官方分数与同一 eval 协议复算；分数哈希及完整精度见 [official-references.json](project-closeout/evidence/official-references.json)。增强 LCNN 的 9.61640% / 0.381453 仍高于官方 LFCC-LCNN 的 9.26008% / 0.344510，不能用最好种子 8.89% 替代三种子均值宣布整体超过官方。

## 11 PR 17 独立 LCNN 与 WavLM 结果及未解决问题

来源固定为 [PR #17](https://github.com/jytpeterjiang/AI_Voice_Detector/pull/17)，head `dac6aff6ca7594f4952b1cd5c3caef294e24977a`。它与主线 LCNN 的结构、前端和选模型方式不同：20 ms / 10 ms、FFT 512、60 个滤波器、五块卷积，不能与前面的 269,729 参数模型混称同一个 LCNN。

提交者文字报告的独立 LCNN 结果：

| 集合 | 试验数 | EER % | 其他 |
|---|---:|---:|---|
| 2019 Dev | 24,844 | 1.65 | TPR@1%FPR 0.964 |
| 2019 Eval | 71,237 | 10.97 | TPR@1%FPR 0.305 |
| 2021 LA eval 中心窗口 | 148,176 | 12.78 | min t-DCF 0.4790 |
| 2021 LA eval 多窗口均值 | 148,176 | 13.02 | min t-DCF 0.4788 |
| 2021 DF eval 中心窗口 | 533,928 | 26.81 | 多窗口均值 EER 27.23% |

来源：[LCNN 结果原文](https://github.com/zhaozefeng67-blip/AI_Voice_Detector/blob/dac6aff6ca7594f4952b1cd5c3caef294e24977a/docs/experiments/deeplearning_experiments/LCNN/LCNN)。上述均为提交者报告，本次未复算。

WavLM 报告值：

| 配置 | 2021 LA eval EER % | min t-DCF |
|---|---:|---:|
| L12 mean 冻结起点 | 12.32 | 0.5274 |
| L9 mean | 7.18 | 0.3478 |
| L6 mean | 5.99 | 0.3307 |
| L9 meanstd | 7.43 | 0.3577 |
| L12 meanstd | 12.31 | 0.4889 |
| L6 加两份增强副本 | 3.49 | 0.2711 |
| L6 加声学条件代理 | 8.20 | 0.3822 |
| 无增强端到端微调 | 22.60 | 0.6582 |
| 增强概率 0.6 的微调 | 4.17 | 0.3025 |

来源：[消融原文](https://github.com/zhaozefeng67-blip/AI_Voice_Detector/blob/dac6aff6ca7594f4952b1cd5c3caef294e24977a/docs/experiments/deeplearning_experiments/WavLM-base/stage2-ablation.md)。其报告的最优系统为冻结 `microsoft/wavlm-base-plus` 第 6 层、有效帧 mean 池化和 MLP；Train 原始加两份增强共 76,140 条，2019 Dev 选中第 8 轮、EER 0.43%。这些都是原文声明，尚未获得原模型和日志核实。

本次发现以下实质性限制，因此没有把 PR #17 合入已核验主线：

1. **缺失实验原件。** 未提交 `ckpt.pt`、逐条 `scores_21LA.txt`、覆盖率 JSON、原始官方评测日志、metrics JSON 与训练记录；`stage2-v1.md` 也被引用但未提交。源码不能证明这些数值已在该实现上产生。
2. **WavLM 最优配置用 eval 对照挑选。** 消融文档明确比较 2021 指标并据此选择最优系统。即便训练不使用 2021 音频标签，也不能称该最优值为完全未参与模型选择的独立零样本盲测。
3. **增强说明与代码不一致。** `_mulaw` 和 `_alaw` 压扩后直接做逆运算，中间没有编码量化；本次用 −0.7 至 0.7 的 10,001 个 float32 值检查，最大输入输出差分别约 1.79e-7、2.38e-7，基本是恒等映射。后面的独立 8-bit 量化不等于 G.711 编码。代码用同一随机数的 `if/elif` 在 μ-law 与 A-law 中二选一，文档所称各算子独立也不准确。见 [诊断记录](project-closeout/evidence/pr17-code-check.json)。
4. **独立 LCNN 的特征顺序不同。** `asvlib.py` 先对 FFT 功率取对数，再乘滤波器组；主线是滤波器组汇总功率后取对数。两者不等价，不能把该实现直接当作与主线相同的标准 LFCC 前端。
5. **复现入口不完整。** WavLM 的 `run_config.slurm` 调用同目录 `parse_metrics.py`，但该目录没有此文件（只有独立 LCNN 目录有）；脚本还写死集群路径。恢复目录结构与缺失脚本后才有完整可执行流程。

这些问题不证明提交者数值虚假，但足以使“已独立验证且可复现”的结论不成立。后续需要原始产物、配置/种子/提交哈希及协议核对，纠正方法描述后再决定合并。为维护历史实验真实性，本次没有擅自改动旧训练算法并继续沿用旧指标。

## 12 本次核验范围与合并处置

已完成的数值核验：

- 首次小样本 60 分数；EM 两套各 1,200 分数；中等规模四套共 4,800 分数。
- 完整 GMM 网格九套共 223,596 Dev 分数；改进 GMM 三套 74,532；两项消融 49,688。
- LCNN 两种配方六套共 149,064 Dev 分数、最优轮次、完整轮数、协议与参数哈希。
- 14 套本项目 2021 完整分数（每套 181,566）与官方 LFCC-GMM 一套：EER、min t-DCF、112 个攻击×信道单元、错误清单、固定阈值表现、模型哈希逐项复核。
- 另对官方 CQCC-GMM、LFCC-LCNN、RawNet2 重新评测；共四个组织方参考系统。

现有测试首次为 93 通过、4 跳过；配置真实音频后 PCM 测试 7 项全部通过，包含先前跳过的 4 项，共覆盖 97 个通过的测试。首次运行有 595 条警告，主要为已有数值与初始化警告，未发生测试失败。详情见 [核验摘要](project-closeout/evidence/validation-summary.json)。全部自有主线及 PR #17 的 Python 源码通过语法解析；这不代表已在集群执行 PR #17。没有开展新的完整模型训练，也没有对所有原始音频重新做特征提取。

| PR | 审阅的 head | 处置 |
|---|---|---|
| [#16 LCNN 基线与增强](https://github.com/jytpeterjiang/AI_Voice_Detector/pull/16) | `6858924` | 已合并；数据复算和现有测试通过 |
| [#19 频带与 CMVN 单项消融](https://github.com/jytpeterjiang/AI_Voice_Detector/pull/19) | `4abf5aa` | 已合并；完整 Dev/eval 复算通过 |
| [#20 K 选择记录](https://github.com/jytpeterjiang/AI_Voice_Detector/pull/20) | `e8c05b5` | 已合并；规则、选择网格和探索口径已核对 |
| [#17 独立深度学习归档](https://github.com/jytpeterjiang/AI_Voice_Detector/pull/17) | `dac6aff` | 已关闭，未合并；原始产物未补交 |

最终 GitHub 合并时间和 merge commit 见 [merge-record.json](project-closeout/evidence/merge-record.json)。原有工作副本没有切分支、覆盖或删除；本次审阅在独立目录执行。未删除历史分支，也未合并已关闭的重复 PR。

## 13 完成状态与可直接用于汇报的结论

**已完成且有数据支撑：** 真实音频 LFCC-GMM 基线链路、EM/复杂度研究、完整训练与跨年评测、PCM 解码核验、两项前端消融、改进 GMM 三种子、LCNN 基线与增强各三种子，以及本次数据文档。

**仍不能宣称完成：** WavLM 与独立 LCNN 原件核验，严格未参与开发的额外测试集验证，部署阈值校准，In-the-Wild 实测，完整数据量学习曲线，用户可操作 Demo，以及最终课程论文和幻灯片。仓库中没有这些的充分完成证据；历史规划中的“未开始”也不能自动代表它们现在确实没有在仓库外完成。

建议汇报时使用如下表述：

> 我们先在完整 2019 LA 开发集上获得接近零的 GMM EER，但冻结模型在 2021 LA 上的 EER 上升到约 29–34%。核验音频与特征实现后，真实 4 kHz 频带加逐句 CMVN 的 GMM 三种子平均 EER 为 10.64%；同前端 LCNN 基线为 13.43%，加入编解码副本和遮挡训练后降至 9.62%。结果说明开发集上的拟合表现不足以代表跨年鲁棒性，前端和训练增强需要分别验证。由于部分前端选择看过 eval，并且种子与平台覆盖有限，这些结果属于有完整评分证据的开发研究，仍需要独立留出数据确认。

不要把 0% Dev 写成实际应用零错误，不要把 3.49% WavLM 报告值写成已复算成绩，不要把官方参照写成本项目训练结果，也不要把三个种子的最优值写成稳定性能。

## 14 复算与证据入口

在仓库根目录使用项目固定依赖，官方 keys 目录须包含 `LA/CM/trial_metadata.txt` 和 `LA/LA-C012-eval.npy`。`KEYS` 由使用者指定：

```bash
python scripts/la_full_grid.py verify --results docs/experiments/la-full-k-grid/results
python scripts/la_full_grid.py verify --results docs/experiments/la2021-lfcc-4k-cmvn/results --k 512 --seed 42 43 44
python scripts/la_full_grid.py verify --results docs/experiments/la2021-lfcc-ablation/frequency-only/results --k 512 --seed 42
python scripts/la_full_grid.py verify --results docs/experiments/la2021-lfcc-ablation/cmvn-only/results --k 512 --seed 42
python scripts/la2021_verify.py --keys "$KEYS"
python scripts/la2021_verify.py --keys "$KEYS" --results \
  docs/experiments/la2021-lfcc-4k-cmvn/la2021/* \
  docs/experiments/la2021-lfcc-ablation/*/la2021/* \
  docs/experiments/la2021-lfcc-4k-cmvn-lcnn/la2021/* \
  docs/experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/la2021/*
python -m pytest tests -q
```

- [完整精度结果表](project-closeout/verified-results.csv)：每个正式模型的 Dev/eval、种子、模型哈希与源文件。
- [原始文件哈希清单](project-closeout/evidence/source-manifest.json)：所用协议、分数、模型与指标文件的 SHA-256。
- [额外 Dev 与早期实验复算](project-closeout/evidence/additional-checks.json)。
- [官方参考系统复算](project-closeout/evidence/official-references.json)。
- [测试与验证摘要](project-closeout/evidence/validation-summary.json)、[GitHub 合并记录](project-closeout/evidence/merge-record.json)。
