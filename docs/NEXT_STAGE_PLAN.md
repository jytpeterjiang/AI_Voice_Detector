# LFCC-GMM 之后的规划

> **说明：** 本文是 LCNN 阶段开始前写的规划，所列事项已完成，最终结果见 [关键节点实验报告](PROJECT_EXPERIMENT_REPORT.md) 和 [训练里程碑](TRAINING_MILESTONES.md)。下文保留原文作记录，仅修正了与现状明显矛盾的状态。

LFCC-GMM 路线已经收尾（状态见 [LA_SMALL_RUN_PLAN.md](LA_SMALL_RUN_PLAN.md)）。本文保留 2026-11-21 制定的历史规划。2026-11-30 更新：LCNN 基线、编解码加遮挡增强、单项消融与 K 选择记录已完成归档，当前结果与剩余交付边界见 [关键节点实验报告](PROJECT_EXPERIMENT_REPORT.md)。下文原时间安排不再代表当前完成状态。

## 截止日期

依据 [Project.md](Project.md)：

| 事项 | 时间 | 占比 |
| --- | --- | ---: |
| 展示 | 须在 2026-11-29 前备好，2026-11-30 起随机顺序进行，每组 10 分钟加 2 分钟问答 | 50% |
| 报告 | 2026-12-13 截止 | 30% |
| 代码 | 2026-12-13 截止 | 20% |

## 主线

全部工作围绕一个问题：**检测器过了电话信道还好不好用。** LFCC-GMM 已给出开头：

- 干净音频上接近 0%：完整 Train / Dev 的 Dev EER 在 K=128 和 K=256 为 0，K=512 为 0.00224%（[la-full-k-grid](experiments/la-full-k-grid/README.md)）。
- 过电话信道后约 30%：旧特征 K=128 在 2021 LA eval 的合并 EER 为 30.16%（[la2021-lfcc-4k-cmvn](experiments/la2021-lfcc-4k-cmvn/README.md)）。
- 修正特征后约 10.6%：真实 0–4 kHz 加逐句归一化，K=512 三个种子平均 10.64%（同上）。

## 时间安排

| 时间 | 工作 | 产出 | 状态 |
| --- | --- | --- | --- |
| 11/21–11/25 | 深度模型对照 | 一个神经网络模型在 2021 LA 上的结果，与 GMM 并排 | 已完成（[LCNN 基线](experiments/la2021-lfcc-4k-cmvn-lcnn/README.md)、[编解码加遮挡增强](experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)） |
| 11/24–11/27 | 泛化和阈值 | 跨数据集测试结果，一个定好的固定阈值 | 固定阈值迁移已分析（见[关键节点实验报告](PROJECT_EXPERIMENT_REPORT.md)第 9 节）；跨数据集测试未做 |
| 11/26–11/28 | Demo | 输入音频、输出判断的检测应用 | 未在仓库中记录 |
| 11/27–11/29 | 展示 | 幻灯片和问答准备 | 未在仓库中记录 |
| 11/30–12/13 | 报告和代码整理 | 按课程要求的五部分报告、代码说明 | 未在仓库中记录 |

## 各项怎么做

### 深度模型对照

- 用与 GMM 相同的真实 0–4 kHz 特征训练一个 LCNN，使比较只落在分类器上。
- 训练、选模型、评测口径与 GMM 一致：2019 LA Train 训练，2021 LA eval 报告，使用同一套指标脚本。
- 除合并 EER 外，重点比较“过电话信道后掉多少”（各编解码条件相对无编解码条件的变化）和固定阈值下的误拒率。
- 组织方发布的官方分数文件直接作为参照行，不再自己训练 CQCC-GMM。这些数值应注明是用仓库同一套指标对组织方分数文件重算的。
- 训练与打分脚本的使用说明见 [la2021-lfcc-4k-cmvn-lcnn](experiments/la2021-lfcc-4k-cmvn-lcnn/README.md)。

参照行（2021 LA eval 合并 EER / min t-DCF）：

| 系统 | 合并 EER (%) | min t-DCF | 来源 |
| --- | ---: | ---: | --- |
| 官方 LFCC-GMM | 19.30 | 0.5758 | [official](experiments/la2021-lfcc-gmm/official/metrics.json) |
| 官方 CQCC-GMM | 15.62 | 0.4974 | 由组织方发布的分数文件用同一套指标重算，已入库，见 [official-references.json](project-closeout/evidence/official-references.json) |
| 官方 LFCC-LCNN | 9.26 | 0.3445 | 由组织方发布的分数文件用同一套指标重算，已入库，见 [official-references.json](project-closeout/evidence/official-references.json) |
| 官方 RawNet2 | 9.50 | 0.4257 | 由组织方发布的分数文件用同一套指标重算，已入库，见 [official-references.json](project-closeout/evidence/official-references.json) |
| 本项目 LFCC-GMM（真实 0–4 kHz、逐句归一化、K=512） | 10.64 | 0.3923 | [la2021-lfcc-4k-cmvn](experiments/la2021-lfcc-4k-cmvn/README.md) |

### 泛化和阈值

- 跨数据集测试用模型冻结、不重训的方式做。候选数据集是文献综述里提到的 In-the-Wild（见 [literature_review.md](reference/literature_review.md)），需要另行获取，尚未决定。
- 固定阈值在带编解码的 2019 Dev 上确定，然后报告它在 2021 LA 和跨数据集上的误拒率和误接收率。
- 参照：沿用不带编解码的 2019 Dev 阈值时，LFCC-GMM 新配置在 2021 eval 上的误拒率约 17–18%、误接收率约 7–8%（[la2021-lfcc-4k-cmvn](experiments/la2021-lfcc-4k-cmvn/README.md)）。

### Demo

- 最小形式：给一段音频，输出真人或合成的判断和分数。
- 建议加一个“模拟电话信道”的开关：同一段音频过一次编解码后，对比旧配置和修正后配置的判断。

### 展示

结构：问题（AI 语音诈骗发生在电话里）→ 基线和意外的失效 → 定位到两个原因（特征频带、信道造成的分数偏移）→ 修正 → 与深度模型比较 → 真实场景测试和阈值 → Demo → 局限。

### 报告

按 [Project.md](Project.md) 的五部分组织：

1. 动机和背景
2. 相关工作和已有技术
3. 方法
4. 实验与结果分析
5. 未来工作和结论

另需提交数据集和实现代码的链接与说明。

## 时间不够时的取舍

优先级从高到低：

1. 幻灯片
2. 深度模型（一个种子也可以）
3. Demo
4. 跨数据集测试

数据量实验（B3）、编解码增强训练、多系统分数融合放最后，来不及就只写进后续工作。实际结果：编解码增强训练已完成，见 [la2021-lfcc-4k-cmvn-lcnn-codec-mask](experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)；数据量实验和多系统分数融合未做。

## 待定事项

- 深度模型在哪台机器、用什么环境训练。结论：LCNN 种子 42 在 Mac（MPS）上训练，种子 44、45 在 Windows（CUDA）上训练，见[实验说明](experiments/la2021-lfcc-4k-cmvn-lcnn/README.md)。
- 是否获取 In-the-Wild 数据。结论：仓库里没有 In-the-Wild 实测产物，跨数据集测试未做。
- Demo 的具体形式。未在仓库中记录。
- 小组分工。未在仓库中记录。
