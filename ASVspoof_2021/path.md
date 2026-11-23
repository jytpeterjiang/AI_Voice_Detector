### 一、核心参考论文（入门必看）

优先读挑战赛官方的综述分析，这是理解任务设定、数据集、评测标准和基线效果的最权威资料：

- 论文：ASVspoof 2021 挑战赛总览论文
- 地址：[https://arxiv.org/abs/2210.02437](https://arxiv.org/abs/2210.02437)
- 说明：该论文已提交至 IEEE/ACM-T-ASLP，完整包含了挑战赛的任务设计、数据集细节、基线系统结果、参赛方案分析以及领域未来方向，是入门该方向的核心参考资料。

---

### 二、数据集选择（入门首选 LA 子集）

ASVspoof 2021 包含 3 个子任务数据集，**入门优先选择 Logical Access（LA 逻辑访问）子集**——它是系列挑战赛最经典的任务，基线方案最完善，社区参考资料最多，能最快跑通完整流程。

#### 1. 评估数据集本体

所有数据集托管在 Zenodo，遵循 Open Data Commons Attribution 协议：

- LA 逻辑访问子集：[https://zenodo.org/record/4837263](https://zenodo.org/record/4837263)
- （备选）PA 物理访问子集（重放攻击场景）：[https://zenodo.org/record/4834716](https://zenodo.org/record/4834716)
- （备选）DF 深度伪造检测子集：[https://zenodo.org/record/4835108](https://zenodo.org/record/4835108)

#### 2. 评测必需的标签与元数据

跑模型评测、计算指标必须搭配官方密钥文件：

- LA 评估密钥+完整元数据：[https://www.asvspoof.org/asvspoof2021/LA-keys-full.tar.gz](https://www.asvspoof.org/asvspoof2021/LA-keys-full.tar.gz)

#### 3. 训练数据补充说明

ASVspoof 2021 **不发布新的训练集和开发集**，训练与验证需要使用 **ASVspoof 2019 的训练/开发子集**，可配合数据增强技术模拟信道差异来适配 2021 的评测设定。

---

### 三、官方可复现代码仓库

官方提供了完整的基线系统与评测指标代码，是复现结果的核心工具：

- 仓库地址：[https://github.com/asvspoof-challenge/2021](https://github.com/asvspoof-challenge/2021)
- 核心内容：
  1. 4 套可直接复现的基线系统：LFCC-GMM、CQCC-GMM、LFCC-LCNN、RawNet2，覆盖了传统机器学习和深度学习方案，入门建议从最简单的 LFCC-GMM 开始跑通流程。
  2. 挑战赛核心指标 **t-DCF（串联检测代价函数）** 的 Python 和 Matlab 参考实现。
  3. 领域基础指标 EER（等错误率）的计算脚本。

---

### 最小复现流程建议

1. 下载 ASVspoof 2019 LA 训练/开发集 + ASVspoof 2021 LA 评估集与标签
2. 克隆上述官方 GitHub 仓库，先运行 LFCC-GMM 基线完成训练与推理
3. 用仓库内的官方脚本计算 EER 和 t-DCF，验证输出与论文基线结果对齐
