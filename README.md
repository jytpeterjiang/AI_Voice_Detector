# AI_Voice_Detector
Machine Learning (1003) Group 9 Final Project

项目收尾与汇报入口：[关键节点实验数据与核验报告](docs/PROJECT_EXPERIMENT_REPORT.md)（2026-11-30）。覆盖 GMM、独立消融、LCNN 基线及增强的真实结果，附完整精度数据、来源哈希与复算记录。PR #17 的独立 LCNN/WavLM 结果因缺少原始产物仍待核验。

ASVspoof 2019 LA 的完整 Train / Dev 实验使用 `scripts/la_full_grid.py`。训练、指定 K 和离线复算命令见[九组 LFCC-GMM 训练结果与复现说明](docs/experiments/la-full-k-grid/README.md)。只分析真实 0–4 kHz、逐句均值方差归一化的 K=512 配置及其 2021 LA 结果见[真实 0–4 kHz LFCC 与逐句归一化](docs/experiments/la2021-lfcc-4k-cmvn/README.md)。
同一 `lfcc-4k` + `cmvn` 输入上的 LCNN 见[基线 LCNN 使用说明](docs/experiments/la2021-lfcc-4k-cmvn-lcnn/README.md)，训练时加编解码副本替换和时间/倒谱遮挡的新配方见[编解码副本替换与遮挡增强的 LFCC-LCNN](docs/experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md)。
