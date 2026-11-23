# AI_Voice_Detector
Machine Learning (1003) Group 9 Final Project

ASVspoof 2019 LA 的完整 Train / Dev 实验使用 `scripts/la_full_grid.py`。训练、指定 K 和离线复算命令见[九组 LFCC-GMM 训练结果与复现说明](docs/experiments/la-full-k-grid/README.md)。只分析真实 0–4 kHz、逐句均值方差归一化的 K=512 配置及其 2021 LA 结果见[真实 0–4 kHz LFCC 与逐句归一化](docs/experiments/la2021-lfcc-4k-cmvn/README.md)。

神经网络对照基线（LFCC + LCNN，1.63 M 参数，2019 LA Train 训练）及其 2019 Dev/Eval、2021 LA/DF 跨库结果见[LFCC + LCNN 基线](docs/experiments/la-lcnn-lfcc/README.md)，脚本在 `scripts/lcnn/`。
