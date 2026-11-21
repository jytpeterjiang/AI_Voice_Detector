# 完整 Train / Dev 的 LFCC-GMM 分量数实验

K=128 和 K=256 都将 24,844 条 Dev 音频的真人与伪造分数完全分开。K=128 是本批达到 0% EER 的最小配置，训练用时 180.4 秒。K=512 的 EER 为 0.00224%，对应 EER 工作点上 0 条真人误拒、1 条伪造误接收。每个 K 运行一次，随机种子为 42。超参数选择仅使用 Dev。

| 每类分量数 K | Dev EER (%) | 真人 EM 轮数 | 伪造 EM 轮数 | 两类训练合计 (s) |
|---:|---:|---:|---:|---:|
| 2 | 10.74993 | 4 | 3 | 2.27 |
| 4 | 6.98684 | 11 | 46 | 12.22 |
| 8 | 2.66421 | 6 | 23 | 8.65 |
| 16 | 0.55504 | 17 | 45 | 20.43 |
| 32 | 0.07961 | 30 | 58 | 40.81 |
| 64 | 0.04429 | 76 | 56 | 77.11 |
| 128 | 0 | 54 | 73 | 180.40 |
| 256 | 0 | 66 | 62 | 331.00 |
| 512 | 0.00224 | 76 | 79 | 862.58 |

## 从检出的仓库复算

在仓库根目录运行。此命令仅用 Python 标准库，读取已提交的数据，核对协议与初始化清单的 SHA-256、Dev 试验顺序、逐条分数计算出的 EER、各类 EM 的停止轮数和训练时间汇总。

```sh
python scripts/la_full_grid.py verify --results docs/experiments/la-full-k-grid/results
```

## 从原始音频训练

原实验使用 Apple M4、24 GB 内存、macOS 26.5.1、Python 3.11.15，以及项目固定版本的 NumPy、SciPy 和 scikit-learn。建议在 Python 3.11 虚拟环境中安装下列依赖。下载并解压 ASVspoof 2019 LA，使传入的 LA 目录直接包含 `ASVspoof2019_LA_cm_protocols/`、`ASVspoof2019_LA_train/flac/` 和 `ASVspoof2019_LA_dev/flac/`。

```sh
python -m pip install -r ASVspoof_2021/requirements-gmm.txt
python scripts/la_full_grid.py train --data-root "/path/to/LA" --run-dir "../full-la-run"
```

默认依次运行表中全部九个 K。单独重跑 K=128 时，在训练命令末尾加 `--k 128` 并指定新的输出目录。macOS 默认使用原实验的 Accelerate 后端，需要安装 Xcode Command Line Tools。其他平台默认使用分块 NumPy，也可显式传入 `--backend numpy`。BLAS 实现、线程调度和平台的浮点差异可能影响初始化、停止轮数和耗时。完整 LFCC 缓存约 5.2 GiB，高 K 的初始化在原机上使用了交换空间。

训练命令依次提取 LFCC、训练、评分、写入 `<run-dir>/results/comparison.csv`，再从 21 条原始 Dev 音频复核分数。每个输出目录对应一次训练，重复运行时使用新目录。

在原训练机的干净源码副本中，从原始 FLAC 独立重跑了 K=2 和 K=128。两组共 49,688 条 Dev 分数和四份全量 EM 日志均与归档文件逐字节一致。其余七组已从归档分数独立复算 EER。

## 训练与评分口径

- 特征为 `gmm.extract_lfcc` 的默认输出，即训练命令默认的 `--features lfcc-spafe`，不做逐句归一化：30 ms 汉明窗、15 ms 帧移、1024 点 FFT、70 个线性三角滤波器，20 个倒谱系数及一阶、二阶差分。代码名义上传入 0–4000 Hz，但 spafe 0.3.3 把 513 个 FFT 频点标成 `linspace(0, 4000, 513)`，而不是真实频率 `k × 16000 / 1024`，因此 16 kHz 音频上这 70 个滤波器实际覆盖真实 0–8000 Hz。本目录结果均基于这一特征；只分析真实 0–4000 Hz 的配置见[真实 0–4 kHz LFCC 与逐句归一化](../la2021-lfcc-4k-cmvn/README.md)。
- 完整 Train 包含 2,580 条真人、22,800 条伪造语音。每类依官方协议顺序取下标 0、10、20 等音频的全部 LFCC 帧，共 258 条真人、2,280 条伪造语音用于初始化。每个 K 重置种子，先训练真人模型，再训练伪造模型。
- 两类各拟合一个 60 维对角协方差 GMM。初始化最多 10 轮。随后在该类全部训练帧上迭代，当相邻两轮更新前的平均每帧对数似然之差绝对值小于 0.001 时，保存本轮更新后的参数。协方差正则项为 0.000001。表中耗时覆盖两类初始化和全量 EM，特征准备、Dev 评分和数值校验均另计。
- Dev 包含 2,548 条真人、22,296 条伪造语音，与 Train 的说话人互斥。逐条分数为真人模型与伪造模型的平均每帧对数似然之差。EER 使用仓库中的 ASVspoof 评估函数，取误拒率与误接收率差距最小处的两率均值。

[完整精度汇总](results/comparison.csv)给出每类初始化与 EM 耗时、错误计数及分数边界。[结果目录](results/)包含协议、初始化 ID、帧索引和每个 K 的分数、EM 日志及数值模型。每份 `params.npz` 保存两类模型的 `weights`、`means`、`variances` 数组，键名前缀分别是 `bonafide_` 和 `spoof_`。抽样核查覆盖真人与六种攻击各三条音频，每个 K 的最大绝对分差见[原始音频评分核对记录](results/audio-verification.json)。
