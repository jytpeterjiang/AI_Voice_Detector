# AI_Voice_Detector
Machine Learning (1003) Group 9 Final Project

## 项目简介

本项目研究 AI 合成语音的检测，应用背景是 AI 语音诈骗和电话信道。训练数据为 ASVspoof 2019 LA，评测数据为 ASVspoof 2021 LA eval（148,176 条试验）。2021 的语音经过多种电话和压缩编解码，与 2019 的训练条件不同，用来检验跨年、跨信道的鲁棒性。实现了两条线：LFCC-GMM 和 LFCC-LCNN。主要发现：2019 Dev 上接近 0% 的 EER 不能代表跨年表现；修正 LFCC 的频带、加逐句归一化，并在 LCNN 训练中加入编解码副本替换和遮挡增强后，2021 eval 的 EER 才明显下降。

## 主要结果

2021 LA eval（148,176 条）的合并 EER 和 min t-DCF，数值越低越好。

| 模型 | EER % | min t-DCF |
|---|---:|---:|
| LFCC-GMM，旧特征，K=128 | 30.16 | 0.8040 |
| LFCC-GMM，最终配置（三种子平均） | 10.64 | 0.3923 |
| LFCC-LCNN 基线（三种子平均） | 13.43 | 0.4752 |
| LFCC-LCNN，加编解码副本替换和遮挡（三种子平均） | 9.62 | 0.3815 |
| 组织方 LFCC-GMM | 19.30 | 0.5758 |
| 组织方 LFCC-LCNN | 9.26 | 0.3445 |

最后两行由组织方发布的分数文件复算（见 [official-references.json](docs/project-closeout/evidence/official-references.json)），不是本项目训练所得。

关键结论：

- GMM 在 2019 Dev 上能做到 0% EER，但冻结后在 2021 eval 上 EER 升到约 29–34%（K=128/256/512）。
- 把 LFCC 滤波器组放回真实 0–4 kHz 并做逐句均值方差归一化后，GMM 三种子平均 EER 降到 10.64%。两项单独使用时分别为 20.94%（只改频带）和 16.81%（只归一化），见[消融说明](docs/experiments/la2021-lfcc-ablation/README.md)。
- 同前端的 LCNN 基线为 13.43%；训练时加入编解码副本替换和时间/倒谱遮挡后降到 9.62%。
- 增强后的 LCNN 平均仍高于组织方 LFCC-LCNN（9.26% / 0.3445）。
- 最终 GMM 的增益主要来自带编解码的条件，无编解码条件的 EER 反而比旧特征差（8.62% 对 4.73%，旧特征 K=128）。

限定：

- 前端（频带、归一化）的选择过程看过 eval 指标，所以 eval 数值不是严格留出的测试结果。
- 每个配置只有三个种子，不足以估计方差。
- 组织方两行不是同配置对照，只能并列。
- 另有一组独立的 LCNN/WavLM 结果没有提交原始分数和日志，未并入本仓库，相关核对记录见 [PROJECT_EXPERIMENT_REPORT.md](docs/PROJECT_EXPERIMENT_REPORT.md) 第 11 节。

## 仓库结构

```
scripts/                      入口脚本
  la_small_run.py             小规模试跑与 EM 收敛实验
  la_full_grid.py             完整 2019 LA 的 LFCC-GMM 训练、K 网格与离线复算
  full_grid/                  la_full_grid.py 的实现（特征、归一化、训练、复算）
  la_lcnn.py                  LFCC-LCNN 的缓存、训练、打分
  lcnn/                       la_lcnn.py 的实现（数据、模型、编解码副本、训练）
  la2021_score.py             用冻结的 GMM 对 2021 LA 打分
  la2021_verify.py            用官方评测包独立复算 2021 指标
  la2021_pcm.py               2021 FLAC 的 PCM 核验与导出
  la2021_flac_recover.cpp     恢复部分无法被 soundfile 正确解码的 2021 FLAC
tests/                        pytest 测试，依赖见 tests/requirements.txt
docs/                         文档，见下面的文档索引
  experiments/                各实验的说明和归档结果（模型参数、分数、指标）
  project-closeout/           收尾核验的证据文件和完整精度结果表
  reference/                  文献综述
data/                         数据下载入口（link.md），不含数据本身
ASVspoof_2021/                组织方的基线与评测包，以及本项目的依赖文件和说明
```

`ASVspoof_2021/` 里既有组织方的基线与评测包（本项目脚本在运行时引用其中的评测包和 LA 的 LFCC-GMM 代码），也有本项目的两份依赖文件 `requirements-gmm.txt` 和 `requirements-lcnn.txt`。

## 环境与依赖

- Python 3.11 及以上（代码使用了 `contextlib.chdir`）。各实验说明里写过 3.11–3.13。
- 依赖文件：
  - [ASVspoof_2021/requirements-gmm.txt](ASVspoof_2021/requirements-gmm.txt)：GMM 训练、特征提取、2021 指标复算（固定版本，不含 torch）。
  - [ASVspoof_2021/requirements-lcnn.txt](ASVspoof_2021/requirements-lcnn.txt)：在上一份的基础上加 torch，用于 LCNN 的训练和打分。torch 需按机器选择 CUDA、Apple MPS 或 CPU 版本。
  - [tests/requirements.txt](tests/requirements.txt)：GMM 依赖加 pytest，用于跑测试。
- 生成编解码副本（`la_lcnn.py prepare-codec`）需要 ffmpeg，且要带 libopus 编码器。
- 打分和复算 2021 LA 时，部分 FLAC 无法被 soundfile 解码出与 STREAMINFO MD5 一致的 PCM，需要自行编译 `scripts/la2021_flac_recover.cpp`（`c++ -O2 -std=c++17`，Windows 用 MSVC），并把可执行文件路径设给环境变量 `LA_FLAC_RECOVER`。
- `--backend accelerate` 只能在 macOS 上使用，其他系统用 `--backend numpy`。

## 数据

数据不在仓库里。需要 ASVspoof 2019 LA、ASVspoof 2021 LA eval 音频和 2021 LA keys，下载入口见 [data/link.md](data/link.md)。

## 复现

| 实验 | 入口脚本 | 说明文档 |
|---|---|---|
| 小规模试跑 | `scripts/la_small_run.py` | [LA_SMALL_RUN_PLAN.md](docs/LA_SMALL_RUN_PLAN.md) |
| EM 收敛 | `scripts/la_small_run.py` | [la-em-convergence](docs/experiments/la-em-convergence/README.md) |
| K 网格（完整 Train / Dev） | `scripts/la_full_grid.py` | [la-full-k-grid](docs/experiments/la-full-k-grid/README.md) |
| 旧特征在 2021 上评测 | `scripts/la2021_score.py`、`scripts/la2021_verify.py` | [la2021-lfcc-gmm](docs/experiments/la2021-lfcc-gmm/README.md) |
| lfcc-4k + CMVN 的 GMM | `scripts/la_full_grid.py`、`scripts/la2021_score.py` | [la2021-lfcc-4k-cmvn](docs/experiments/la2021-lfcc-4k-cmvn/README.md) |
| 选 K 记录 | 无（仓库外探索代码，仅归档记录） | [k-selection](docs/experiments/la2021-lfcc-4k-cmvn/k-selection/README.md) |
| 2×2 消融 | `scripts/la_full_grid.py`、`scripts/la2021_score.py` | [la2021-lfcc-ablation](docs/experiments/la2021-lfcc-ablation/README.md) |
| LCNN 基线 | `scripts/la_lcnn.py` | [la2021-lfcc-4k-cmvn-lcnn](docs/experiments/la2021-lfcc-4k-cmvn-lcnn/README.md) |
| LCNN 加编解码副本替换和遮挡 | `scripts/la_lcnn.py` | [la2021-lfcc-4k-cmvn-lcnn-codec-mask](docs/experiments/la2021-lfcc-4k-cmvn-lcnn-codec-mask/README.md) |

核对归档结果（`KEYS` 为官方 keys 目录，其下含 `LA/CM/trial_metadata.txt` 和 `LA/LA-C012-eval.npy`；命令取自 [PROJECT_EXPERIMENT_REPORT.md](docs/PROJECT_EXPERIMENT_REPORT.md) 第 14 节，该节还列出其余目录的核对命令）：

```sh
python scripts/la_full_grid.py verify --results docs/experiments/la-full-k-grid/results
python scripts/la2021_verify.py --keys "$KEYS"
```

跑测试：

```sh
python -m pytest tests -q
```

`tests/requirements.txt` 不含 torch，没装 torch 时 LCNN 的测试会被跳过。

## 文档索引

- [docs/PROJECT_EXPERIMENT_REPORT.md](docs/PROJECT_EXPERIMENT_REPORT.md)：完整核验报告，含数据口径、各节点结果、复算与证据入口。
- [docs/TRAINING_MILESTONES.md](docs/TRAINING_MILESTONES.md)：按训练节点的精简汇总。
- [docs/project-closeout/evidence/](docs/project-closeout/evidence/)：证据文件（官方系统复算、文件哈希清单、探索阶段记录等）；[verified-results.csv](docs/project-closeout/verified-results.csv) 为完整精度结果表。
- [docs/experiments/](docs/experiments/)：各实验的说明和结果。
- [docs/reference/](docs/reference/)：文献综述。
- [docs/Project.md](docs/Project.md)：课程要求。
- [docs/流程.md](docs/流程.md)：各阶段的状态。
- [docs/LA_SMALL_RUN_PLAN.md](docs/LA_SMALL_RUN_PLAN.md)、[docs/NEXT_STAGE_PLAN.md](docs/NEXT_STAGE_PLAN.md)：过程中的规划文档，保留作记录。

## 已知问题

以下三条都是代码审查中发现的，未修改。

- `scripts/la2021_verify.py` 的独立复算只在去重后的分数处取点。EER 点恰好落在并列分数上时，复算值与评测包的值可能对不上而报不一致（未在真实数据上遇到）。
- `scripts/la_lcnn.py check-codec-cache` 只在索引结构不一致时返回非零退出码；重新提取的抽样特征与缓存数值不同时只记录差异，不改变退出码。
- `scripts/full_grid/` 的文本读写没有显式指定编码和换行，在 Windows 上写出的 CSV 可能是 CRLF；LCNN 一侧已显式指定。

## 第三方材料

`ASVspoof_2021/` 下的 “ASVspoof 2021 Baseline CM & Evaluation Package” 来自组织方（[github.com/asvspoof-challenge/2021](https://github.com/asvspoof-challenge/2021)），本项目对其中部分文件做过修改，修改说明见 [ASVspoof_2021/GMM_VALIDATION.md](ASVspoof_2021/GMM_VALIDATION.md)：主要是让 LFCC/CQCC-GMM 兼容新版 NumPy、SciPy、spafe，评分遇错时中止而不是写零分，并补充了回归测试。其中 LFCC-LCNN 和 RawNet2 基线子目录保留了原有的 LICENSE 文件。同目录还有一份论文 PDF 和一个第三方笔记本，均不是本项目的成果。
