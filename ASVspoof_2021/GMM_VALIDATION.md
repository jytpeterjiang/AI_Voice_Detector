# GMM 运行与验证说明

## 安装与检查

在仓库根目录创建独立环境，使用 `requirements-gmm.txt` 固定的直接依赖版本。
本次本地验证环境为 Windows、CPython 3.13.7、NumPy 2.2.6 和 spafe 0.3.3。
不需要 CUDA。

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r tests/requirements.txt
python -m pytest tests/test_gmm_baselines.py -q
```

这些依赖覆盖 LFCC/CQCC-GMM 运行和评测。RawNet2、LCNN、独立 CQCC 演示脚本
仍使用各自的环境要求，不属于这次 GMM 环境验证范围。

## 本次修复

- 原来只有相对路径文本的共享模块改为 Python 转发模块或包。
  PA/DF 继续复用 LA 的实现，无需 Windows 符号链接权限。
  README、环境配置和许可证使用真实文件副本；测试检查这些副本与来源一致。
- LFCC 使用 spafe 0.3.3 的滤波器组返回值，并从 SciPy 导入 DCT；移除失效的未使用导入。
  GMM 使用 NumPy 的 `inf`，兼容 NumPy 2。
- CQCC 从文件读取单声道音频及采样率，按下表使用官方 2021 各赛道参数。
  此前修复误用了 demo 的 `B=96` 和频率范围，本次明确纠正。
  输出统一为 60 个特征 × 帧数，包含 20 个静态系数及沿时间计算的一阶、二阶差分。
- 评分遇到缺失文件、特征提取异常或非有限分数时立即报错，并包含音频 ID。
  不再用零分代替失败结果；只有所有条目成功才写入结果文件。
  若输出路径已有旧结果，失败时保留旧文件，因此必须以命令退出成功为本次评分成功的依据。
- 部分模型评分支持字符串 checkpoint ID；缓存文件在提取失败时也会关闭。
- 评测只要求 `--track` 选择的赛道元数据目录，仍会拒绝无效赛道、子集或缺失目录。

## 测试范围

回归测试使用临时生成的四段 16 kHz 单声道 FLAC，分别验证 LFCC 和 CQCC：

1. 实际特征提取、缓存写入及读取，输出维度和有限数值。
2. CQCC 时间差分与独立计算结果一致（半窗口 3，归一化分母 28）。
3. 两分量 GMM 的实际 sklearn 初始化、后续 EM、模型保存及评分。
4. 输出 ID、分数及 EER 计算，以及部分模型与完整模型的评分一致性。
5. 缺失音频和非有限分数会中止，失败时不产生新的评分文件。
6. LA/PA/DF 单赛道元数据检查、共享 GMM 导入、共享包路径和资源副本。
7. LA/DF/PA 的实际 CQCC 参数、各赛道训练评分链路及旧缓存隔离。
8. 训练/评分入口使用新的模型和 checkpoint 名称，不读取旧模型。
9. 人工构造的二次对数频谱经样条重采样与显式余弦公式计算的 DCT-II 一致。
   该解析测试独立于 scipy 的 DCT 实现，但不是 MATLAB 输出对比。
10. LA LFCC 正式训练入口在旧缓存存在时仍执行两类模型的 EM。逐项对比导出参数与训练返回值，并核对评分入口读回模型后输出的逐条分数。

这不是 ASVspoof 全数据集实验，也不证明官方指标已经复现。合成数据测试中可能出现
初始化未收敛警告；测试目的为验证运行链路，不能把这些分数作为模型性能结果。

## 正式运行前

设置对应 `python/asvspoof2021_baseline.py` 和 `python/gmm_scoring_asvspoof21.py`
中的 `db_folder`，从各自 `python` 目录运行。训练依赖 2019 年的训练协议及音频，
评分依赖 2021 年的评估协议及音频，评测需要官方标签和相应 C012 数据。

LA LFCC-GMM 正式训练入口为真人和伪造语音分别训练一个 512 分量 GMM。两类模型完成 EM 后，
脚本将返回的参数保存到 `gmm_LA_lfcc_em.pkl`，并导出为评分入口读取的 `gmm_lfcc_asvspoof21_la.pkl`。
已有旧版模型的运行目录应先重新运行训练入口，替换旧评分模型。相同配置再次运行会复用完成的 EM 缓存；
更换训练数据或参数时，请使用新的工作目录，避免复用上一次实验的缓存和 checkpoint。

DF 的 LFCC 训练脚本复用 LA 实现，也会导出上述模型。PA LFCC 和各赛道的 CQCC 训练入口仍使用
`init_only=True` 并导出初始化参数。

CQCC 的 LA/DF 缓存改用 `cqcc-la-df-v3.h5`，PA 改用 `cqcc-pa-v3.h5`，
自动避开旧 `cqcc.h5` 和 `cqcc-v2.h5`。默认模型和训练 checkpoint 前缀增加 `_v3`，
训练与评分入口同步更新；旧文件保留，但不可手工改名后继续使用，必须重新提取特征并训练。
LFCC 也应使用同一套固定依赖完成训练和评分。

CQCC 工具箱还包含未被本次 GMM 正向提取调用的历史逆变换等脚本，其中部分无法通过
Python 语法检查；本次没有验证这些辅助脚本或神经网络模型的实际训练。


## CQCC 理论与官方参数核对

核对基准为官方仓库提交 `9b33f5eca887bd3bf629e3fb79428cd9bb7ac972`：

- [ASVspoof 2021 论文 §4.2](https://www.isca-archive.org/asvspoof_2021/yamagishi21_asvspoof.pdf)
- [CQCC 原始论文 §4](https://www.isca-archive.org/odyssey_2016/todisco16_odyssey.pdf)
- [LA 参数](https://github.com/asvspoof-challenge/2021/blob/9b33f5eca887bd3bf629e3fb79428cd9bb7ac972/LA/Baseline-CQCC-GMM/matlab/CQCC_GMM_ASVspoof_2021_baseline.m)、[DF 参数](https://github.com/asvspoof-challenge/2021/blob/9b33f5eca887bd3bf629e3fb79428cd9bb7ac972/DF/Baseline-CQCC-GMM/matlab/CQCC_GMM_ASVspoof_2021_baseline.m)、[PA 参数](https://github.com/asvspoof-challenge/2021/blob/9b33f5eca887bd3bf629e3fb79428cd9bb7ac972/PA/Baseline-CQCC-GMM/matlab/CQCC_GMM_ASVspoof_2021_baseline.m)
- [官方 cqcc.m](https://github.com/asvspoof-challenge/2021/blob/9b33f5eca887bd3bf629e3fb79428cd9bb7ac972/LA/Baseline-CQCC-GMM/matlab/CQCC/cqcc.m)

| 赛道 | B | fmin (Hz) | fmax (Hz) | d | cf | 输出 |
| --- | --- | --- | --- | --- | --- | --- |
| LA / DF | 12 | 62.5 | 4000 | 16 | 19 | 60 × 帧数 |
| PA | 12 | 62.5 | 8000 | 16 | 19 | 60 × 帧数 |

处理顺序为 CQT → 对数功率谱 → 线性频率轴均匀重采样 → DCT-II →
保留 c0–c19 → 沿时间计算一阶、二阶差分并拼接（ZsdD）。
2021 基线参数与 2016 原论文某些实验配置不同；这里复现的是 2021 基线设定。

对已有 Python 移植还作了两项有公式依据的修正：

- 删除写死的 `9.562` 重采样比例。官方 `kl=B*log2(1+1/d)`，因此均匀频率间隔
  `fmin*(2**(kl/B)-1)=fmin/d=3.90625 Hz`；每帧独立作三次样条插值。
  这不是对音频采样率进行重采样。
- 差分半窗口从 2 改为官方 `f_d=3`，复制边缘帧，使用
  `sum(n*(c[t+n]-c[t-n]), n=1..3)/(2*sum(n**2, n=1..3))`；二阶差分重复此运算。

### 原作者修复情况与验证边界

2026-11-17 检查发现，[官方 Issue #2 的维护者回复](https://github.com/asvspoof-challenge/2021/issues/2#issuecomment-1172397695)
明确表示 Python CQCC 部分暂不维护，建议使用 MATLAB 提取；当前主分支仍含相关错误。
[PR #34](https://github.com/asvspoof-challenge/2021/pull/34) 仅涉及 LFCC 兼容性，没有 CQCC 修复。
README 指向的 [stoneMo Python 移植](https://github.com/stoneMo/ASVspoof/blob/main/CQCC/cqcc.py)
仍含固定重采样值，并注明与 MATLAB 输出存在差异，不能作为已验证的替代实现。

本次确认了上述参数和处理公式，并测试 Python 运行链路及解析频谱；
未运行 MATLAB，未对底层 Python CQT 与官方 MATLAB 的输出做逐元素比对，
也未复现全数据集 EER/min t-DCF。因此不能称为“与官方数值完全一致的复现”。
若论文实验要求严格复现，应使用官方 MATLAB 特征，或先完成同一音频的两端逐阶段对比，
再将 Python 结果作为正式基线。默认训练入口的初始化限制仍见上文。
