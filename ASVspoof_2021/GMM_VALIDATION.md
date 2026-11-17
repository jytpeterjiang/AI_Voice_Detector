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
- CQCC 从文件读取单声道音频及采样率，采用随仓库提供的 CQCC demo 参数：
  `B=96`、`fmax=fs/2`、`fmin=fmax/2**9`、`d=16`、`cf=19`。
  输出统一为 60 个特征 × 帧数，包含 20 个静态系数及沿时间计算的一阶、二阶差分。
- 评分遇到缺失文件、特征提取异常或非有限分数时立即报错，并包含音频 ID。
  不再用零分代替失败结果；只有所有条目成功才写入结果文件。
  若输出路径已有旧结果，失败时保留旧文件，因此必须以命令退出成功为本次评分成功的依据。
- 部分模型评分支持字符串 checkpoint ID；缓存文件在提取失败时也会关闭。
- 评测只要求 `--track` 选择的赛道元数据目录，仍会拒绝无效赛道、子集或缺失目录。

## 测试范围

回归测试使用临时生成的四段 16 kHz 单声道 FLAC，分别验证 LFCC 和 CQCC：

1. 实际特征提取、缓存写入及读取，输出维度和有限数值。
2. CQCC 时间差分与独立计算结果一致。
3. 两分量 GMM 的实际 sklearn 初始化、后续 EM、模型保存及评分。
4. 输出 ID、分数及 EER 计算，以及部分模型与完整模型的评分一致性。
5. 缺失音频和非有限分数会中止，失败时不产生新的评分文件。
6. LA/PA/DF 单赛道元数据检查、共享 GMM 导入、共享包路径和资源副本。

这不是 ASVspoof 全数据集实验，也不证明官方指标已经复现。合成数据测试中可能出现
初始化未收敛警告；测试目的为验证运行链路，不能把这些分数作为模型性能结果。

## 正式运行前

设置对应 `python/asvspoof2021_baseline.py` 和 `python/gmm_scoring_asvspoof21.py`
中的 `db_folder`，从各自 `python` 目录运行。训练依赖 2019 年的训练协议及音频，
评分依赖 2021 年的评估协议及音频，评测需要官方标签和相应 C012 数据。

目前随仓库导入的训练入口仍设置 `init_only=True`，且最终模型读取初始化 checkpoint；
本次没有改变该实验配置。正式使用完整训练集时，需要同时调整训练开关和最终模型来源，
再用开发集验证，不能把默认入口的结果称为完整训练基线。

CQCC 修复调整了特征维度和差分方向，缓存改用 `cqcc-v2.h5`，自动避开旧 `cqcc.h5`。
旧 CQCC 模型不能与新特征混用；请在新工作目录重新训练模型。
LFCC 也应使用同一套固定依赖完成训练和评分。

CQCC 工具箱还包含未被本次 GMM 正向提取调用的历史逆变换等脚本，其中部分无法通过
Python 语法检查；本次没有验证这些辅助脚本或神经网络模型的实际训练。
