# 小规模 LA GMM 测试流水线

此入口基于 PR #3 的运行修复，目标是验证“协议 → 音频 → 特征 → 两个 GMM →
开发集评分 → EER → 保存结果”。默认 LFCC，也支持 CQCC；仅做 LA 小规模实验，
不自动下载数据，不使用 2021 最终评估集，也不改变现有特征算法。

## 安装和无需数据的自检

在仓库根目录、独立 Python 环境中运行；本地实际验证为 Windows / CPython 3.13.7：

```bash
python -m pip install -r tests/requirements.txt
python scripts/gmm_smoke.py --synthetic --output runs/toy-lfcc
python scripts/gmm_smoke.py --synthetic --features cqcc --output runs/toy-cqcc
```

默认每类 20 条训练音频、10 条开发音频，总共生成 60 段 1 秒的 16 kHz 单声道 FLAC。
它们是带噪正弦波，**不是语音、不是 ASVspoof 数据，不得把结果当作检测性能**。
训练和开发使用独立音频与不同 speaker ID。

## 小规模真实数据实验

先准备 ASVspoof 2019 LA 的训练/开发协议，以及将被选中的音频。数据目录如下：

```text
/data/LA2019/
  ASVspoof2019_LA_cm_protocols/
    ASVspoof2019.LA.cm.train.trn.txt
    ASVspoof2019.LA.cm.dev.trl.txt
  ASVspoof2019_LA_train/flac/*.flac
  ASVspoof2019_LA_dev/flac/*.flac
```

```bash
python scripts/gmm_smoke.py --data-root /data/LA2019 --train-per-class 20 --dev-per-class 10 --components 2 --seed 42 --output runs/la-lfcc-001
python scripts/gmm_smoke.py --data-root /data/LA2019 --features cqcc --train-per-class 20 --dev-per-class 10 --components 2 --seed 42 --output runs/la-cqcc-001
```

Windows 将 `/data/LA2019` 换成实际目录，例如 `"F:/datasets/LA2019"`。
同样协议、抽样数量和种子下，两种特征会选择同一批音频，便于比较。
抽样是按真假类别等量抽取，不保证攻击类型或说话人分布均衡。
协议缺失、样本不足、音频缺失、非 16 kHz 单声道或短于 0.1 秒时会报错，不静默跳过。
完整训练/开发协议中的音频 ID、speaker ID 必须分离；选中两组中完全相同的文件也会被拒绝。
这些检查不能替代数据来源和内容泄漏审查。

## 训练行为与输出

复用仓库的 `train_gmm(..., init_only=False)`，执行初始化和后续 EM，保存函数最终返回的
两个模型参数。默认只有 2 个分量，**是小规模排错配置，不是官方完整基线配置**。
现有初始化逻辑仍为每类每隔 10 条取一条；后续 EM 使用全部选中的训练音频。
默认 GMM 迭代与收敛规则沿用已有实现。小样本出现收敛警告时，应查看终端和训练日志，
不能仅凭生成指标就推断已经收敛或具有实际泛化能力。

每次 `--output` 必须是全新的目录，程序拒绝覆盖已有目录，防止混用缓存、checkpoint 或旧结果。
数据集只读；真实音频不复制到输出目录。仅缓存选中训练音频的特征，开发音频逐条评分，不缓存特征。

| 输出 | 内容 |
| --- | --- |
| `config.json` | 参数、种子、软件版本、Git 提交、协议和特征模块哈希 |
| `manifest.json` | 抽中音频的 ID、标签、说话人、路径、时长、文件哈希 |
| `train.txt` / `dev.txt` | 本次实际使用的协议子集 |
| `model.pkl` | 后续 EM 完成后的两个 GMM 参数，仅加载可信文件 |
| `scores.txt` | 开发集逐条分数；越高越倾向 bonafide |
| `metrics.json` | EER 比例、百分比、开发集 EER 阈值、样本数和耗时 |
| `run.log` / `status.json` | 训练日志及 running / complete / failed 状态 |
| `*.h5` / `training.pkl_*` | 本次独立的训练缓存与检查点 |

EER 和阈值只在抽样开发集上计算，阈值没有经过独立测试集验证。失败时保留诊断文件并以非零退出；
只有 `status.json` 为 `complete` 且退出码为 0 才视为完成。此入口不支持跨失败运行自动续训。
新目录重跑前可检查失败日志；不要把旧模型或缓存复制进来。

## 自动检查和云运行

`python -m pytest tests -q` 包括原有回归测试及流水线 CLI、数据校验、最终模型来源等检查。
GitHub Actions 在面向 `ASVspoof2021` / `main` 的 PR 上自动运行，或可手动触发；
仅使用生成音频，不需要数据集凭据。CI 结果文件保留 7 天，不是长期实验存储。
来自 fork 的 workflow 可能需要维护者首次批准，PR 页面以实际执行状态为准。

云服务器可直接运行相同命令，把 `--data-root` 和 `--output` 指向持久数据盘。
先用小样本测量内存/磁盘/耗时再扩大数量；本 PR 不创建付费资源，也不下载完整数据集。
GMM 运行使用 CPU；模型和真实数据不应提交 Git。`runs/`、`data/` 已加入忽略规则。
