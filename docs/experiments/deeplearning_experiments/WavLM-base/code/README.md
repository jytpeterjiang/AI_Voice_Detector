# WavLM-base 代码

冻结的 `microsoft/wavlm-base-plus` 取第 6 层 hidden state + 有效帧 mean 池化 → 768 维 → MLP 头，
训练时对 train 集做窄带/编解码增广。最优配置 `L6_aug2`：2021 LA **EER 3.49 % / min tDCF 0.2711**。
结果与完整 pipeline 见上级目录的 `stage2-best-pipeline.md`，全部消融见 `stage2-ablation.md`。

## 两条路线

**A. 冻结编码器（推荐，最优结果来自这里）**

```
featurize_train.py  →  train_mlp.py  →  score21_ssl.py  →  cc21.py  →  官方 main.py
    抽特征            训 Pooling+MLP        2021 打分        合并+覆盖率      算 EER/min-tDCF
```

**B. 端到端微调（消融用；不加增广会崩，见 stage2-ablation.md）**

```
ft_train.py  →  ft_score21.py  →  cc21.py  →  官方 main.py
```

## 文件职责

| 文件 | 作用 |
|---|---|
| `ssl_common.py` | 解码/归一化、层与池化开关、通道模拟 `augment_channel`、条件代理 `acoustic_extras` |
| `featurize_train.py` | 冻结特征抽取，开关 `--layer / --pool / --extra / --aug` |
| `train_mlp.py` | Pooling+MLP 头；把前端配置写进 ckpt，打分时自校验，避免用错前端 |
| `score21_ssl.py` | 2021 打分；`--shards all` 一次跑完（编码器只加载一次，每 shard 重载在 Lustre 上要多花 80 s） |
| `ft_train.py` / `ft_score21.py` | 端到端微调 / 微调版打分，`--augment` 为每句施加通道模拟的概率 |
| `cc21.py` | 合并 24 个 shard + 官方 key 覆盖率校验（必须 `missing = 0`） |
| `parse_metrics.py` | 官方评测包日志 → JSON |
| `collect.py` | 扫所有 run 的 `metrics_21LA.json` 出一张对比表 |
| `check_eer.py` | 不依赖官方包的独立 EER 复核（含逐攻击/逐 codec 分解） |
| `probe.py` / `probe2.py` / `probe_dur.py` | 数据格式、标签分布、句长分布的一次性探针 |
| `compare.py` | 阶段一 vs 阶段二的指标并排对比 |
| `smoke.sh` / `setup_eval_env.sh` | CPU 冒烟测试 / 建官方评测包用的独立 venv |

## 一条命令跑一个配置

```bash
cd ~/exp/adf-ssl/05_slurm
RUN=L6_aug2 LAYER=6 AUG=2 sbatch run_config.slurm    # 特征→头→24 shard 打分→官方指标，约 15 min
RUN=ft_aug AUGP=0.6 sbatch run_ft.slurm              # 微调版
cd ~/exp/adf-ssl/01_code && ~/exp/adf-ssl/venv/bin/python collect.py   # 汇总
```

## 依赖与权重

- 训练/编码器：`~/exp/audio_df/venv`（torch 2.7.0 + transformers 5.23.0 + pyarrow + soundfile + scipy）
- 官方评测包：`~/exp/adf-ssl/venv`（numpy / pandas / matplotlib）
- 权重：`HF_ENDPOINT=https://hf-mirror.com` 拉 `microsoft/wavlm-base-plus` 到 `02_data/pretrained/`
  （huggingface.co 直连超时；集群上先设 `HF_HUB_OFFLINE=1` 再跑，避免联网重试）
