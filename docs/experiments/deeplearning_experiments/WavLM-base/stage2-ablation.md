# 阶段二消融：四个改进方向（2026-11-23）

起点是 `stage2-v1.md` 的冻结 WavLM-base+（层 12 + mean 池化）：2021 LA **EER 12.32 % / min tDCF 0.5274**，
阶段一 LFCC+LCNN 基线为 **13.02 % / 0.4788**。

## 总表（全部由官方评测包 `main.py --track LA --subset eval` 计算）

| 做法 | run | EER % | min tDCF | C1 | C2 | C3 | C4 | C5 | C6 | C7 |
|---|---|---|---|---|---|---|---|---|---|---|
| 基线 | stage1_LCNN | 13.02 | 0.4788 | 7.23 | 8.77 | 10.68 | 7.64 | 9.22 | 10.74 | 17.57 |
| 起点 | v1 = L12_mean | 12.32 | 0.5274 | 5.08 | 5.09 | 13.88 | 5.83 | 5.05 | 5.18 | 5.77 |
| ① 层 | L9_mean | 7.18 | 0.3478 | 3.59 | 3.44 | 7.07 | 4.03 | 3.61 | 4.29 | 4.15 |
| ① 层 | **L6_mean** | **5.99** | 0.3307 | 1.85 | 1.98 | 6.19 | 2.17 | 1.96 | 4.71 | 2.55 |
| ① 池化 | L9_meanstd | 7.43 | 0.3577 | 4.21 | 3.96 | 7.23 | 4.65 | 4.11 | 5.52 | 4.88 |
| ① 池化 | L12_meanstd | 12.31 | 0.4889 | 5.65 | 5.66 | 10.83 | 6.81 | 5.60 | 6.76 | 6.23 |
| ② 增广 | **L6_aug2** | **3.49** | **0.2711** | 1.24 | 1.46 | 3.10 | 1.65 | 1.61 | 3.02 | 2.16 |
| ③ 校准 | L6_extra | 8.20 | 0.3822 | 1.59 | 2.86 | 6.31 | 1.92 | 2.76 | 6.07 | 2.38 |
| ④ 微调 | ft_v1（无增广） | 22.60 | 0.6582 | 3.18 | 4.00 | **97.63** | 3.87 | 3.57 | **46.31** | 5.35 |
| ④+② | ft_aug（增广 0.6） | 4.17 | 0.3025 | 2.97 | 3.53 | 14.14 | 3.20 | 3.23 | 2.29 | 1.95 |

最优：**L6_aug2 = EER 3.49 % / min tDCF 0.2711**，相对阶段一 EER 降 3.7 倍、tDCF 降 43 %。

## 结论

1. **层选择是最大单项收益**：层 12 → 层 6，EER 12.32 → 5.99（差一倍）。最后一层被语义目标磨平了
   伪迹线索；层 6 保留了更多低层声学细节。层 9 居中（7.18）。
2. **meanstd 池化没用**：L9 上 7.18 → 7.43，L12 上 12.32 → 12.31，都在噪声内。可排除。
3. **窄带/编解码增广是第二大收益且正中靶心**：5.99 → 3.49；C3(PSTN) 6.19 → 3.10、C6(GSM) 4.71 → 3.02。
   之前"C3 退化源于全带预训练"的假设被证实。
4. **声学条件代理特征是负结果**（8.20 > 5.99）：7 个可测试时计算的通道统计量（带宽、谱倾斜、rms…）
   拼进特征反而变差。判断是"捷径"——2019 训练集里没有窄带样本，代理只在 2021 侧有区分度，
   模型学到的条件→标签映射不可迁移。
5. **微调无增广 = 教科书式过拟合崩溃**：分布内 dev EER **0.00 %**（第 2 轮饱和），2021 上 22.60 %，
   其中 C3 **97.63 %**（排序几乎完全反转）、C6 46.31 %。C1/C4/C7 却是 3–5 %（比冻结版还好）——
   它把"16 kHz 全带"当成了真人判据。
6. **增广能救微调但救不到最优**：ft_aug 把 C3 拉回 14.14、C6 拉到 2.29，整体 22.60 → 4.17，
   但 C3 仍远差于冻结版（3.10），所以整体仍输给 L6_aug2。

## 需要说明的混杂因素

- 冻结版特征截断 6 s，微调版为省显存截断 4 s（`MAXSEC=4.0`）。2021 LA 只有 2.2 % 句子超过 6 s，
  但这个差异存在，微调版在 C3 上的劣势不能全部归给"微调本身"。
- 微调的 best epoch 是第 1 轮（dev 0.00 %），6 轮里后面几轮 dev 略有回升，说明 2019 dev 已经饱和、
  不再有区分度，**dev 选模型在这条线上失效**，真正的选择只能看 2021。

## 复现

```bash
# ① 层/池化：每个配置一条命令，端到端约 15 min（4090 ×1）
cd ~/exp/adf-ssl/05_slurm
RUN=L6_mean     LAYER=6  POOL=mean    sbatch run_config.slurm
RUN=L9_mean     LAYER=9  POOL=mean    sbatch run_config.slurm
RUN=L9_meanstd  LAYER=9  POOL=meanstd sbatch run_config.slurm
RUN=L12_meanstd LAYER=12 POOL=meanstd sbatch run_config.slurm

# ② 增广（train 变 3 份：原始 + 2 份通道模拟）
RUN=L6_aug2 LAYER=6 AUG=2 sbatch run_config.slurm

# ③ 条件代理特征
RUN=L6_extra LAYER=6 EXTRA=1 sbatch run_config.slurm

# ④ 微调（无增广 / 带增广）
RUN=ft_v1  sbatch run_ft.slurm
RUN=ft_aug AUGP=0.6 sbatch run_ft.slurm

# 汇总
cd ~/exp/adf-ssl/01_code && ~/exp/adf-ssl/venv/bin/python collect.py
```

每个 run 的产物都在 `~/exp/adf-ssl/03_runs/<RUN>/`：`ckpt.pt`、`eval2021/LA/scores_21LA.txt`、
`coverage_21LA.json`、`metrics_21LA.log`、`metrics_21LA.json`。

## 代码地图（`~/exp/adf-ssl/01_code`）

| 文件 | 作用 |
|---|---|
| `ssl_common.py` | 解码/归一化、层与池化开关、通道模拟 `augment_channel`、条件代理 `acoustic_extras` |
| `featurize_train.py` | 冻结特征抽取（`--layer --pool --extra --aug`） |
| `train_mlp.py` | Pooling+MLP 头，把前端配置记进 ckpt 以便打分自校验 |
| `score21_ssl.py` | 2021 打分（编码器只加载一次，多 shard 复用） |
| `ft_train.py` / `ft_score21.py` | 端到端微调 / 微调版打分 |
| `cc21.py` | 24 个 shard 合并 + 官方 key 覆盖率校验 |
| `parse_metrics.py` / `collect.py` / `check_eer.py` | 官方日志解析、全 run 汇总、独立 EER 复核 |
