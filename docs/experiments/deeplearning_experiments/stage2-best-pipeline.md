# 阶段二最优模型：冻结 WavLM-base+（层 6）+ mean 池化 + MLP + 窄带增广

2026-11-23｜run 名 `L6_aug2`｜ASVspoof2019 LA 训练，ASVspoof2021 LA 零样本评测

## 1. 结果

| 指标 | 阶段一 LCNN 基线 | **本模型 L6_aug2** |
|---|---|---|
| 2019 dev EER（干净验证集） | 1.65 % | **0.43 %** |
| 2021 LA EER | 13.02 % | **3.49 %** |
| 2021 LA min tDCF | 0.4788 | **0.2711** |

逐条件 EER（C1–C7，2021 LA 的信道/编解码退化条件）：

| | C1 none | C2 alaw | C3 pstn | C4 g722 | C5 ulaw | C6 gsm | C7 opus |
|---|---|---|---|---|---|---|---|
| 带宽 | 16 k | 8 k | 8 k | 16 k | 8 k | 8 k | 16 k |
| 无增广（L6_mean） | 1.85 | 1.98 | 6.19 | 2.17 | 1.96 | 4.71 | 2.55 |
| **有增广（L6_aug2）** | **1.24** | **1.46** | **3.10** | **1.65** | **1.61** | **3.02** | **2.16** |
| 降幅 | −33 % | −26 % | **−50 %** | −24 % | −18 % | **−36 %** | −15 % |

增广整体：EER 5.99 → 3.49（−42 %），tDCF 0.3307 → 0.2711。收益集中在最窄带的 C3/C6。

## 2. Pipeline

```
                    ┌── 训练时（仅 train 集）：通道模拟，2 份副本 ─┐
parquet(bytes) → 解码 → 16 kHz 单声道 → 截断 6 s → 逐句零均值/单位方差
                                                              ↓
                          WavLM-base-plus（94.4 M，冻结）hidden_states[6]
                                                              ↓
                       有效帧 mask 上的均值池化 → 768 维/句
                                                              ↓
          (x − μ)/σ（μ/σ 取自 train 特征）→ Linear(768→256) → BN → GELU
                                                              ↓
                        Dropout(0.2) → Linear(256→2)
                                                              ↓
                score = logit(bonafide) − logit(spoof)，越高越像真人
```

关键选择：**编码器冻结不训练**、**取第 6 层而不是最后一层**（`hidden_states[0]` 是卷积前端，故为第 6 个
Transformer 层之后）、**只做 mean 池化**（meanstd 实测无收益）。

| 环节 | 设置 |
|---|---|
| 编码器 | `microsoft/wavlm-base-plus`，94.4 M，12 层，768 维，**frozen**，fp32 |
| 层 | `hidden_states[6]`（层 12 的 EER 是 12.32 %，差一倍） |
| 池化 | 有效帧 mask 上的均值（帧数由 `_get_feat_extract_output_lengths` 给出） |
| 头 | Linear(768→256) + BatchNorm + GELU + Dropout(0.2) + Linear(256→2)，0.20 M 参数 |
| 损失/优化 | 类别加权 CE（bona:spoof ≈ 1:9）、AdamW lr 2e-3 / wd 1e-4、余弦退火、40 epoch、batch 256 |
| 选模型 | 2019 dev EER，best = **epoch 8**（0.43 %） |
| 训练集 | 2019 LA train 25,380 → **76,140**（原始 + 2 份增广副本；bona 7,740 / spoof 68,400） |
| 验证集 | 2019 LA validation 24,844，**不增广** |

## 3. 增广算子（每句独立随机）

| 概率 | 算子 |
|---|---|
| 必做 | 峰值归一化到 0.7 |
| 55 % | 8 kHz 降采样往返（模拟 PSTN/GSM/alaw/ulaw 的窄带） |
| 35 % | μ-law 压扩（G.711，对应 C5） |
| 35 % | A-law 压扩（G.711，对应 C2） |
| 35 % | 8-bit 量化 |
| 50 % | 随机增益 0.4–1.6 + 削波 |
| 40 % | 加性噪声，SNR 5–25 dB |

各算子独立抽样，故一句可能同时被压扩 + 量化 + 降采样。

## 4. 评测协议

- 2021 LA 全部 **24 个 parquet shard，181,566 条试次**（eval + progress + hidden 全覆盖，`missing = 0`）
- 官方评测包 `main.py --cm-score-file scores_21LA.txt --track LA --subset eval`
- 独立复核：自写 EER 脚本与官方包结果完全一致