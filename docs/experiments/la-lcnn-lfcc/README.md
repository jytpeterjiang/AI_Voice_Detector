# LFCC + LCNN：2019 LA 训练，2019 Dev/Eval、2021 LA/DF 评测

神经网络对照基线：60 维 LFCC + 1.63 M 参数 LCNN，**只在 ASVspoof2019 LA Train 上训练**，
2019 Dev/Eval 是同库测试，2021 LA / DF 是跨库零样本测试（训练、选模、阈值都没有碰 2021）。
前端与模型只依赖 numpy / scipy / torch，单卡 4090D 训练 100 分钟；2021 推理在单卡上约 3 分钟（148k 条）。

一句话结论：**同库很强、跨库明显弱**。2019 Dev EER 1.65%，2021 LA EER 12.78%（min t-DCF 0.4790），
2021 DF EER 26.81%——LA 上不如官方 LFCC-LCNN（9.26% / 0.3445）和本仓库的 4k-CMVN GMM（10.64% / 0.3923），
DF 上不如四个官方基线里的任何一个。

## 配置

- **前端**：16 kHz，预加重 0.97，20 ms 汉明窗 / 10 ms 帧移，512 点 FFT，**60 个按真实 Hz 线性排布的三角滤波器**
  （LFCC，不是 mel），DCT-II 取前 20 维，加一阶、二阶差分共 60 维；整句 CMVN；4 s（400 帧）——
  训练随机裁剪，评测居中裁剪。
- **模型**：LCNN，5 个 `Conv-BN-MFM-MaxPool` 块（卷积核 5/5/5/5/3，通道 64/128/256/256/256，
  MFM 折半后 32/64/128/128/128），全局平均池化 → dropout 0.3 → 全连接 2 类，1.63 M 参数。
- **训练**：交叉熵（逆频率类别权重、label smoothing 0.1），Adam 1e-3 余弦退火到 1e-5，weight decay 1e-4，
  梯度裁剪 5，batch 32，100 epoch。波形增广（增益 0.3–1.5、白噪 5–20 dB、8 / 11.025 / 22.05 kHz 重采样往返、
  8-bit 量化）+ SpecAugment（时间 ≤24 帧、频率 ≤7 bin）。每 epoch 在 5,000 条平衡 Dev 子集上选模，best epoch 59。
- **2021 打分**：把整句切成不重叠的 4 s 窗口，每个窗口过同一个模型，报两种聚合：
  **center**（取中间窗口，和 2019 评测口径一致）与 **mean**（所有窗口的 score 取平均）。

## 结果

### 2019 LA（同库）

| 集合 | 条数 | EER | TPR@1%FPR | 备注 |
|---|---:|---:|---:|---|
| Dev | 24,844 | **1.65 %** | 0.964 | 阈值 2.0958，Dev 自校准 |
| Eval | 71,237 | **10.97 %** | 0.305 | 用 Dev 阈值：acc 77.53 %、FPR 24.87 % |

自造 XTTS-v2 攻击阶梯（20 条真人 vs 每档 20–60 条伪造，**仅作 sanity check**）：

| 档位 | 构造 | EER | TPR@1%FPR |
|---|---|---:|---:|
| A | XTTS 通用说话人，不克隆 | 5.00 % | 0.950 |
| B | 对 Dev 说话人做零样本克隆 | 15.00 % | 0.100 |
| C | B + 8 kHz 往返 + MP3 | 10.00 % | 0.417 |
| D | C + 背景音乐 | 8.33 % | 0.817 |

### 2021 LA（跨库，官方评测包）

| 聚合 | EER | min t-DCF |
|---|---:|---:|
| center | **12.78 %** | **0.4790** |
| mean | 13.02 % | 0.4788 |

按编解码条件（center，EER %）与逐攻击分组：

| | C1 | C2 | C3 | C4 | C5 | C6 | C7 | Pooled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EER | 7.18 | 9.09 | 10.53 | 7.79 | 9.34 | 10.53 | 17.10 | 12.78 |
| min t-DCF | 0.2141 | 0.3771 | 0.4612 | 0.2590 | 0.3902 | 0.4540 | 0.4306 | 0.4790 |

| 攻击 | A07 | A08 | A09 | A10 | A11 | A12 | A13 | A14 | A15 | A16 | A17 | A18 | A19 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EER % | 9.12 | 8.14 | 4.84 | 11.44 | 9.49 | 10.31 | 7.49 | 8.50 | 9.12 | 9.77 | 14.33 | **38.79** | 16.62 |

### 2021 DF（跨库，官方评测包）

| 聚合 | EER |
|---|---:|
| center | **26.81 %** |
| mean | 27.23 % |

按攻击族（center，EER %）：Traditional 25.55、Wav.Concat. 16.59、Neural AR 29.61、
Neural non-AR 27.62、Unknown 21.66；按编解码条件 C1–C9 依次为
22.21 / 35.26 / 27.38 / 25.30 / 23.14 / 20.50 / 15.09 / 30.01 / 19.55。

### 参照

| 系统 | 2021 LA EER | 2021 LA min t-DCF | 2021 DF EER |
|---|---:|---:|---:|
| 本配置（LFCC + LCNN，2019 LA Train，1.63 M） | 12.78 | 0.4790 | 26.81 |
| 本仓库 4k-CMVN LFCC-GMM，K=512（三 seed 均值，见 [la2021-lfcc-4k-cmvn](../la2021-lfcc-4k-cmvn/README.md)） | 10.64 | 0.3923 | – |
| 官方 LFCC-GMM | 19.30 | 0.5758 | 25.25 |
| 官方 CQCC-GMM | 15.62 | 0.4974 | 25.56 |
| 官方 LFCC-LCNN | **9.26** | **0.3445** | **23.48** |
| 官方 RawNet2 | 9.50 | 0.4257 | 22.38 |

官方四个数字由本仓库用同一评测包对组织方发布的分数文件复算得到（见上一个实验的说明）。

## 解读时的限定

- **单 seed**（`seed = 1234`），所有数字是点估计，1 个百分点以内的差别当作噪声。
- **2021 全程零样本**：没有在 2021 上训练、选模或挑超参；EER 与 min t-DCF 都是阈值无关指标，不需要在 2021 上校准阈值。
  2019 Eval 的 TPR@1%FPR 与 acc 用的是 Dev 校准阈值，属于跨库阈值迁移，参考价值有限。
- **同库与跨库的落差不是评测口径造成的**：2019 Eval 10.97%、2021 LA 12.78% 用的是同一个模型、同一套前端，
  差别只在测试集（2019 Eval 的攻击族也与训练集不同）。真正拖后腿的是 **A18（38.79%）与 C7 条件（17.10%）**，
  即训练时没见过的声码器与信道组合。
- **窗口聚合的两种口径差异很小**（LA：12.78 vs 13.02；DF：26.81 vs 27.23），结论不依赖聚合方式。
- **与本仓库 GMM 的可比性**：GMM 用的是 30 ms 窗 / 15 ms 帧移 / 1024 点 FFT / 70 个 0–4 kHz 滤波器，
  本配置是 20 ms / 10 ms / 512 点 / 60 个 0–8 kHz 滤波器，前端并不相同；两者只能并列，不能把差距归因于「神经网络 vs GMM」。
- **DF 的 26.81% 说明这套 2019-LA 配置对生成器几乎不设防**：Wav.Concat.（16.59%）靠拼接痕迹还能抓到一些，
  Neural AR / Neural non-AR 都在 28–30%，明显差于官方 RawNet2 的 22.38%。

## 复现

```bash
# 2019：训练 + 同库评测（需要 ~/datasets/asvspoof2019-la/*.parquet）
cd scripts/lcnn
pip install numpy scipy torch pyarrow soundfile
python train.py --epochs 100 --out runs/lcnn_v1
python score.py --ckpt runs/lcnn_v1/ckpt.pt --split eval --out metrics/2019-eval.json

# 2021：逐分片打分（GPU，数组作业），再合并 + 官方评测包
python score21.py --track LA --shard 0 --subsets eval,progress,hidden
python cc21.py --track LA --out runs/eval2021/LA
cd <官方 eval-package>
python main.py --cm-score-file runs/eval2021/LA/scores_21LA.center.txt \
    --track LA --subset eval --metadata <keys 目录>
python parse_metrics.py --log metrics_21LA.center.log --out metrics_21LA.center.json --track LA
```

`score.py` 从 checkpoint 旁的 `dev_metrics.json` 读 Dev 校准阈值；`score21.py` 的分片文件是
`name <center> <mean>` 三列，`cc21.py` 合并时会核对官方 key 文件的全部试次，缺一条就报警。
