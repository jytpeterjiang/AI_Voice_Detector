# LFCC 频带修正与逐句 CMVN 消融

在完整 ASVspoof 2019 LA Train 上训练每类 K=512 的 LFCC-GMM，固定 seed 42。对 2021 LA 全部 181,566 条语音打分，主指标是 eval 子集 148,176 条试验的 pooled EER。两组单项实验沿用已有实验的 float64 特征缓存、初始化、EM 设置和 Accelerate 后端。

| 配置 | LFCC 前端 | 逐句归一化 | 2021 eval pooled EER | 2021 eval min t-DCF | 2019 Dev EER |
|---|---|---|---:|---:|---:|
| Original | `lfcc-spafe` | `none` | [33.52%](../la2021-lfcc-gmm/k-512/metrics.json) | 0.8875 | 0.00% |
| Frequency correction only | `lfcc-4k` | `none` | [20.94%](frequency-only/la2021/k-512/metrics.json) | 0.6087 | 6.80% |
| CMVN only | `lfcc-spafe` | `cmvn` | [16.81%](cmvn-only/la2021/k-512/metrics.json) | 0.5112 | 3.77% |
| Combined | `lfcc-4k` | `cmvn` | [10.77%](../la2021-lfcc-4k-cmvn/la2021/k-512/metrics.json) | 0.3918 | 10.13% |

## 复现两组单项实验

两组单项实验已经跑完，结果分别保存在 `frequency-only/` 和 `cmvn-only/` 下。下面是复现步骤。在仓库根目录的 macOS shell 中运行。按[组合实验的复现说明](../la2021-lfcc-4k-cmvn/README.md#复现)准备 Python 环境、原始音频、官方 keys 和 FLAC 恢复程序。将下面的路径替换为本机路径。`WORK` 放在仓库外，两个配置各自使用新的训练目录。

```sh
LA2019="/path/to/LA"
FLAC2021="/path/to/ASVspoof2021_LA_eval/flac"
KEYS="/path/to/keys"
export LA_FLAC_RECOVER="/path/to/la2021_flac_recover"
WORK="../lfcc-ablation-runs"
ARCHIVE="docs/experiments/la2021-lfcc-ablation"

run_arm() (
  set -eu
  run="$WORK/$1"
  archive="$ARCHIVE/$1"
  python scripts/la_full_grid.py train --data-root "$LA2019" --run-dir "$run" \
    --backend accelerate --k 512 --seed 42 --features "$2" --normalization "$3"
  mkdir "$archive"
  cp -R "$run/results" "$archive/results"
  model="$archive/results/k-512"
  eval_dir="$archive/la2021/k-512"
  python scripts/la_full_grid.py verify --results "$archive/results" --k 512 --seed 42
  python scripts/la2021_score.py --model "$model" --audio-dir "$FLAC2021" \
    --keys "$KEYS" --output "$eval_dir/scores.txt.gz"
  python scripts/la2021_verify.py --keys "$KEYS" --results "$eval_dir" --write
  python scripts/la2021_verify.py --keys "$KEYS" --results "$eval_dir"
)

run_arm frequency-only lfcc-4k none
run_arm cmvn-only lfcc-spafe cmvn
```

训练输出保存在各自的 `results/` 中。打分脚本从模型的 `summary.json` 读取前端和归一化设置。表格中的 EER 取自各组 `la2021/k-512/metrics.json` 的 `eer_percent`，保留两位小数。

## 解释结果

用完整精度的 EER 计算百分点差。Original 减去各单项 EER，分别给出频带修正和 CMVN 单独开启时的降幅。再计算 `(CMVN only − Combined) − (Original − Frequency correction only)`，正值表示开启 CMVN 后频带修正带来的 EER 降幅更大，负值表示更小。这个差值描述 seed 42 的交互作用。

四组的 eval pooled EER 完整值：

| 配置 | EER (%) |
|---|---:|
| Original | 33.51768253260795 |
| Frequency correction only | 20.943442925885662 |
| CMVN only | 16.806272114907472 |
| Combined | 10.766617599806171 |

- 频带修正单独开启：33.52 → 20.94，降 12.57 个百分点。
- CMVN 单独开启：33.52 → 16.81，降 16.71 个百分点。
- 两项都开：33.52 → 10.77，降 22.75 个百分点，小于两个单项降幅之和 29.29。
- 交互差值 `(CMVN only − Combined) − (Original − Frequency correction only)` = 6.04 − 12.57 = −6.53。负值表示开启 CMVN 后，频带修正带来的降幅更小（6.04 对 12.57）。

2019 Dev EER 在 Original 上为 0.00%，三个修改后的配置都更高（6.80%、3.77%、10.13%）。

### 按信道条件的 EER

下表取自四组 `conditions.csv` 中 attack 为 `Pooled` 的行，单位 %。

| 条件 | Original | Frequency correction only | CMVN only | Combined |
|---|---:|---:|---:|---:|
| none | 3.80 | 13.60 | 8.01 | 8.57 |
| g722 | 8.52 | 16.52 | 11.46 | 9.70 |
| alaw | 30.86 | 23.81 | 18.97 | 11.12 |
| ulaw | 23.60 | 21.27 | 18.75 | 10.31 |
| gsm | 26.45 | 21.85 | 18.63 | 11.96 |
| opus | 24.44 | 13.75 | 14.90 | 9.42 |
| pstn | 42.77 | 33.03 | 18.11 | 13.26 |

none 和 g722 两个条件下 Original 的 EER 最低，两项修正都使它们升高。pstn 上 CMVN 单独开启的降幅最大（42.77 → 18.11）。alaw、ulaw、gsm 要两项都开才降到 10%–12%。
