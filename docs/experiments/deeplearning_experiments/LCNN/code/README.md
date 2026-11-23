# LCNN 基线代码

前向特征：LFCC 60 维（20 静态 + Δ + ΔΔ，20 ms / 10 ms 窗、512 FFT、60 个真实 Hz 线性滤波）
网络：LCNN（5 块 Conv–BN–MFM–Pool，1.63 M 参数），100 epoch、4090D 约 100 min，best epoch 59。
结果见上级目录的 `LCNN` 文件。

## 主流程

| 步骤 | 文件 | 说明 |
|---|---|---|
| 特征 + 模型 | `asvlib.py` | LFCC 前端、MFM/LCNN、EER、通道增广全在这里，其余脚本都 import 它 |
| 训练 | `train.py` | 2019 LA train，按 dev EER 选模型，存 ckpt/pt 与 dev 分数 |
| 2019 打分 | `score.py` | 2019 test（A07–A19） |
| 2021 打分 | `score21.py --track LA\|DF --shard N` | 一个 shard 一个作业，输出 `scores/shard-XXX.txt`（name center mean 三列） |
| 合并 | `cc21.py --track LA --out <dir>` | 24 个 shard 合并 + 对官方 key 覆盖率校验（LA 181,566 / DF 611,829，缺一条官方包就报 mismatch） |
| 官方指标 | 评测包 `main.py` | `--cm-score-file <scores> --track LA --subset eval --metadata <keys/keys>` |
| 解析日志 | `parse_metrics.py` | 官方包的 LaTeX/纯文本表 → JSON |

## 跑法（bnbu）

```bash
cd ~/exp/audio_df/01_code
~/exp/audio_df/venv/bin/python train.py --epochs 100 --batch 32 --workers 8 \
    --dev-sub 5000 --out ~/exp/audio_df/03_runs/lcnn_v1
```

或直接 `cd ../05_slurm && sbatch train.slurm`（可用 `EPOCHS=2 MAXTRAIN=2000` 做冒烟）。

## 其余脚本是当时的一次性探针，不属于主流程

- 数据获取：`download_hf.py` / `dl_chunked.py` / `dl_queue.py`（HF parquet 分块下载）、`probe2021.py`、`s0_check.py`
- 数据核对：`check_attacks.py`、`check_io.py`、`check_mp3.py`、`check_tts.py`、`dbg_parse.py`
- 数据集构建：`attack.py`、`channel_control.py`、`bands.py`、`f0stats.py`（伪造/信道/频带统计）
- 标定 / 阈值：`calibrate.py`
- 性能基准：`bench_feat.py`、`bench_fwd.py`、`bench_gpu.py`
- 旧接口：`infer.py`、`score.py`（早于 `score21.py`）
- 环境：`setup_env.sh`、`setup_tts.sh`

`slurm/` 下是当时的作业脚本（`train.slurm`、`sc21g.slurm`、`score.slurm`、`met21.slurm` 等）。

## 依赖

`~/exp/audio_df/venv`：torch 2.7.0 + torchaudio + numpy + scipy + soundfile + pyarrow + librosa。
官方评测包另用独立 venv（`~/exp/adf-ssl/venv`，只需 numpy/pandas/matplotlib）。
