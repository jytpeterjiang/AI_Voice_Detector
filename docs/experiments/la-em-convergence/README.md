# LFCC-GMM 的 EM 收敛与开发集 EER

在 ASVspoof 2019 LA 的 120 条训练音频上，真人 GMM 第 5 轮达到停止条件，伪造 GMM 第 14 轮达到停止条件。同一份 1,200 条开发音频上的等错误率（EER）从第 10 轮上限时的 11.67% 升到收敛时的 12.17%，相差 0.50 个百分点。结论限于本次样本和初始化。

| 全量 EM 上限 | 真人实际轮数 | 伪造实际轮数 | 开发集 EER |
|---:|---:|---:|---:|
| 10 | 5 | 10 | 11.67% |
| 20 | 5 | 14 | 12.17% |
| 30 | 5 | 14 | 12.17% |

![真人和伪造 GMM 平均每帧训练对数似然增量随 EM 轮数的变化](em_convergence.png)

训练和开发集各有一半真人、一半伪造，两组说话人互不重叠。两类模型均采用 60 维 LFCC、2 个高斯分量和对角协方差。固定种子为 42，每类按清单顺序每 10 条取 1 条，共 6 条用于初始化。初始化拟合上限为 10 轮。随后每一轮 EM 使用该类的全部训练音频。

主实验沿一次训练的轨迹保存检查点。某类提前停止后，后续评分沿用该类的最终参数。图中每个点表示本轮更新前的平均每帧训练对数似然相对上一轮的增量，第 1 轮无前值。伪造模型第 13、14 轮的增量分别为 0.001089 和 0.000639，第 14 轮首次满足 `abs(ΔLL) < 0.001`。截至原实验停止轮次，逐轮模型参数与旧记录完全一致，10 轮上限下的 1,200 个分数也逐条一致。

### 核对结果

- [EM 轨迹](trajectory.csv) 和 [EER 对照表](eer_comparison.csv) 给出逐轮增量、各组有效轮数与 EER 阈值。
- [10 轮上限的分数](scores-cap10.txt) 和 [收敛时的分数](scores-converged.txt) 都按 [开发清单](dev.txt) 排列。20 和 30 轮上限得到的分数逐条相同，共用后一份文件。
- [实验配置和核验记录](summary.json) 包含源代码版本、两份清单的 SHA-256、初始化音频 ID 和实际依赖版本。

### 复现

在仓库根目录安装 `ASVspoof_2021/requirements-gmm.txt` 中的依赖。下面的 Bash 命令使用已保存的 [训练清单](train.txt) 和开发清单。将 `DATA_ROOT` 设为含官方 LA 训练、开发音频目录的路径。每组从相同的种子和清单重新训练，输出放在本次新建的临时目录中。

```bash
set -e
DATA_ROOT=/path/to/LA
EXPERIMENT=docs/experiments/la-em-convergence
OUTPUT=$(mktemp -d)
for cap in 10 20 30; do
    run="$OUTPUT/cap-$cap"
    mkdir -p "$run/prepare"
    cp "$EXPERIMENT/train.txt" "$EXPERIMENT/dev.txt" "$run/prepare/"
    python scripts/la_small_run.py train --data-root "$DATA_ROOT" --run-dir "$run" --max-em-iter "$cap"
    python scripts/la_small_run.py score --data-root "$DATA_ROOT" --run-dir "$run"
    cat "$run/score/metrics.json"
done
```
