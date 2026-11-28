# 第 3 阶段：补比较方法（MVO、LSTM、DeepDow）

日期 2026-11-28。对应 `docs/FINAL_PROJECT_HANDOFF_ZH.md` 第 6 节第 3 步。本阶段只用训练期和验证期数据；2021–2025 测试结果仍未打开，也没有冻结任何 run。

## 1 改动

| 文件 | 改动 |
|---|---|
| `baseline.py` | `target_weights` 改为显式分支：'Equal Weight'、'Minimum Variance'、'Mean Variance'，其他任何名字都报错；均值—方差缺少正的 λ 时也报错；求解失败直接报错，不会静默换成等权。最小方差的计算路径没有改 |
| `transformer_baseline.py` | `PortfolioTransformer` 增加 `allocator` 参数，默认 `None` 仍用 `torch.softmax`（milestone 行为）；新增 `PortfolioLSTM` |
| `final_experiment.py` | 加入 LSTM 候选、Mean Variance 基准及其验证期 λ 选择、DeepDow 数据与配置组件、`train_log.txt` 日志（失败时写入完整 traceback）、参数量记录；冻结清单记录选定的 λ，测试阶段使用这个值 |
| `test_final_methods.py`（新增） | 11 项测试 |
| `test_final_pipeline.py` | 预期的方法集合加入 LSTM 和 Mean Variance |
| `requirements.txt`、`requirements-deepdow.txt`（新增）、`requirements-lock.txt`（新增） | 锁定 DeepDow 及其依赖，见第 5 节 |
| `MANIFEST_SHA256.json` | 更新 `baseline.py`、`transformer_baseline.py` 的哈希 |

## 2 均值—方差（Mean Variance）

- 估计窗口：执行日前 60 个收盘到收盘的日收益，也就是信号收盘之前的数据，和最小方差相同。
- 目标：min λ·wᵀΣw − μᵀw，约束 w ≥ 0、Σw = 1，求解器 SLSQP，参数与最小方差相同。
- 单位：μ 和 Σ 都由日简单收益乘以 252 得到。两项按同一个因子缩放，所以最优解与直接用日频 μ、Σ 完全相同，λ 的含义不受年化影响（有测试检查）。
- 选择：λ ∈ {1, 5, 10}，只按验证期 10 bps 净超额 Sharpe 选；分数相同时取较小的 λ。选择表保存在 `mean_variance_selection.csv`。
- 失败处理：求解失败时报错，错误信息带上执行日期和 λ。正式运行中没有发生失败。

## 3 LSTM

一层 LSTM，hidden 32，输入同样是 60 × 18，取最后一个隐藏状态，经线性层和同一个 DeepDow softmax 配置层输出权重。目标函数和系数与联合惩罚的 Transformer 相同（λrisk = 5，λturn = 0.005），也使用同样的预算和 checkpoint 规则，没有单独搜索超参数。它是架构对照，**两种模型的参数量不相等**：LSTM 6,854 个，Transformer 9,350 个（记录在 `experiment_protocol.json` 的 `parameter_counts`）。

## 4 DeepDow 复用

Proposal 承诺“reuse its data and allocation components”。实际复用了下面两个组件，都真实参与了训练和推断：

| 组件 | 位置 | 作用 |
|---|---|---|
| `deepdow.data.InRAMDataset` | `final_experiment.DeepDowSamples` | 以 DeepDow 的格式（样本，3 个通道，60 天，6 个资产）存放全部周样本。训练时每个连续 26 周的块、验证和测试时的推断输入，都从这个 dataset 切片取出。每周目标收益放在通道 0；InRAMDataset 要求目标通道数与输入相同，所以通道 1、2 填 0，不使用 |
| `deepdow.layers.SoftmaxAllocator`（analytical，temperature 1） | `final_experiment.make_model` | Transformer 和 LSTM 的输出配置层，把网络输出转换为非负、和为 1 的权重 |

验证证据（`test_final_methods.py`）：
- 两个模型的配置层确实是 `SoftmaxAllocator` 的实例。
- 加载同一组参数时，用 DeepDow 配置层的 Transformer 与 milestone 的 softmax 输出头逐位相同，state_dict 的键也相同（这个配置层没有参数）。
- `InRAMDataset` 的输入和目标能逐位还原，通道和资产的排列与特征列一一对应。
- 一个 LSTM 分别通过 DeepDow dataset 和直接使用张量训练 1 个 epoch，得到的参数逐位相同。

真实数据 smoke run 中，4 个 Transformer 的验证 Sharpe 与第 2 阶段（未使用 DeepDow）完全相同。

**没有复用的部分**：
- DeepDow 的损失函数：把样本当作相互独立，也没有换手项，proposal 已说明这一点。
- `RigidDataLoader` 等随机 loader：会打乱连续周块，无法计算漂移换手。
- DeepDow 的 benchmarks。

回测、目标函数和 Transformer 都是本项目自己的代码。报告中应如实写成“复用 DeepDow 的数据容器和 softmax 配置层”，并且说明这两个组件在数值上等价于原来的实现，**不能写成 DeepDow 提升了效果**。

## 5 依赖与环境

DeepDow 0.2.3 的 `deepdow.layers` 在导入时需要 cvxpy 和 cvxpylayers；cvxpylayers 依赖 diffcp。在 macOS arm64、Python 3.9 上有三个兼容问题：

1. diffcp 没有预编译 wheel，而它的隔离构建环境会先编译一个旧版 numpy，这一步失败。改为 `--no-build-isolation`，基于已安装的 numpy 2.0.2 构建 diffcp 1.0.23，成功。
2. cvxpylayers 0.1.9 要求 diffcp ≥ 1.1，而 diffcp 1.1 需要 Python ≥ 3.10，所以使用 cvxpylayers 0.1.6。
3. deepdow 还声明依赖 mlflow、tensorboard、seaborn、tqdm，但只有它的 experiments、callbacks、visualize 模块用到这些。本项目只导入 `deepdow.data` 和 `deepdow.layers`，因此用 `--no-deps` 安装；`pip check` 只会报这四个缺失，属于预期情况。

安装步骤：

```bash
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -r requirements-deepdow.txt
```

已在临时目录新建干净的虚拟环境，按上面的步骤从头安装：30 项测试全部通过，解析出的 54 个包版本与工作环境完全一致（`requirements-lock.txt`）。

## 6 正式预算运行（仅验证期）

```bash
.venv/bin/python final_experiment.py train --run-id v1_50ep
```

协议：50 epochs、Adam lr 0.001、26 周连续块、gradient clip 1，种子 42/43/44；5 个神经模型 × 3 个种子 = 15 次训练。耗时 114 秒（2 个 CPU 线程）。输出在 `outputs/final/v1_50ep/`（7.6 MB）。

**收敛初查**：15 次训练中，**没有一次**的最佳 epoch 落在最后一轮（第 50 轮）。所选 epoch 从 7 到 47 不等。按交接方案的规则，这一结果不需要把预算扩到 100 epochs。正式结论在第 4 阶段结合训练曲线给出。

**验证期 10 bps 结果**（三个种子的均值 ± 样本标准差；确定性方法只有一个值）：

| 方法 | 年化净收益 | 波动率 | 净超额 Sharpe | 最大回撤 | 周均换手 |
|---|---:|---:|---:|---:|---:|
| Return only | 16.5% ± 4.1% | 18.0% ± 1.1% | 0.858 ± 0.213 | 23.6% ± 5.8% | 0.535 ± 0.201 |
| Risk (5, 0) | 13.1% ± 3.8% | 13.2% ± 3.1% | 0.876 ± 0.073 | 17.4% ± 4.4% | 0.489 ± 0.078 |
| Turnover (0, 0.005) | 14.2% ± 1.1% | 18.5% ± 1.0% | 0.735 ± 0.079 | 29.7% ± 4.8% | 0.098 ± 0.015 |
| Risk + Turnover (5, 0.005) | 23.2% ± 5.9% | 15.8% ± 1.0% | 1.292 ± 0.229 | 19.5% ± 2.2% | 0.250 ± 0.048 |
| LSTM (5, 0.005) | 17.3% ± 1.8% | 13.1% ± 2.6% | 1.181 ± 0.128 | 17.4% ± 2.4% | 0.179 ± 0.042 |
| Equal Weight | 9.3% | 10.4% | 0.762 | 16.8% | 0.013 |
| Minimum Variance | 5.2% | 4.6% | 0.799 | 9.2% | 0.081 |
| Mean Variance (λ = 1) | 4.5% | 17.3% | 0.252 | 18.1% | 0.611 |

均值—方差在三个 λ 下的验证 Sharpe 分别为 0.252、0.158、0.232，周均换手都在 0.55 以上。60 日均值估计的噪声很大，这和 DeMiguel 等人 [3] 关于 1/N 的结论一致；它作为基准仍然保留，不再调整设定。

**解读限制**：这些都是验证期结果，而 checkpoint 本身就是在验证期上选出来的，所以神经模型的数字有选择偏差，不能当作样本外表现。三个种子的标准差也不是市场置信区间。

## 7 验收

| 验收项 | 结果 |
|---|---|
| 所有策略共用回测 | 是：神经模型、等权、最小方差、均值—方差都经过 `backtest_weekly`，使用同一个周表、成本、无风险收益和初始持仓；有测试核对 MVO 选择表的 Sharpe 等于共享回测的结果 |
| 权重合法 | 是：2,808 行验证期周权重全部非负、和为 1；`backtest_weekly` 也会拒绝不合法的权重 |
| 训练日志和失败原因可追溯 | 是：`train_log.txt` 带时间戳逐条记录，失败时写入 traceback；每个模型有 `training_history.csv`；`training_summary.csv` 记录所选 epoch、是否落在最后一轮、初始化哈希和 checkpoint 路径；MVO 失败时报出日期和 λ |
| 全部测试 | 30 项通过（11 项旧测试 + 8 项流程测试 + 11 项方法测试） |
| milestone 未受影响 | 把旧入口重定向到临时目录完整重跑，结果逐位相同；`tools/verify_package.py` PASS |

## 8 剩余问题

- 第 4 阶段：查看训练和验证曲线，正式确认收敛；确定 bootstrap 方案并设置 `STATISTICS`；冻结 `v1_50ep`（或者在打开测试前、按记录的理由换成新的 run）。
- `outputs/final/v1_50ep/` 是否提交到 git：它只有 7.6 MB，并且是将要冻结的那次运行，建议提交。按课程要求，它不能放进提交的补充材料 ZIP（不放 checkpoint）。
- Risk + Turnover 在种子之间的差异较大（验证 Sharpe 从 1.07 到 1.53），说明单个种子的结论并不稳定。
