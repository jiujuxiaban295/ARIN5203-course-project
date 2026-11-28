# 第 4 阶段：完成验证阶段与冻结

日期 2026-11-28。对应 `docs/FINAL_PROJECT_HANDOFF_ZH.md` 第 6 节第 4 步。本阶段只用到训练期和验证期；2021–2025 测试结果仍未打开。

## 1 收敛诊断

```bash
.venv/bin/python tools/plot_training_curves.py outputs/final/v1_50ep
```

输出 `outputs/final/v1_50ep/diagnostics/training_curves.png`（每个方法一列；上排为验证期 10 bps 净超额 Sharpe，下排为训练损失；每条线是一个种子，圆点标出所选的 epoch）和 `convergence_summary.csv`（表格视图）。

观察结果：
- 15 次训练中，**没有一次**的最佳 epoch 落在第 50 轮；所选 epoch 在 7 到 47 之间。
- **训练损失到第 50 轮仍在下降**，训练目标本身还没有走平。
- **验证 Sharpe 并不随训练继续改善**。Return only（种子 43、44）和 Risk 在大约 10–20 轮之后下降，Risk 种子 42 的最后 5 轮平均只有 −0.10，属于典型的过拟合。Risk + Turnover 和 LSTM 的验证曲线噪声很大，峰值比较尖，最后 5 轮的平均明显低于峰值（例如 Risk + Turnover 种子 43：峰值 1.53，最后 5 轮平均 1.16）。

**决定：保持 50 epochs，不扩到 100。** 依据是交接方案预先写好的规则：只有多数最佳 epoch 落在最后一轮时才扩大预算，而这里一次都没有。继续训练只会进一步降低训练损失，从验证曲线看更可能加重过拟合。这个决定只依据验证期信息，没有用到任何测试成绩。

**需要写进报告的偏差**：checkpoint 取的是一条噪声很大的验证曲线上的最大值，所以表中的验证期数字偏乐观（相当于一种赢家诅咒）。测试期使用这些 checkpoint，可以检验这种选择的样本外效果。

## 2 全部超参数（已确定）

| 项目 | 取值 | 来源 |
|---|---|---|
| 数据 | `data/final_proposal` 冻结快照；训练 2006–2017，验证 2018–2020，测试 2021–2025 | 第 1、2 阶段 |
| 输入 | 60 日 × 18 特征，只用训练期拟合的 scaler | proposal |
| Transformer | 1 层，d_model 32，4 heads，前馈 64，dropout 0，DeepDow SoftmaxAllocator | milestone |
| LSTM | 1 层，hidden 32，DeepDow SoftmaxAllocator；参数量 6,854（Transformer 为 9,350） | 第 3 阶段 |
| 消融系数 | (0,0)、(5,0)、(0,0.005)、(5,0.005)；LSTM 用 (5,0.005) | milestone 验证期选择，固定 |
| 训练 | 50 epochs，Adam lr 0.001，26 周连续块，gradient clip 1，种子 42/43/44 | 本节 |
| checkpoint | 验证期 10 bps 净超额 Sharpe 最大的 epoch，平分时取更早的 | 第 2 阶段 |
| 均值—方差 | λ = 1（从 {1, 5, 10} 中按验证期选出），60 日窗口 | 第 3 阶段 |
| 最小方差、等权 | 60 日窗口；1/N | milestone |
| 成本 | 0 / 10 / 25 bps，10 bps 为主 | proposal |
| 统计 | 见 `docs/FINAL_STATISTICAL_DESIGN_ZH.md` | 本阶段 |
| 报告指标 | 年化净收益、年化波动、净超额 Sharpe（DTB3）、最大回撤、周均换手；每个种子都报告，并给出种子均值与样本标准差 | proposal 和本阶段 |

以上都写入了 `experiment_protocol.json` 和 `STATISTICS`，冻结时会复制进清单。

## 3 统计实现

- `sharpe_inference.py`（新增）：Ledoit–Wolf (2008) 配对 studentized circular-block bootstrap，推广到 Sharpe 比率的线性组合。公式、来源、冻结的设定和与原文的差异，都写在 `docs/FINAL_STATISTICAL_DESIGN_ZH.md`。
- `final_experiment.py`：新增 `STATISTICS`（冻结的统计协议）、`contrasts()`、`statistics()`、`run_statistics()`，以及 `stats` 子命令。`sharpe_inference.py` 已加入 `SOURCES`，冻结后如果改动它，test 阶段会拒绝运行。
- `stats --attempt N` 读取 `test/attempt<N>/test_daily_returns.csv`，统计参数只取自 `freeze_manifest.json` 里的副本，结果写入同一目录下的 `bootstrap_results.csv`。
- `stats --validation-dry-run` 只读取验证期收益，结果写入 `diagnostics/validation_bootstrap_dryrun.csv`。本阶段已运行一次（约 3 秒），结果不作为结论。

## 4 验收

| 验收项 | 结果 |
|---|---|
| 冻结清单完整 | 在临时目录复制 `v1_50ep` 后演练冻结，清单包含：冻结时间、git HEAD、源文件哈希（含 `sharpe_inference.py`）、完整协议及其哈希、scaler 哈希、验证指标哈希、15 个 checkpoint（方法、种子、系数、所选 epoch、路径、SHA256）、基准方法及参数（Mean Variance λ = 1）、完整统计方案、4 个数据文件的 SHA256，以及 `final_test_used: false` |
| 不含任何最终测试成绩 | 演练得到的清单中没有 `test_metrics`、`bootstrap_results` 或 `attempt` 字样；`v1_50ep` 目录中没有 `test/` 目录、访问日志或冻结清单 |
| 被冻结的 run 能代表当前代码 | `v1_50ep` 用提交 c53cfed 的代码训练；之后 `final_experiment.py` 只增加了统计部分。用当前代码在临时目录完整重训：15 个 checkpoint 和训练汇总、验证指标、逐日收益、周权重、MVO 选择表、scaler 全部**逐字节相同** |
| 全部测试 | 43 项通过（旧测试 11 + 流程 8 + 方法 11 + 统计 13） |

## 5 冻结步骤（尚未执行）

演练是在临时副本上做的，真实的 `outputs/final/v1_50ep` 还没有冻结。建议的顺序：

1. 提交本阶段的代码和文档，使冻结清单记录的 git 状态是干净的（`sources_dirty: false`）；
2. 运行 `.venv/bin/python final_experiment.py freeze --run-id v1_50ep`；
3. 单独提交 `freeze_manifest.json`，作为测试前冻结的时间证据。

冻结之后进入第 5 阶段：测试阶段只运行一次 `test`，然后运行 `stats --attempt 1`。
