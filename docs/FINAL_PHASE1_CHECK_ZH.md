# 第 1 阶段：要求与数据核对

日期 2026-11-28。对应 `docs/FINAL_PROJECT_HANDOFF_ZH.md` 第 6 节第 1 步。本阶段只读取和核验，没有改实验代码、没有重训、没有打开 2021–2025 测试结果、没有联网下载。

## 1 依据来源

| 来源 | 文件 | 说明 |
|---|---|---|
| 最终 proposal | `sources/ARIN5203_Proposal_final.pdf` | SHA256 `312e7930…67db`，与 `data/final_proposal/ARIN5203_Proposal.pdf` 相同。根目录各版 `proposal_*.md` 是旧草稿，不作依据 |
| 课程要求 | `ARIN 5203.pdf` | 课程项目说明网页，2026-11-03 保存 |
| 已有实现 | `final_proposal_experiment.py` 及其引入的 `baseline.py`、`transformer_baseline.py`、`transformer_ablation.py` | 唯一的六资产实验入口 |

## 2 Proposal 承诺与实现对照

状态：**已实现** = 代码中存在并用于已有验证结果；**部分** = 只覆盖训练/验证或只覆盖部分方法；**未实现** = 代码中没有。

| # | Proposal 承诺 | 状态 | 证据 / 缺口 |
|---|---|---|---|
| 1 | SPY、EFA、EEM、IEF、TLT、GLD，2006–2025 日频复权开盘价和收盘价，来自 yfinance | 已实现 | `data/final_proposal/`，哈希已核验（第 4 节）。复权开盘价按 `Open × Adj Close / Close` 构造 |
| 2 | 输入为前 60 个交易日的收益、20 日滚动波动、20 日动量 | 已实现 | `transformer_baseline.features`，6 资产 × 3 = 18 个特征 |
| 3 | 小型 Transformer 编码器 + softmax 输出，六个非负且和为 1 的权重 | 已实现 | 1 层，d_model 32，4 heads，dropout 0（`outputs/final_proposal/config.json`） |
| 4 | 每周调仓，在下一交易日开盘执行 | 已实现 | `weekly_samples`：每个自然周首个交易日开盘执行，信号取前一交易日收盘 |
| 5 | 损失 = 负平均收益 + 收益方差 + 相对漂移后持仓的平均 L1 换手 | 已实现 | `transformer_ablation.objective` 先按收益漂移持仓再计算换手 |
| 6 | 惩罚强度在验证集上选择 | 已实现 | 风险 {1, 5} × 换手 {0.001, 0.005} 网格。交接方案中固定的 (5, 0.005) 就是这样选出来的，两者一致 |
| 7 | **复用 DeepDow 的数据和配置（allocation）组件** | 未实现 | 代码中没有 `deepdow`。Proposal 指明的是“data and allocation components”，可能对应 `deepdow.data` 的数据集/加载器和 `deepdow.layers` 的 softmax 配置层（待第 3 阶段核实版本兼容性） |
| 8 | 自行实现 Transformer、序列风险与换手损失、共享的含成本回测 | 已实现 | `backtest_weekly` 目前供等权、最小方差和 Transformer 共用；新增方法也必须走它 |
| 9 | 按时间顺序划分 2006–2017 / 2018–2020 / 2021–2025 | 部分 | `weekly_samples` 只定义 train / validation；`main` 把价格截断到 2020-12-31。没有测试入口 |
| 10 | 只用训练期数据预处理 | 已实现 | scaler 在 2006–2017 特征上拟合，保存于 `scaler.csv` 和各 checkpoint |
| 11 | 跨 split 的目标剔除 | 部分 | train / validation 已实现；测试 split 尚不存在 |
| 12 | 基准：等权 | 已实现 | `baseline.target_weights` |
| 13 | 基准：最小方差 | 已实现 | 同上；但除 'Equal Weight' 以外的任何方法名都会走最小方差，需要显式分支 |
| 14 | **基准：均值—方差优化** | 未实现 | — |
| 15 | **基准：用完整目标训练的 LSTM** | 未实现 | — |
| 16 | Transformer 消融：无惩罚、各单一惩罚、两者都有 | 部分 | 四组都有，但候选数为 1 / 2 / 2 / 4，且只训练 10 epochs。已有 Return only 种子 42 的最佳 epoch 是第 1 轮，需要做收敛检查 |
| 17 | 主要指标：扣除 FRED DTB3 后的净超额 Sharpe；另报年化净收益、波动、最大回撤、换手 | 已实现 | `metric()` 全部输出；DTB3 按 91 天贴现价格近似换算 |
| 18 | 成本 0、10、25 bps / 每交易一美元 | 已实现 | 所有方法、所有种子 |
| 19 | 三个随机种子 | 已实现 | 42 / 43 / 44 |
| 20 | **对净 Sharpe 差异做配对 studentized circular-block bootstrap 置信区间 [7]** | 未实现 | 方法来源是 proposal 引用的 Ledoit & Wolf (2008)，因此“核实统计方法出处”已有答案，见第 5 节 |
| 21 | 净值、回撤、权重配置图；失败案例 | 部分 | 已有验证期对比图；测试期图和失败案例分析未做 |
| 22 | 所有策略共享信息截止、权重约束、执行和成本假设 | 部分 | 现有三类方法已满足；MVO、LSTM 和测试期必须沿用 |

结论：proposal 承诺共 22 项，已实现 13 项，部分实现 5 项（9、11、16、21、22），未实现 4 项（DeepDow、MVO、LSTM、bootstrap）。和交接方案第 2 节的 P0 列表一致，没有发现新的遗漏承诺。

## 3 课程要求（来自 `ARIN 5203.pdf`）

- **截止**：最终报告 2026 年 12 月 5 日（周六）23:59。核对当天距截止 7 天。
- **报告**：6–8 页，使用课程提供的模板，结构类似计算机视觉会议论文；建议用 LaTeX。仓库里 `milestone_report/` 已有 CVPR 模板（`cvpr.sty`）。
- **摘要**：不超过 300 词。
- **评分权重**：Introduction 10%，Related Work 10%，Data 10%，Methods 30%，Experiments 30%，Conclusion 5%，Writing / Formatting 5%。Experiments 部分明确提到对比已有方法、消融、超参数或架构选择、可视化和失败模式。
- **补充材料**：单独提交一个 PDF 或 ZIP，不计入页数。可以放源代码；**代码不超过 10 MB，不要放模型 checkpoint**。
- **提交**：一名组员提交，报告写明全体组员；需注明是否愿意把报告分享给其他同学（不影响评分）。
- **引用**：所有作为基础的代码（开源库、GitHub 实现）必须在正文中引用，例如 DeepDow、yfinance。
- **其他**：不得有课外合作者；本项目不得同时用于其他课程。
- **说明中没有提到**：演示、答辩、幻灯片。

### 与交接方案的冲突，需团队确认

| 交接方案 | 课程要求 | 建议 |
|---|---|---|
| 第 7 节把模型 checkpoint 列入交付包 | 补充材料中不要放 checkpoint，代码不超过 10 MB | checkpoint 留在仓库和冻结清单中，不放进提交的补充材料 ZIP。目前 `outputs/final_proposal/` 约 11 MB，其中 checkpoint 目录 9.4 MB；仓库内 Python 代码约 62 KB |
| 第 7 节列出“答辩材料” | 课程说明未提到演示 | 标为“待团队确认是否需要”，不要占用截止前的时间 |
| 第 1 节旧版写“找不到页数规则” | 已找到：6–8 页 | 已在第 1 节改正 |

## 4 冻结数据核验

用新增脚本 `tools/check_frozen_data.py` 核验（只依赖 numpy 和 pandas，不联网，不需要 torch）：

```bash
python3 tools/check_frozen_data.py
```

2026-11-28 本机输出 PASS：

- `metadata.json` 中 4 个数据文件的 SHA256 全部一致；proposal PDF 的哈希一致。
- 收盘价和开盘价的列顺序都是 SPY、EFA、EEM、IEF、TLT、GLD；日期索引相同、唯一且递增；没有 NaN，没有非正价格；共 5,283 行。
- 各 split 的交易日数：

| split | 交易日 | 首日 | 末日 |
|---|---|---|---|
| 预热 2005 | 252 | 2005-01-03 | 2005-12-30 |
| 训练 2006–2017 | 3,020 | 2006-01-03 | 2017-12-29 |
| 验证 2018–2020 | 756 | 2018-01-02 | 2020-12-31 |
| 测试 2021–2025 | 1,255 | 2021-01-04 | 2025-12-31 |

  研究期合计 5,031 个交易日，与对齐文件一致。上表是日历划分；完整周规则剔除后的实际持有首尾日期，到第 2 阶段生成测试 split 时再报告。
- DTB3 有 5,478 行，其中 225 行是空报价（节假日）；数值范围 −0.05 到 5.36。负值共 8 天，分布在 2015-09-18 到 2020-03-26 的零利率时期，是真实报价，不是数据错误。
- 单日绝对对数收益最大值：EEM 0.205、EFA 0.147、SPY 0.136，都出现在 2008-10-13；开盘价与前一收盘价之比在 0.877–1.133 之间，两个极值都是 EEM 在 2008 年 9–10 月，没有发现疑似复权断点。
- 根目录 `MANIFEST_SHA256.json` 共 157 条，只有 `README.md` 不一致：清单里的 README 是 milestone 包内的 README，解压后改名为 `MILESTONE_README.md`（哈希与之吻合）；根目录 `README.md` 是 10 月的项目说明。这不是数据问题，但 `tools/verify_package.py` 在本机会因此失败，第 2 阶段需要更新清单或路径。

## 5 统计方法出处（供第 4 阶段使用）

Proposal 引用的 [7] 是 Ledoit & Wolf (2008), *Robust Performance Hypothesis Testing with the Sharpe Ratio*。根据我对这篇文献的了解（实现前仍需对照原文逐式核实）：

- 检验对象是两个策略 Sharpe 比率之差，用 delta 方法把它写成四个矩的函数。
- 原始样本的标准误用 HAC 核估计。
- bootstrap 采用 Politis–Romano 的 circular block bootstrap；每次重采样的标准误用块结构的自然估计，而不是再嵌套一层 bootstrap。
- 对 studentized 统计量 |Δ* − Δ̂| / s(Δ*) 取分位数，再反演成置信区间或 p 值；块长度原文用校准方法选择。

这会影响交接方案第 5 节的两个设计点，需在第 4 阶段冻结前决定：

1. **块长度**：交接方案建议固定为 20（敏感性分析用 10 和 40），原文使用校准选择。两种都可以，但报告中要写明用的是哪种。
2. **三种子统计量**：Ledoit–Wolf 处理的是两条收益序列。交接方案把主统计量定义为“三个种子 Sharpe 的平均值之差”，这超出了原文；delta 方法的梯度需要相应推广，或者改为逐种子做 LW 检验、再汇总报告。两种做法都要在打开测试集前确定。

## 6 入口与覆盖风险

| 文件 | 有无 `__main__` | 作用 | 风险 |
|---|---|---|---|
| `final_proposal_experiment.py` | 有 | **唯一的六资产最终入口** | 固定写入 `outputs/final_proposal/`，重跑会覆盖 milestone 结果 |
| `download_final_data.py` | 有 | 联网下载六资产快照 | 写入 `data/final_proposal/`，**会覆盖冻结数据**；最终流程不应调用 |
| `baseline.py` / `transformer_baseline.py` / `transformer_ablation.py` | 有 | 旧五资产实验 | 读取的 `data/adjusted_close.csv` 已不存在（根目录同名文件是 SPY、QQQ、IWM、TLT、GLD 的旧数据），所以单独运行会失败；只作为被引入的库使用 |
| `tools/verify_package.py` | 有 | 验证 milestone 产物 | 需要 torch；会因 README 改名而失败 |
| `tools/check_frozen_data.py` | 有 | 本阶段新增：冻结数据核验 | 只读 |

验收：**最终依据唯一**（一份 proposal PDF，加一份课程说明）；**主入口唯一**（`final_proposal_experiment.py`）；**本阶段没有重新下载**（冻结数据哈希未变）。

## 7 遗留问题和待团队提供的信息

- 是否需要演示或答辩；如果需要，要求是什么。
- 课程模板是否就是 `milestone_report/` 里的 CVPR 模板（milestone 阶段已在用，最终版建议继续使用）。
- 是否愿意与其他同学分享报告。
- 团队成员的真实贡献说明（不得推断）。
- 本机尚未建立按 `requirements.txt` 锁定版本的环境；第 2 阶段开始前需要建立，并确认 11 项旧测试通过。
