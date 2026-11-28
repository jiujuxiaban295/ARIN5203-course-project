# 第 2 阶段：统一管线与隔离测试

日期 2026-11-28。对应 `docs/FINAL_PROJECT_HANDOFF_ZH.md` 第 6 节第 2 步。本阶段没有正式训练，没有运行真实数据的测试阶段（2021–2025 结果仍未打开），也没有联网下载数据。

## 1 环境

```bash
/usr/bin/python3 -m venv .venv          # macOS 自带 Python 3.9.6，与原实验环境同版本
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
```

已安装 numpy 2.0.2、pandas 2.3.3、scipy 1.13.1、matplotlib 3.9.4、yfinance 1.2.0、torch 2.8.0，与锁定版本一致。`.venv/` 已加入 `.gitignore`。

## 2 改动

| 文件 | 改动 |
|---|---|
| `final_proposal_experiment.py` | 新增 `SPLITS`（含 test 2021–2025）、`weeks()`、`fit_scaler()`；`weekly_samples` 增加 `splits` 和 `scaler` 参数，默认值与原行为相同；训练循环抽成 `train_candidate()`，旧 `main` 改为调用它 |
| `final_experiment.py`（新增） | **最终版唯一入口**：`train` / `freeze` / `test` 三个子命令，结果写入 `outputs/final/<run_id>/` |
| `test_final_pipeline.py`（新增） | 8 项隔离测试，全部使用合成数据 |
| `MANIFEST_SHA256.json` | `README.md` 键改为 `MILESTONE_README.md`（解压时改了名，哈希不变）；`final_proposal_experiment.py` 的哈希更新为重构后的版本 |
| `.gitignore`（新增） | 忽略 `.venv/` 和 `__pycache__/` |

### 用法

```bash
.venv/bin/python final_experiment.py train  --run-id <RUN>            # 正式训练，默认 50 epochs × 3 种子
.venv/bin/python final_experiment.py train  --run-id <RUN> --smoke    # 2 epochs、只用种子 42，不能冻结
.venv/bin/python final_experiment.py freeze --run-id <RUN>
.venv/bin/python final_experiment.py test   --run-id <RUN> [--allow-code-change "原因"]
```

### 隔离是怎样保证的

- **train 阶段在结构上看不到测试期**：函数入口先把价格、开盘价和 DTB3 截断到 2020-12-31，再做特征、scaler、训练和 checkpoint 选择。`experiment_protocol.json` 记录截断后数据的摘要（`seen_data`）。
- **checkpoint 选择**：只看验证期 10 bps 净超额 Sharpe；比较用严格的 `>`，分数相同时保留更早的 epoch。
- **freeze**：smoke run 拒绝冻结；`STATISTICS` 未设定（第 4 阶段才定）时拒绝冻结；已冻结的 run 不能再冻结。冻结清单记录：协议及其哈希、源文件哈希、git HEAD 和是否有未提交改动、scaler 哈希、验证指标哈希、每个 checkpoint 的路径和哈希（含方法、种子、系数、所选 epoch）、基准方法、数据文件 SHA256、统计方案和冻结时间。
- **test**：没有冻结清单就拒绝运行；协议、scaler 或任一 checkpoint 的哈希变了就拒绝；2020 年底之前的数据和训练时看到的不一致也拒绝。源代码变了默认拒绝，只有通过 `--allow-code-change` 写明原因才继续，原因会记入日志。每次访问都在计算之前追加到 `test_access_log.jsonl`；每次结果写入单独的 `test/attempt<N>/`，不会覆盖以前的结果。test 阶段只做推断和回测，不训练、不选参。

### 输出（每个 run 目录）

`experiment_protocol.json`、`scaler.json`（特征顺序 + 均值/标准差，JSON 精确往返）、`weekly_schedule_train_validation.csv`、`models/<arch>_risk<λ>_turn<λ>/seed<N>/{best.pt,training_history.csv}`、`training_summary.csv`（含 `best_at_last_epoch`，供收敛检查）、`validation_metrics.csv`、`validation_daily_returns.csv`、`validation_weekly_weights.csv`；冻结后增加 `freeze_manifest.json`；测试后增加 `test_access_log.jsonl` 和 `test/attempt<N>/{test_metrics.csv,test_daily_returns.csv,test_weekly_weights.csv,weekly_schedule_test.csv,schedule_summary.json}`。

## 3 验收结果

| 验收项 | 结果 |
|---|---|
| 修改未来价格不改变此前的输入和训练 scaler | 通过。把合成数据 2021 年以后的收盘价、开盘价和利率都改掉后：train / validation 的输入、目标、周表、scaler 逐位相同；第一个测试周窗口里 2020 年的行也不变 |
| 测试结果变化不能改变已选 checkpoint | 通过。两份数据只在 2021 年以后不同，分别训练：checkpoint 参数、所选 epoch、`training_summary.csv`、`validation_metrics.csv`、`scaler.json` 逐位相同。在两份不同的测试数据上各跑一次 test 阶段，run 目录中除 `test/` 和访问日志外的所有文件哈希不变 |
| freeze / test 守卫 | 通过：未冻结时调用 test、未设统计方案时冻结、重复冻结、smoke 冻结、checkpoint 被篡改、2020 年前数据被改、源代码未说明就改动，全部被拒绝；访问日志按次编号 |
| 重构不改变 milestone 数值 | 通过。把旧 `main` 重定向到临时目录完整重跑：`candidate_metrics.csv`、`selected_results.csv`、`scaler.csv`、`weekly_schedule.csv` 与已保存版本逐位相同 |
| 新流程的基准指标与 milestone 一致 | 通过。真实数据 smoke run 中，等权和最小方差在 0/10/25 bps 下的验证指标与 `selected_results.csv` 逐位相同（等权 10 bps 净超额 Sharpe 0.762） |
| 全部测试 | 19 项通过（原有 11 项 + 新增 8 项），用时约 12 秒 |
| `tools/verify_package.py` | PASS（27 个 checkpoint、42 行汇总） |
| `tools/check_frozen_data.py` | PASS |
| milestone 输出和冻结数据未改动 | `git status` 显示 `outputs/final_proposal/` 和 `data/` 没有变化 |

真实数据 smoke run（输出在临时目录，不提交）：训练 625 周（2006-01-03 至 2017-12-26），验证 156 周（2018-01-02 至 2020-12-28），与 milestone 一致；剔除的跨界周为 2017-12-26 至 2018-01-02。4 个模型 × 1 个种子 × 2 epochs，耗时约 3 秒。freeze 按设计拒绝 smoke run，test 按设计因没有冻结清单拒绝运行。

## 4 剩余问题

- **测试期的周边界**（只按日期核对，未读取任何测试期收益）：真实数据上，2020-12-28 至 2021-01-04 这一周跨 split，会被剔除；测试期共 260 个完整周，第一周 2021-01-04 开盘执行，最后一周持有到 2025-12-29 开盘。2025-12-29 开始的那一周没有下一周开盘价，也不评价，因此 2025 年最后两个交易日不在测试结果里。第 5 阶段由 `schedule_summary.json` 记录。
- **`STATISTICS` 仍为 `None`**：第 4 阶段确定 bootstrap 方案（块长度规则、三种子统计量）后再设定；在此之前无法冻结。
- **MVO 和 LSTM 尚未加入**：`make_model` 目前只有 `transformer`；`baselines` 只有等权和最小方差；`baseline.target_weights` 的显式方法分支留到第 3 阶段和 MVO 一起改。
- **DeepDow 尚未复用**：第 3 阶段处理。
- **训练预算**：协议默认 50 epochs，但还没有正式运行，也还没做收敛检查（第 4 阶段）。
- **README**：尚未写入最终版用法（第 6 阶段统一整理）。
