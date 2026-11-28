# 提交前修订记录（按《ARIN5203 Final Project 提交前修订清单》）

日期 2026-11-28。本次修订没有重新训练，没有修改任何冻结的模型、设置或预定检验，也没有再次运行 test 阶段。`test_access_log.jsonl` 仍然只有 1 条记录。唯一新增的计算是 SPY 买入持有诊断，它属于测试后的描述性分析，明确标注为不属于冻结协议。

## 一、必须修改

| 清单项 | 修改 | 位置 |
|---|---|---|
| 1 统一“只访问一次”的表述 | 摘要、引言、Freeze 段、Limitations、Conclusion 和 README 中的“once”，都限定为“最终冻结管线”。在引言第一次描述协议时就披露先前接触（采用清单建议的措辞）；Freeze 段补充说明：日志和哈希只能证明最终运行的记录和文件一致性 | `final_report.tex`、`README.md`、补充包 README |
| 2 收紧因果解释 | 删除“验证期过短导致失败”“方差惩罚学到了失效的相关结构”“好结果主要来自持有 SPY”等确定性说法。改为：结果与验证选择过拟合、市场环境变化都一致，但本设计无法分离两者。TLT 暴露是 2022 年表现弱的一个合理解释，但不能说明目标函数为什么产生了这种配置。补充事实：Risk 臂只持有 25% 的 TLT（Return only 为 15%），所以方差惩罚本身解释不了重仓 TLT。主比较明确写成“没有证据表明有改善，这不是两者等价的证据” | 摘要、5.3、5.5、Conclusion |
| 3 统计区间的范围 | 写明 bootstrap 区间是对每个方法“已训练好的三个模型”的条件推断，没有完全覆盖重新训练的随机性；种子标准差也不是市场置信区间 | Methods 统计推断段、Limitations |
| 4 补充包的复现说明 | 新的补充包 README 分三级：第 1 级只用 ZIP；第 2 级需要完整仓库里的 checkpoint 和价格文件；第 3 级重新训练，并说明重新下载的数据可能与冻结快照不一致。新增 `tools/verify_supplementary.py`，只依赖 numpy、pandas、matplotlib。报告中“Code and data”一段也改为与 ZIP 的实际内容一致 | `final_report/SUPPLEMENTARY_README.md`、`tools/verify_supplementary.py`、`tools/build_supplementary.py`、`requirements-supplementary.txt` |
| 5 提交信息与格式 | 团队贡献和是否分享两项**仍为红色 TODO**，必须由团队填写。其余格式已检查：7 页（正文 6 页加参考文献），摘要 280 词，没有 Overfull 或未定义引用，逐页渲染查看过 | 见第四节 |

为了让第 1 级验证不依赖价格文件，`make_final_figures.py` 不再读取原始价格。报告中引用的资产涨跌幅改为从 `outputs/final/v1_50ep/posthoc/asset_period_returns.csv` 读取，这个文件由 `tools/posthoc_spy_benchmark.py` 从冻结数据生成。修改后，`numbers.tex` 中原有宏的取值全部不变，只新增了宏。

## 二、SPY 买入持有诊断（测试后补充，仅作描述）

- **口径**：使用同一个 `backtest_weekly`，同样的 260 个测试周、开盘价、DTB3 期间收益、成本模型和等权初始持仓；唯一的一次交易是第一次执行时从等权调到 100% SPY。程序会检查它与其他策略的日期完全相同、无风险收益相同（差异在 1e-15 以内，来自 CSV 读写）。
- **结果**（10 bps）：

| 策略 | 年化净收益 | 波动率 | 净超额 Sharpe | 最大回撤 |
|---|---:|---:|---:|---:|
| Turnover（三个种子） | 10.7% ± 2.2% | 16.1% ± 0.3% | 0.51 ± 0.12（0.37–0.59） | 28.6% ± 2.3% |
| SPY 买入持有 | 14.5% | 17.3% | **0.68** | 26.3% |
| 等权 | 5.9% | 9.9% | 0.29 | 24.7% |

- **解读**（由结果决定力度）：三个 Turnover 种子全部低于 SPY 买入持有；SPY 买入持有也高于本研究中的所有其他策略。在这段测试期内，看不到网络相对直接持有 SPY 的增量价值。“换手惩罚使网络收敛到近似静态的股票仓位”只作为一种合理的解读，没有经过检验。
- 这项分析没有改变主要检验和 Holm 校正的安排，也没有据此调整任何参数；它以 Table 4 的形式出现在报告的失败分析中，图注写明“post-hoc, not part of the frozen protocol”。

## 三、验证

| 检查 | 环境 | 结果 |
|---|---|---|
| 43 项单元测试 | `.venv`（Python 3.9.6，锁定依赖，含 PyTorch） | 全部通过 |
| `tools/verify_final.py` | 同上，完整仓库 | 全部通过：数据哈希、冻结哈希、单次测试访问、checkpoint 推断（1e-16）、指标复算、bootstrap 逐位复算、5 张表和数字重新生成、117 个文件的 SHA256，并调用第 1 级检查 |
| 补充 ZIP，第 1 级 | 将 ZIP 解压到**全新目录**，新建只安装 `requirements-supplementary.txt` 的虚拟环境（确认没有 torch 和 deepdow），严格按 ZIP 内 README 的命令运行 | 全部通过：验证期、测试期和 SPY 指标复算，bootstrap 50 行逐位复算，5 个表格和数字文件完全一致，95 个文件的 SHA256 匹配（修订记录加入前为 94 个）；`make_final_figures.py` 也能在 ZIP 内运行。ZIP 重新打包后，在另一个全新目录中又验证了一次 |
| ZIP 内容 | — | 96 个文件，代码 0.31 MB，ZIP 7.11 MB；不含 `.pt`、`adjusted_*.csv`、`yahoo_raw.csv` |
| PDF | — | 7 页逐页渲染检查；SPY 表改为跨两栏，字号正常 |

**没有做的**：没有在其他平台上复现训练；第 2、3 级需要完整仓库，没有在“只有 ZIP”的环境中验证，ZIP 的 README 已明确说明这一点。课程要求依据的是根目录 `ARIN 5203.pdf`（2026-11-03 保存的课程项目说明网页）；如果课程平台有更新的版本，建议提交前再对照一次。

## 四、仍需团队完成

1. 填写团队贡献，以及是否同意把报告分享给其他同学（报告第 7 页的两处红色 TODO）。
2. 确认“团队较早的管线已经计算过测试期指标”这一披露的措辞。
3. 决定报告“Code and data”一段是否给出仓库链接（目前写的是“the full project repository”，没有附链接）。
4. 填写 TODO 后，依次运行：
   - 重新编译报告：`cd final_report && latexmk -pdf final_report.tex`；
   - 更新 SHA256 清单：`.venv/bin/python tools/verify_final.py --write-manifest`；
   - 重新打包补充材料：`.venv/bin/python tools/build_supplementary.py`。
5. 在 2026-12-05 23:59 前提交 `final_report/final_report.pdf` 和 `dist/ARIN5203_supplementary.zip`（不要提交整个仓库的压缩包）。
