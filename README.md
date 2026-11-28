# End-to-End Deep Portfolio Optimization with Risk- and Turnover-Aware Objectives

ARIN5203 course project — Yiyang Lu, Jin Ziqi, Jingran Li.

A small Transformer allocates weekly across six ETFs (SPY, EFA, EEM, IEF, TLT, GLD) and is trained with
a return objective plus optional variance and drifted-holdings turnover penalties. It is compared with an
LSTM and with equal-weight, minimum-variance and mean-variance rules in one cost-aware backtester.
Training uses 2006–2017; checkpoints and settings are selected on 2018–2020; everything was frozen before
the final pipeline evaluated 2021–2025 once. An earlier team implementation had already computed
metrics for this period, so it is not a fully untouched holdout (see the report's Limitations).

**Result:** negative. At 10 bps the joint penalty's test net excess Sharpe was −0.04 versus 0.26 for the
unpenalized network and 0.29 for equal weight. The difference against the unpenalized network is −0.30,
with a 95% CI of [−0.87, 0.27] from a paired Ledoit–Wolf studentized circular-block bootstrap, and no
planned contrast is significant, which is not evidence that the objectives are equivalent. A post-hoc
check shows that the Turnover network, which held mostly SPY, trailed SPY buy-and-hold (Sharpe 0.51
versus 0.68). See `final_report/final_report.pdf`.

## Layout

| Path | Contents |
|---|---|
| `final_experiment.py` | **Final entry point**: `train`, `freeze`, `test`, `stats` |
| `final_proposal_experiment.py` | Shared library: splits, weekly samples, training loop, backtester, metrics (also the milestone entry) |
| `baseline.py`, `transformer_baseline.py`, `transformer_ablation.py` | Allocation rules, Transformer/LSTM, sequential objective |
| `sharpe_inference.py` | Paired studentized circular-block bootstrap (Ledoit and Wolf 2008), generalized to seed averages |
| `test_*.py` | 43 unit tests |
| `data/final_proposal/` | Frozen data snapshot with SHA256 hashes (`metadata.json`) |
| `outputs/final/v1_50ep/` | The final run: protocol, scaler, 15 checkpoints, validation results, `freeze_manifest.json`, `test_access_log.jsonl`, `test/attempt1/` |
| `final_report/` | LaTeX source, figures, tables and the compiled PDF; `make_final_figures.py` builds every figure, table and number |
| `tools/verify_final.py` | Offline verification of the whole deliverable (full repository) |
| `tools/verify_supplementary.py` | The subset that runs from the supplementary ZIP alone (no PyTorch, no prices) |
| `tools/posthoc_spy_benchmark.py`, `outputs/final/v1_50ep/posthoc/` | **Post-hoc** SPY buy-and-hold diagnostic added after the test results were seen; not part of the frozen protocol |
| `tools/build_supplementary.py` | Builds `dist/ARIN5203_supplementary.zip` with its own `README.md` (`final_report/SUPPLEMENTARY_README.md`) |
| `docs/FINAL_*.md` | Phase records (Chinese): requirements check, pipeline, methods, freeze, statistical design, test |
| `outputs/final_proposal/`, `milestone_report/`, `docs/Milestone_*` | Milestone material, kept unchanged |

## Install (macOS arm64, Python 3.9.6 tested)

```bash
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -r requirements-deepdow.txt
```

The second requirements file installs DeepDow 0.2.3 without the experiment-tracking dependencies it
declares but this project never imports, and it builds diffcp against the installed numpy. The reasons
are given in its header. `requirements-lock.txt` lists every resolved version. Installing from scratch
in a clean virtual environment reproduces the same 54 packages.

## Verify without retraining or network access (full repository, about 15 s)

```bash
.venv/bin/python -m unittest discover          # 43 tests, about 20 s
.venv/bin/python tools/verify_final.py
```

`verify_final.py` checks the following:
- the data hashes;
- that the protocol, scaler and checkpoints are unchanged since the freeze, and that the final pipeline accessed the test period once;
- that the frozen checkpoints reproduce the saved test weights;
- that every validation and test metric recomputes from the daily rows;
- that the bootstrap results recompute exactly;
- that the report tables regenerate identically;
- that every file listed in `FINAL_MANIFEST_SHA256.json` matches its hash;
- everything `tools/verify_supplementary.py` checks, including the post-hoc SPY metrics.

The supplementary ZIP omits checkpoints and raw prices. From the ZIP alone, only the level-1 check
`tools/verify_supplementary.py` runs; its README says which files the other checks need.

## Reproduce from scratch (timings measured on an M-series Mac, 2 CPU threads)

```bash
.venv/bin/python final_experiment.py train  --run-id NEW_RUN       # about 2 min, writes outputs/final/NEW_RUN
.venv/bin/python final_experiment.py freeze --run-id NEW_RUN
.venv/bin/python final_experiment.py test   --run-id NEW_RUN       # about 8 s, logged, attempt folders never overwritten
.venv/bin/python final_experiment.py stats  --run-id NEW_RUN --attempt 1   # about 4 s
```

Training is deterministic on the same platform: retraining `v1_50ep` reproduced all 15 checkpoints byte
for byte. `train --smoke` runs 2 epochs with one seed, and smoke runs cannot be frozen. Nothing
downloads data. `download_final_data.py` would overwrite the frozen snapshot and is not part of the
workflow.

## Report

```bash
.venv/bin/python final_report/make_final_figures.py
cd final_report && latexmk -pdf final_report.tex
```

All numbers in the text come from `final_report/tables/numbers.tex`, which is generated from the result
files.

## Known limitations and open items

These are listed in the report:
- an earlier team pipeline evaluated the test period before this protocol was frozen;
- the bootstrap intervals are conditional on the three fitted models per method and do not cover retraining variability;
- the failure analysis and the SPY comparison are post hoc;
- the ablation coefficients were chosen on the validation window;
- the block size is fixed instead of calibrated;
- costs are linear;
- adjusted opens and the DTB3 accrual are approximations;
- the DeepDow components reuse code but are numerically identical to a plain softmax and tensor slicing.

The team still has to fill in two items in the report: each member's contribution, and whether the
report may be shared with other students.
