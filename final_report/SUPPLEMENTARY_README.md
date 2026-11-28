# Supplementary material — ARIN5203 final project

*End-to-End Deep Portfolio Optimization with Risk- and Turnover-Aware Objectives*
(Yiyang Lu, Jin Ziqi, Jingran Li). The report PDF is submitted separately.

This ZIP contains the source code, the frozen experiment protocol and freeze manifest, the test access
log, the training curves, and every daily return series behind the report. Following the course
rules, it **does not contain model checkpoints**. It also leaves out the raw Yahoo Finance price files
(`adjusted_close.csv`, `adjusted_open.csv`, `yahoo_raw.csv`). Their SHA256 hashes are in
`data/final_proposal/metadata.json`; the FRED DTB3 file is included.

What you can check depends on what you have. The levels below say exactly which files each one needs.

## Level 1: recompute every reported number (this ZIP only)

Needs Python 3.9+ with numpy, pandas and matplotlib. It does not need PyTorch, DeepDow, prices,
checkpoints or a network connection.

```bash
python -m venv venv
venv/bin/python -m pip install -r requirements-supplementary.txt
venv/bin/python tools/verify_supplementary.py
```

This checks that:
- every validation, test and post-hoc SPY metric recomputes from the daily rows;
- the planned paired bootstrap results (`outputs/final/v1_50ep/test/attempt1/bootstrap_results.csv`)
  recompute exactly from the statistical protocol stored in `freeze_manifest.json`;
- the report tables and every in-text number (`final_report/tables/`) regenerate identically;
- every file matches `SUPPLEMENTARY_SHA256.json`.

It takes about 5 s, or about 20 s on the first run while matplotlib builds its font cache. To rebuild the figures and tables, run
`venv/bin/python final_report/make_final_figures.py`.

## Level 2: check the frozen models (full repository)

These checks need files that are not in this ZIP: the 15 checkpoints
(`outputs/final/v1_50ep/models/**/best.pt`) and the three raw price files listed above. With the
full project repository and its environment (`requirements.txt`, then
`pip install --no-build-isolation --no-deps -r requirements-deepdow.txt`), run
`python tools/verify_final.py`.

That script also checks:
- the data hashes;
- that the protocol, scaler and checkpoints are unchanged since the freeze;
- the single logged test access;
- that the frozen checkpoints reproduce the saved test weights by inference.

## Level 3: retrain (full repository and frozen data)

`python final_experiment.py train --run-id NEW_RUN` retrains on the frozen data snapshot in about
2 minutes. On the same platform, it reproduced all 15 checkpoints byte for byte. If you re-download
prices with `download_final_data.py`, the vendor may have revised them, so the hashes and results
need not match the frozen snapshot.

## What is where

| Path | Contents |
|---|---|
| `final_experiment.py`, `final_proposal_experiment.py`, `baseline.py`, `transformer_*.py`, `sharpe_inference.py` | Pipeline, models, backtester and inference (Levels 2–3 need PyTorch) |
| `outputs/final/v1_50ep/experiment_protocol.json`, `freeze_manifest.json` | Frozen settings, statistical protocol and hashes, written before the test run |
| `outputs/final/v1_50ep/test_access_log.jsonl` | The single access of the final pipeline to the test period |
| `outputs/final/v1_50ep/test/attempt1/` | Test daily returns, weekly weights, metrics, bootstrap results |
| `outputs/final/v1_50ep/validation_*`, `diagnostics/` | Validation results, training curves, validation dry run of the statistics |
| `outputs/final/v1_50ep/posthoc/` | **Post-hoc** SPY buy-and-hold diagnostic and asset returns, added after the test results were seen; not part of the frozen protocol |
| `final_report/` | LaTeX source, figures, tables and the generating script |
| `docs/FINAL_*.md` | Phase-by-phase project records (in Chinese) |

**Test-period exposure.** The final frozen pipeline evaluated 2021–2025 once. However, an earlier team
implementation had already computed metrics for this period, so it is not a fully untouched holdout
(see the report's Limitations).
