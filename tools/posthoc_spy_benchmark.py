"""POST-HOC descriptive diagnostic, added after the test period was evaluated (2026-11-28 revision).

    python tools/posthoc_spy_benchmark.py

Not part of the frozen protocol: it changes no model, setting or planned test, and nothing is
re-tuned from it. It answers one descriptive question raised by the test results: how does the
Turnover network (about 87% SPY on average) compare with simply holding SPY under the identical
backtest? SPY buy-and-hold uses the same 260 test weeks, opens, DTB3 accrual, cost model and
equal-weight starting holdings as every other strategy, so its only trade is the first execution
(equal weight -> 100% SPY); afterwards a 100% SPY target equals the drifted holdings.

Also records the adjusted-close asset returns quoted in the report, so the report tables no
longer need the raw price files. Writes outputs/final/v1_50ep/posthoc/.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import final_experiment as fe
from final_proposal_experiment import backtest_weekly, rf_returns

RUN = ROOT/'outputs/final/v1_50ep'
ATTEMPT = RUN/'test/attempt1'
OUT = RUN/'posthoc'
NAME = 'SPY buy-and-hold'


def main():
    OUT.mkdir(exist_ok=True)
    close, opening, rates = fe.load_data()
    schedule = pd.read_csv(ATTEMPT/'weekly_schedule_test.csv',
                           parse_dates=['signal_date', 'execution_date', 'holding_end'])
    rf = rf_returns(opening.index[opening.index >= pd.Timestamp(fe.SPLITS['test'][0])], rates)
    weights = np.tile(np.eye(6)[fe.ASSETS.index('SPY')], (len(schedule), 1))
    reference = pd.read_csv(ATTEMPT/'test_daily_returns.csv', parse_dates=['date'])
    reference = reference[(reference.method == 'Equal Weight') & (reference.cost_bps == 10)].set_index('date')
    rows, metrics = [], []
    for cost in fe.COSTS:
        frame = backtest_weekly(opening, schedule, weights, rf, cost)
        if not (frame.index.equals(reference.index) and  # CSV round trip changes the last bit only
                np.allclose(frame.rf_return, reference.rf_return, rtol=0, atol=1e-15)):
            raise AssertionError('SPY path does not share the test dates and risk-free returns')
        day = frame.reset_index()[['date', 'period_start', 'gross_return', 'net_return', 'cost', 'turnover',
                                   'rf_return', 'rebalanced', 'net_value', 'drawdown']]
        day.insert(0, 'cost_bps', cost); day.insert(0, 'seed', -1); day.insert(0, 'method', NAME)
        rows.append(day)
        metrics.append(dict(split='test', method=NAME, seed=-1, cost_bps=cost, **fe.metric(frame)))
    pd.concat(rows).to_csv(OUT/'spy_buy_and_hold_daily_returns.csv', index=False)
    pd.DataFrame(metrics).to_csv(OUT/'spy_buy_and_hold_metrics.csv', index=False)

    def change(a, b):
        return close.loc[:b].iloc[-1] / close.loc[:a].iloc[-1] - 1
    facts = pd.DataFrame({'calendar_2022': change('2021', '2022'), 'end2020_to_end2025': change('2020', '2025'),
                          'end2017_to_end2020': change('2017', '2020')})
    facts.index.name = 'asset'
    facts.to_csv(OUT/'asset_period_returns.csv')
    print(pd.DataFrame(metrics).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
