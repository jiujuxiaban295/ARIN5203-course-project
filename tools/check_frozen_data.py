"""Offline check of the frozen six-asset snapshot; needs only numpy/pandas, never downloads."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/final_proposal'
ASSETS = ['SPY', 'EFA', 'EEM', 'IEF', 'TLT', 'GLD']
SPLITS = {'warmup': ('2005', '2005'), 'train': ('2006', '2017'),
          'validation': ('2018', '2020'), 'test': ('2021', '2025')}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    meta = json.loads((DATA / 'metadata.json').read_text())
    for name, digest in meta['sha256'].items():
        assert sha(DATA / name) == digest, f'hash mismatch: {name}'
    assert sha(DATA / 'ARIN5203_Proposal.pdf') == meta['proposal_sha256']
    assert sha(ROOT / 'sources/ARIN5203_Proposal_final.pdf') == meta['proposal_sha256']
    assert meta['assets'] == ASSETS

    close = pd.read_csv(DATA / 'adjusted_close.csv', index_col=0, parse_dates=True)
    opening = pd.read_csv(DATA / 'adjusted_open.csv', index_col=0, parse_dates=True)
    for frame in (close, opening):
        assert list(frame.columns) == ASSETS, list(frame.columns)
        assert frame.index.is_unique and frame.index.is_monotonic_increasing
        assert np.isfinite(frame.to_numpy()).all() and (frame.to_numpy() > 0).all()
    assert close.index.equals(opening.index)
    assert len(close) == meta['price_rows']

    counts = {}
    for name, (a, b) in SPLITS.items():
        part = close.loc[a:b]
        counts[name] = (len(part), str(part.index[0].date()), str(part.index[-1].date()))
    assert sum(counts[k][0] for k in ('train', 'validation', 'test')) == 5031

    rf = pd.read_csv(DATA / 'fred_dtb3.csv', parse_dates=['observation_date'])
    quotes = pd.to_numeric(rf['DTB3'], errors='coerce').dropna()
    assert rf['observation_date'].iloc[quotes.index[0]] <= close.index[0], 'no DTB3 quote before first price'

    print('PASS frozen data:', json.dumps(counts))
    print(f'DTB3: {len(rf)} rows, {rf["DTB3"].isna().sum()} empty quotes (holidays), '
          f'range {quotes.min()}..{quotes.max()}')


if __name__ == '__main__':
    try:
        main()
    except AssertionError as error:
        sys.exit(f'FAIL frozen data: {error}')
