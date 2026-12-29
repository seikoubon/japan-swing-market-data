from pathlib import Path
"""Extend the archived day interface to the latest locally complete quotes."""

import sys

import duckdb
import numpy as np
import pandas as pd

from freeze import DATA, FIXED, OUT, REPORTS, ROOT, original
from japan_swing.backtest.data import Source
sys.path.insert(0, str(REPORTS / 'holdout-open-close-20261120'))
from holdout_market import labels


WARMUP = '2025-06-02'
LOCAL = ROOT / 'paper_runtime/paper-holdout-20261120/source-cache'


def rolling(matrix, n, reduction):
    return getattr(pd.DataFrame(matrix).rolling(n, min_periods=n), reduction)().to_numpy()


def benchmark(start, end, sessions):
    inputs = [str(path) for path in sorted((DATA / 'indices').glob('2026-*.parquet'))]
    with duckdb.connect(config={'threads': 2}) as db:
        index = db.execute("""SELECT Date::varchar date, O open, C close FROM read_parquet(?)
           WHERE Code='0000' AND Date BETWEEN ?::date AND ?::date ORDER BY Date""",
           [inputs, start, end]).fetchdf()
    assert index['date'].tolist() == list(sessions)
    assert (index[['open', 'close']] > 0).all().all()
    index.to_csv(OUT / 'topix-input.csv', index=False, encoding='utf-8-sig')
    return index.set_index('date')


class Market:
    def __init__(self, protocol):
        start, end = protocol['period']
        base = original.account.pilot.intraday.base
        source = Source(DATA.parent, WARMUP, end, include_execution=True)
        try:
            cursor = source.con.execute(source.sql, source.args)
            frame = cursor.df()
        finally:
            source.close()
        frame.columns = ('day', 'n', 'code', 'episode', 'o', 'c', 'v', 'f', 'rights', 'ordinary',
                         'h', 'l', 'va', 'market', 'product')
        assert not frame.duplicated(['day', 'code']).any()
        self.dates = np.asarray(frame['day'].dt.strftime('%Y-%m-%d').drop_duplicates().tolist())
        self.codes = np.asarray(sorted(frame['code'].unique()))
        self.code_index = {code: j for j, code in enumerate(self.codes)}
        day_index = {day: i for i, day in enumerate(self.dates)}
        i = frame['day'].dt.strftime('%Y-%m-%d').map(day_index).to_numpy()
        j = frame['code'].map(self.code_index).to_numpy()
        shape = len(self.dates), len(self.codes)
        self.b = np.zeros(shape, dtype=base.BAR)
        self.x = np.zeros(shape, dtype=base.EXTRA)
        assert frame['f'].gt(0).all()
        for key in ('o', 'c', 'v', 'f'):
            self.b[key][i, j] = frame[key].to_numpy(dtype=float)
        for key in ('h', 'l', 'va'):
            self.x[key][i, j] = frame[key].to_numpy(dtype=float)
        self.b['ep'][i, j] = frame['episode'].to_numpy(dtype=int)
        self.b['r'][i, j] = frame['rights'].eq('3').to_numpy()
        self.b['ok'][i, j] = frame['ordinary'].fillna(False).to_numpy()
        self.x['ids'][i, j, 0] = frame['market'].fillna(0).to_numpy(dtype=int)
        self.x['ids'][i, j, 1] = frame['product'].fillna(0).to_numpy(dtype=int)
        b, x = self.b, self.x
        self.valid = ((b['ok'] == 1) & (b['r'] == 0) & (b['ep'] > 0) & (b['v'] > 0) &
                      (b['o'] > 0) & (b['c'] > 0) & (b['f'] > 0) & (x['l'] > 0) & (x['h'] >= x['l']))
        self.streak = np.zeros(shape, dtype=np.int16)
        consecutive_liquidity = np.zeros(shape, dtype=np.int16)
        valid_volume = (b['ep'] > 0) & (b['v'] > 0) & (x['va'] > 0)
        self.streak[0], consecutive_liquidity[0] = self.valid[0], valid_volume[0]
        for t in range(1, len(self.dates)):
            same = b['ep'][t] == b['ep'][t - 1]
            self.streak[t] = np.where(self.valid[t], 1 + self.streak[t - 1] * same, 0)
            consecutive_liquidity[t] = np.where(valid_volume[t], 1 + consecutive_liquidity[t - 1] * same, 0)
        adjust = np.cumprod(np.where((b['f'] > 0) & (b['r'] == 0), b['f'], 1.), axis=0)
        for k, matrix in enumerate((b['v'] * adjust, x['va'])):
            adjusted = rolling(np.where(valid_volume, matrix, np.nan), 20, 'mean')
            if k == 0:
                adjusted = adjusted / adjust
            x['av'][:, :, k] = np.where(b['ep'] == 0, 0., np.where(consecutive_liquidity >= 20, adjusted, np.nan))
        self.liq = rolling(np.where(self.valid, x['va'], np.nan), 20, 'median')
        with np.errstate(divide='ignore', invalid='ignore'):
            self.intra = np.where(self.valid, b['c'] / b['o'] - 1, np.nan)
        lookup = labels()
        if original.sha(LOCAL / 'sectors-2026.json') != Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[0]:
            raise ValueError('JPX industry digest')
        saved = original.load(LOCAL / 'sectors-2026.json')
        jpx_sha = Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[1]
        assert saved['pdf_sha256'] == jpx_sha and len(saved['rows']) > 2500
        groups = {2025: lookup.loc[lookup['use_year'].eq(2025)].set_index('code')['sector'],
                  2026: pd.Series(saved['rows'], dtype=str)}
        self.sectors = {year: g.reindex(self.codes).fillna('').to_numpy() for year, g in groups.items()}
        self.eligible = np.zeros(shape, dtype=bool)
        for year, sectors in self.sectors.items():
            ix = np.flatnonzero(np.char.startswith(self.dates, str(year)))
            if year == 2025:
                # The exact November 2024 membership anchor is supplied by the
                # original market cache, which covers that day.
                anchor = self.archived_anchor(base, '2024-12-01')
            else:
                anchor = b['ep'][self.dates.searchsorted('2025-12-01') - 1]
            self.eligible[ix] = (self.valid[ix] & (self.streak[ix] >= 60) & (self.liq[ix] >= 1e8) &
                                 (b['c'][ix] * 100 <= 500_000) & (sectors != '') & (b['ep'][ix] == anchor))
        self.sessions = list(np.flatnonzero(self.dates >= start))
        assert list(self.dates[self.sessions]) == sorted(self.dates[self.sessions])
        assert len(self.sessions) == protocol['sessions'] and self.dates[-1] == end
        assert len(self.sessions) == self.b.shape[0] - self.sessions[0]
        self.source_info = {
            'read_from': WARMUP, 'evaluation_period': [start, end], 'sessions': len(self.sessions),
            'jpx_2025_11_sha256': jpx_sha, 'jpx_2026_issue_count': len(saved['rows']),
            'partitions': {p.relative_to(DATA).as_posix(): original.sha(p)
                           for kind in ('prices', 'master', 'calendar', 'indices')
                           for p in sorted((DATA / kind).glob('*.parquet')) if WARMUP[:7] <= p.stem <= end[:7]},
            'legacy_overlap': self.verify_overlap(base),
        }
        original.save(OUT / 'market-evidence.json', self.source_info)

    @staticmethod
    def archived_meta(base):
        meta = original.load(base.CACHE / 'meta.json')
        return np.array([row[0] for row in meta['days']]), pd.Index(meta['codes'])

    def archived_anchor(self, base, before):
        dates, codes = self.archived_meta(base)
        if before != '2024-12-01' or dates[0] != '2024-11-29' or dates[1] < before:
            raise ValueError("Unknown membership anchor")
        anchors = np.asarray(original.load(base.CACHE / 'compact.json')['anchor'], dtype=base.BAR['ep'])
        index = codes.get_indexer(self.codes)
        anchor = np.zeros(len(index), dtype=base.BAR['ep'])
        present = index >= 0
        anchor[present] = anchors[index[present]]
        return anchor

    def verify_overlap(self, base):
        from frozen_compare import verify
        dates,codes=self.archived_meta(base)
        return verify(self,base,dates,codes,original.load(base.CACHE/'compact.json'))


if __name__ == '__main__':
    fixed = original.load(FIXED)
    market = Market(fixed)
    benchmark(*fixed['period'], market.dates[market.sessions].tolist())
    print(f'{len(market.sessions)} market sessions prepared and verified', flush=True)
