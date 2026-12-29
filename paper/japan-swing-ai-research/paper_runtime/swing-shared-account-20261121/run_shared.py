"""Replay all frozen portfolios using the close-exit simulator and shared capital."""

from collections import Counter
from itertools import zip_longest
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd

from protocol import ARCHIVE, CAPITAL, FIXED, HOLDS, OUT, SLOTS, original


CASES = OUT / 'accounts'
OVERRIDES = (
    (
        "    sequence = 0\n    realized_side = Counter()\n",
        "    sequence = 0\n    realized_side = Counter()\n"
        "    realized_strategy, attributed = Counter(), 0\n",
    ),
    (
        "'lot_basis':order['lot_basis'], 'direction':direction}",
        "'lot_basis':order['lot_basis'], 'direction':direction, 'strategy':order['strategy'], "
        "'planned_hold':order['planned_hold']}\n                    prepared.owners[sequence] = order['strategy']",
    ),
    (
        "p.get('restricted') or session+1-p['entry_session'] < cfg.hold_days",
        "p.get('restricted') or session+1-p['entry_session'] < p['planned_hold']",
    ),
    (
        "            for rank,code,episode,volume,direction in candidates:\n",
        """            sleeve_cap = side_budget[1] / len(prepared.members)
            sleeve_available = dict.fromkeys(prepared.members, sleeve_cap)
            for position in positions.values():
                sleeve_available[position['strategy']] -= position['cost']
            occupied_codes = {position['code']: position['strategy'] for position in positions.values()}
            pending_codes = {}
            for rank,code,episode,volume,direction,owner,planned_hold in candidates:
                if number + planned_hold >= len(prepared.meta['days']):
                    continue
                if code in held:
                    previous_owner = occupied_codes.get(code) or pending_codes.get(code)
                    if owner != previous_owner:
                        label = 'held' if code in occupied_codes else 'same_morning'
                        prepared.conflicts[owner, label, previous_owner] += 1
                    continue
                if slots <= 0:
                    break
""",
    ),
    (
        "min(available,side_available[direction])/(limit*(1+fee))",
        "min(available,side_available[direction],sleeve_available[owner])/(limit*(1+fee))",
    ),
    (
        "                side_available[direction] -= reserved\n",
        "                side_available[direction] -= reserved\n"
        "                sleeve_available[owner] -= reserved\n"
        "                pending_codes[code] = owner\n",
    ),
    (
        "'decision_date':when,'lot':lot,'lot_basis':basis,'rank':rank,'market':x['market']",
        "'decision_date':when,'lot':lot,'lot_basis':basis,'rank':rank,'market':x['market'],"
        "'strategy':owner,'planned_hold':planned_hold",
    ),
    (
        "        previous = bars\n",
        """        for trade in trades[attributed:]:
            owner = prepared.owners[trade['position_id']]
            trade['strategy'] = owner
            realized_strategy[owner] += trade['pnl']
        attributed = len(trades)
        pnl = {owner: realized_strategy[owner] for owner in prepared.members}
        for pos in positions.values():
            pnl[pos['strategy']] += position_value(pos) - pos['cost']
        if abs(sum(pnl.values()) - (equity-cfg.capital)) > 1e-5:
            raise ValueError(f'Strategy attribution does not reconcile with account equity on {when}')
        curve[-1].update({f'{owner}_pnl_to_date': value for owner, value in pnl.items()})
        curve[-1]['open_positions'] = len(positions)
        prepared.capture(when, positions.values())
        previous = bars
""",
    ),
)


def restore(protocol):
    sys.path.insert(0, str(original.PRIOR))
    prior = original.module('runner', original.PRIOR / 'runner.py')
    prior.set_arithmetic_threads()
    # Follow the timing audit. The cache can hold later years, so hash its 2025-bounded
    # market partitions and avoid hashing the full binary store.
    quote_files = {'bars.bin', 'execution.bin'}
    sha = prior.engine.sha
    with patch.object(prior.engine, 'sha', side_effect=lambda p: (
            'verified via bounded prices' if Path(p).name in quote_files else sha(p))):
        market = prior.HeldoutMarket()
    first, last = (str(market.dates[t]) for t in (market.sessions[0], market.sessions[-1]))
    assert [first, last] == protocol['period'] and str(market.dates[-1]) == last
    market.code_index = {str(code): j for j, code in enumerate(market.codes)}
    prior.engine.panels = lambda data: data.sectors
    days = {t: prior.engine.Day(market, t, market.sectors) for t in market.sessions}
    books, signatures = {}, {}
    for key, plan in protocol['strategies'].items():
        for path, expected in plan['sources'].items():
            assert original.sha(Path(path)) == expected, path
        dest = OUT / 'inputs' / key
        dest.mkdir(parents=True, exist_ok=True)
        saved = original.load(ARCHIVE / 'cases' / key / 'inputs/evidence.json')
        assert market.source_info['price_partition_sha256'] == saved['market']['price_partition_sha256']
        assert original.sha(original.TOPIX) == saved['topix_sha256']
        assert original.sha(original.FULL / 'account.py') == saved['account_sha256']
        assert original.sha(original.FULL.parent / 'pilot.py') == saved['pilot_sha256']
        scorer, evidence = original.restore_scores(key, market, prior, dest)
        book = original.RankBook(market)
        for t, day in days.items():
            ordered = original.rank_day(day, scorer(day), False)
            if ordered.size:
                book.days[t] = ordered
        signature = original.account.signature(book, (SLOTS, 0), 1., None)
        assert signature == saved['rank_signature'], key
        assert sum(len(q) for q in book.days.values()) == saved['prepared_rank_rows']
        signatures[key] = {'rank_signature': signature, 'execution_engine_sha256': saved['execution_engine_sha256'],
                           'days': len(book.days), 'ranked_rows': saved['prepared_rank_rows']}
        original.save(dest / 'evidence.json', {**evidence, **signatures[key]})
        books[key] = book
        print(f'{key}: reproduced every archived rank ({len(book.days)} mornings)', flush=True)
    original.save(OUT / 'signals-evidence.json', {
        'fixed_protocol_sha256': original.sha(FIXED), 'strategies': signatures,
        'market': market.source_info, 'topix_sha256': original.sha(original.TOPIX),
    })
    return market, books, signatures


class SharedInput(original.account.AccountInput):
    def __init__(self, market, books, members):
        super().__init__(market, {}, (SLOTS, 0), 1., None)
        self.members, self.books = tuple(members), books
        self.conflicts, self.owners, self.holdings = Counter(), {}, []
        self.trade_no = {t: i for i, t in enumerate(market.sessions)}

    def candidates(self, bars, available, budget, side_available, side_occupied, held):
        t = bars.session + 1
        offset = self.trade_no[t] % len(self.members)
        sequence = self.members[offset:] + self.members[:offset]
        queues = [self.books[key].get(t, ()) for key in sequence]
        for rows in zip_longest(*queues):
            for key, row in zip(sequence, rows):
                if row is not None:
                    yield (*row, key, HOLDS[key])

    def capture(self, day, positions):
        sectors = self.market.sectors[int(day[:4])]
        for p in positions:
            code = p['code']
            self.holdings.append({'date': day, 'strategy': p['strategy'], 'code': code,
                                  'sector': sectors[self.market.code_index[code]] or '業種不明',
                                  'shares': p['shares'], 'value': p['shares'] * p['mark'],
                                  'cost': p['cost'], 'position_id': p['id']})


def record(case, metrics, raw, shared):
    case.mkdir(exist_ok=True)
    for name in ('curve', 'orders', 'trades', 'closed_trades'):
        frame = pd.DataFrame(raw[name])
        if name == 'curve':
            frame = frame.drop(columns=['asset_components'])
        frame.to_csv(case / f'{name}.csv.gz', index=False, compression='gzip')
    pd.DataFrame(shared.holdings).to_csv(case / 'holdings.csv.gz', index=False, compression='gzip')
    original.save(case / 'execution-events.json', raw['corporate_event_history'])
    original.save(case / 'open-positions.json', raw['open_positions'])
    original.save(case / 'order-overlaps.json', [
        {'strategy': owner, 'reason': reason, 'position_owner': other, 'count': n}
        for (owner, reason, other), n in sorted(shared.conflicts.items())])
    original.save(case / 'metrics.json', {**metrics, 'members': shared.members,
                  'unresolved_valuation': raw['unresolved_valuation'],
                  'fixed_protocol_sha256': original.sha(FIXED)})


def verify_single(member, raw, metrics):
    archived = ARCHIVE / 'cases' / member / str(HOLDS[member])
    for name, source in (('curve', 'daily.csv'), ('orders', 'orders.csv.gz'), ('trades', 'trades.csv.gz')):
        prior = pd.read_csv(archived / source, dtype={'code': str, 'episode': str})
        now = pd.DataFrame(raw[name])
        fields = (['date', 'equity', 'cash', 'invested'] if name == 'curve' else list(prior))
        pd.testing.assert_frame_equal(now[fields], prior[fields], check_dtype=False, rtol=1e-12, atol=1e-7)
    saved = original.load(archived / 'summary.json')
    for field in ('2024_pnl', '2025_pnl', '2024_excess', '2025_excess', 'max_dd_pct', 'trades'):
        assert np.isclose(metrics[field], saved[field], rtol=1e-12, atol=1e-6), (member, field)


def main():
    protocol = original.load(FIXED)
    assert original.sha(ARCHIVE / 'fixed-protocol.json') == protocol['archived_protocol_sha256']
    CASES.mkdir(exist_ok=True)
    market, books, signatures = restore(protocol)
    index = original.Topix(market)
    account = original.reuse_account()
    create = account.pilot.create_close_pilot
    with patch.object(account.pilot, 'create_close_pilot', side_effect=lambda changes: create((*changes, *OVERRIDES))):
        simulate, sha = account.simulator()
    assert {row['execution_engine_sha256'] for row in signatures.values()} == {sha}
    for row in protocol['configurations']:
        started = perf_counter()
        shared = SharedInput(market, books, row['members'])
        config = account.pilot.swing.ExecutionConfig(hold_days=min(HOLDS[key] for key in shared.members),
            capital=CAPITAL, max_positions=SLOTS, fee_bps=0, slippage_bps=0, impact_bps_at_one_percent=0,
            min_prior_close=0, min_daily_value=0, min_average_value=0, unknown_lot_policy='assume100')
        raw, _ = simulate(shared, config, paired=False)
        metrics = account.summarize(index, raw, config.hold_days)
        if len(shared.members) == 1:
            verify_single(shared.members[0], raw, metrics)
        record(CASES / row['id'], metrics, raw, shared)
        print(f"{row['id']} saved in {perf_counter()-started:.1f}s", flush=True)


if __name__ == '__main__':
    main()
