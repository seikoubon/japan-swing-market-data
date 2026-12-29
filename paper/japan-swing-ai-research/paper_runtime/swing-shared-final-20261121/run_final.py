"""Replay exactly the saved combinations through the final observed 2026 close."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from final_market import Market, benchmark
from final_signals import restore
from freeze import FIXED, OUT, PREVIOUS, original, shared
from metrics import check_account, concentration, segment, track_match


CASES = OUT / 'accounts'


def simulator():
    account = original.account
    build = account.pilot.create_close_pilot

    def with_open_window(changes):
        # The earlier report was closed at the boundary. For this valuation
        # window keep future scheduled exits and mark open positions in place.
        all_changes, changed = [], 0
        for before, after in (*changes, *shared.OVERRIDES):
            updated = after.replace(' if can_finish_in_period else ()', '').replace(
                "                if number + planned_hold >= len(prepared.meta['days']):\n"
                "                    continue\n", '')
            changed += int(after != updated)
            all_changes.append((before, updated))
        assert changed == 2
        return build(tuple(all_changes))

    with patch.object(account.pilot, 'create_close_pilot', side_effect=with_open_window):
        execute, fingerprint = account.simulator()
    for key in shared.HOLDS:
        proof = original.load(original.OUT / 'cases' / key / 'inputs/evidence.json')
        assert proof['execution_engine_sha256'] == fingerprint
    return execute


def prices_at_end(raw, market, end):
    details = []
    for pos in raw['open_positions']:
        code = pos['code']
        j = market.code_index[code]
        r = market.b[-1, j]
        matches = r['ep'] == int(pos['episode']) and np.isfinite(r['c']) and r['c'] > 0 and (
            abs(r['c'] - pos['mark']) < 1e-7 and not pos.get('restricted'))
        details.append({**pos, 'valuation_date': end, 'market_close': float(r['c']) if np.isfinite(r['c']) else None,
                        'basis': '評価日終値' if matches else '最終確認価格・要確認',
                        'market_value_yen': pos['shares'] * pos['mark'],
                        'unrealized_pnl_yen': pos['shares'] * pos['mark'] - pos['cost'],
                        'planned_exit_after_cutoff': market.sessions[-1] - pos['entry_session'] + 1 < pos['planned_hold']})
    return details


def periods(curve, fills, ends, members):
    yield segment(curve, 1, len(curve) - 1, fills, ends, members, '通期')
    months = pd.Series(curve.index[1:]).str[:7]
    for label, indices in months.groupby(months):
        yield segment(curve, int(indices.index[0]) + 1, int(indices.index[-1]) + 1, fills, ends, members, label)


def portfolio(protocol, market, topix, execute, books, name, members):
    capital, slots = protocol['capital'], protocol['slots']
    assert (capital, slots, protocol['lot'], protocol['roundtrip_bp']) == (2_000_000, 5, 100, 0)
    data = shared.SharedInput(market, books, members)
    cfg = original.account.pilot.swing.ExecutionConfig(
        hold_days=min(shared.HOLDS[key] for key in members), capital=capital, max_positions=slots,
        fee_bps=0, slippage_bps=0, impact_bps_at_one_percent=0, min_prior_close=0, min_daily_value=0,
        min_average_value=0, unknown_lot_policy='assume100')
    raw, _ = execute(data, cfg, paired=False)
    curve = pd.DataFrame(raw['curve']).drop(columns='asset_components').set_index('date')
    orders = pd.DataFrame(raw['orders'])
    trades = pd.DataFrame(raw['trades'])
    ends = pd.DataFrame(raw['closed_trades'])
    holdings = pd.DataFrame(data.holdings)
    fills = orders.loc[orders['side'].eq('buy') & orders['state'].eq('filled')]
    check_account(curve, orders, holdings, trades, members)
    assert len(fills) == len(ends) + len(raw['open_positions'])
    dates = curve.index.tolist()
    assert [dates[1], dates[-1]] == protocol['period']
    current = prices_at_end(raw, market, dates[-1])
    for trade in raw['trades']:
        tpx = trade['cost'] * (topix.at[trade['exit_date'], 'close'] / topix.at[trade['entry_date'], 'open'] - 1.)
        trade.update(topix_pnl_yen=tpx, excess_pnl_yen=trade['pnl'] - tpx)
    trades = pd.DataFrame(raw['trades'])
    curve['topix_matched_pnl_to_date'] = track_match(dates, trades, raw['open_positions'], topix)
    curve['topix_hold_equity'] = np.r_[capital, capital * topix['close'] / topix.iloc[0]['open']]
    curves = curve.reset_index()
    curves['account'] = name
    stats = list(periods(curve, fills, ends, members))
    overview, monthly = stats[0], stats[1:]
    realized, unrealized = float(trades['pnl'].sum()), sum(pos['unrealized_pnl_yen'] for pos in current)
    np.testing.assert_allclose(realized + unrealized, overview['pnl_yen'], rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(overview['max_dd_pct'], 100 * raw['metrics']['max_drawdown'], rtol=1e-12)
    tpx_marks = sum(p['cost'] * (topix.iloc[-1]['close'] / topix.at[p['entry_date'], 'open'] - 1.)
                    for p in current)
    np.testing.assert_allclose(trades['topix_pnl_yen'].sum() + tpx_marks, overview['topix_matched_yen'], atol=1e-6)
    conc, _ = concentration(holdings, name)
    exposure = holdings.groupby(['date', 'code'], as_index=False)['value'].sum()
    exposure['pct_of_equity'] = exposure['value'] / exposure['date'].map(curve['equity']) * 100
    max_stock = exposure.sort_values('pct_of_equity', ascending=False).iloc[0]
    overview.update(account=name, realized_yen=realized, unrealized_yen=unrealized,
                    end_positions=len(current), incomplete_marks=sum(p['basis'] != '評価日終値' for p in current),
                    unresolved_events=raw['unresolved_valuation']['event_count'],
                    end_invested_yen=float(curve.iloc[-1]['invested']),
                    max_stock_pct_of_equity=float(max_stock['pct_of_equity']), max_stock_code=max_stock['code'],
                    max_stock_date=max_stock['date'], **conc)
    attribution = []
    for key in members:
        own_realized = float(trades.loc[trades['strategy'].eq(key), 'pnl'].sum())
        own_unrealized = sum(p['unrealized_pnl_yen'] for p in current if p['strategy'] == key)
        pnl = overview[f'{key}_pnl_yen']
        np.testing.assert_allclose(own_realized + own_unrealized, pnl, atol=1e-6)
        attribution.append({'account': name, 'strategy': key, 'realized_yen': own_realized,
                            'unrealized_yen': own_unrealized, 'total_pnl_yen': pnl})
    case = CASES / name
    case.mkdir(parents=True, exist_ok=True)
    saved = (('daily.csv', curves), ('orders.csv', orders), ('trades.csv', trades),
             ('holdings.csv', holdings), ('open-at-evaluation.csv', pd.DataFrame(current)))
    for filename, frame in saved:
        frame.to_csv(case / filename, encoding='utf-8-sig', index=False)
    original.save(case / 'execution-events.json', raw['corporate_event_history'])
    original.save(case / 'summary.json', overview)
    return overview, [{**row, 'account': name} for row in monthly], curves, attribution


def index_benchmark(protocol, topix, first_day_before):
    date = [first_day_before, *topix.index]
    equity = np.r_[protocol['capital'], protocol['capital'] * topix['close'] / topix.iloc[0]['open']]
    series = pd.DataFrame({'equity': equity, 'topix_hold_equity': equity,
                           'invested': np.r_[0., equity[1:]], 'TOPIX_pnl_to_date': equity - equity[0],
                           'topix_matched_pnl_to_date': equity - equity[0]}, index=pd.Index(date, name='date'))
    stats = list(periods(series, pd.DataFrame(columns=['execution_date']), pd.DataFrame(columns=['exit_date']), ('TOPIX',)))
    overview, monthly = stats[0], stats[1:]
    overview.update(account='TOPIX', realized_yen=0., unrealized_yen=overview['pnl_yen'], end_positions=None,
                    incomplete_marks=0, unresolved_events=0, max_stock_pct_of_equity=None)
    return overview, [{**row, 'account': 'TOPIX'} for row in monthly], series.reset_index().assign(account='TOPIX')


def paper_decision(protocol, accounts):
    main = next(row for row in accounts if row['account'] == protocol['focus'])
    nz = next(row for row in accounts if row['account'] == protocol['comparison_single'])
    tests = {'positive_yen': bool(main['pnl_yen'] > 0),
             'positive_matched_topix': bool(main['topix_matched_excess_yen'] > 0),
             'dd_shallower_than_nz001': bool(main['max_dd_pct'] > nz['max_dd_pct'])}
    return {'tests': tests, 'all_pass': all(tests.values()) and main['incomplete_marks'] == 0,
            'period': protocol['period']}


def main():
    started = perf_counter()
    protocol = original.load(FIXED)
    assert original.sha(PREVIOUS / 'final-candidates.json') == protocol['source_candidate_sha256']
    assert original.sha(PREVIOUS / 'fixed-protocol.json') == protocol['source_protocol_sha256']
    market = Market(protocol)
    topix = benchmark(*protocol['period'], market.dates[market.sessions].tolist())
    books = restore(market)
    execute = simulator()
    accounts, monthly, curves, attribution = [], [], [], []
    cases = [(item['account'], tuple(item['strategies'])) for item in protocol['accounts']]
    cases.append(('NZ001', ('NZ001',)))
    for name, members in cases:
        row, month, daily, parts = portfolio(protocol, market, topix, execute, books, name, members)
        accounts.append(row)
        monthly.extend(month)
        curves.append(daily)
        attribution.extend(parts)
        print(f'{name}: pnl={row["pnl_yen"]:,.0f}, matched excess={row["topix_matched_excess_yen"]:,.0f}, '
              f'DD={row["max_dd_pct"]:.2f}%, marked {row["end_positions"]}', flush=True)
    row, month, daily = index_benchmark(protocol, topix, str(market.dates[market.sessions[0] - 1]))
    accounts.append(row)
    monthly.extend(month)
    curves.append(daily)
    for filename, frame in (('comparison.csv', pd.DataFrame(accounts)), ('monthly.csv', pd.DataFrame(monthly)),
                            ('daily-balances.csv', pd.concat(curves, ignore_index=True)),
                            ('attribution.csv', pd.DataFrame(attribution))):
        frame.to_csv(OUT / filename, encoding='utf-8-sig', index=False)
    original.save(OUT / 'paper-decision.json', {**paper_decision(protocol, accounts),
                  'run_seconds': round(perf_counter() - started, 2)})


if __name__ == '__main__':
    main()
