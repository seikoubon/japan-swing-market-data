"""Aggregate and independently reconcile all shared-account ledgers."""

import numpy as np
import pandas as pd

from protocol import CAPITAL, FIXED, HOLDS, OUT, SLOTS, YEARS, original


def recovery(values):
    """Drawdown episodes use the most recent close at a peak and count sessions."""
    episodes = []
    peak = trough = 0
    for i in range(1, len(values)):
        if values[i] >= values[peak] - 1e-8:
            if trough > peak:
                episodes.append((peak, trough, i, True))
            peak = trough = i
        elif values[i] < values[trough]:
            trough = i
    if trough > peak:
        episodes.append((peak, trough, len(values) - 1, False))
    if not episodes:
        return {'max_dd_pct': 0., 'peak_to_recovery_days': 0, 'trough_to_recovery_days': 0,
                'max_dd_recovered': True, 'longest_recovery_days': 0, 'longest_recovered': True,
                'max_dd_peak_index': 0, 'max_dd_trough_index': 0, 'max_dd_end_index': 0}
    drawdown = lambda e: values[e[1]] / values[e[0]] - 1.
    peak, trough, end, done = episode = min(episodes, key=drawdown)
    longest = max(episodes, key=lambda e: (e[2] - e[0], not e[3]))
    return {'max_dd_pct': 100. * drawdown(episode), 'peak_to_recovery_days': end - peak,
            'trough_to_recovery_days': end - trough, 'max_dd_recovered': done,
            'longest_recovery_days': longest[2] - longest[0], 'longest_recovered': longest[3],
            'max_dd_peak_index': peak, 'max_dd_trough_index': trough, 'max_dd_end_index': end}


def track_match(dates, trades, pending, topix):
    closes = topix['close'].reindex(dates[1:]).to_numpy()
    day = {date: t for t, date in enumerate(dates)}
    values = np.zeros(len(dates))
    legs = [(r.entry_date, r.exit_date, r.cost) for r in trades.itertuples(index=False)]
    legs.extend((r['entry_date'], dates[-1], r['cost']) for r in pending)
    for enter, exit_, cost in legs:
        start, end = day[enter], day[exit_]
        path = cost * (closes[start - 1:end] / topix.at[enter, 'open'] - 1.)
        values[start:end + 1] += path
        values[end + 1:] += path[-1]
    return values


def check_account(curve, orders, holdings, trades, members):
    for date, bars in holdings.groupby('date'):
        assert bars['code'].is_unique and len(bars) <= SLOTS, date
    np.testing.assert_allclose(curve['invested'], holdings.groupby('date')['value'].sum().reindex(curve.index, fill_value=0),
                               rtol=1e-12, atol=1e-6)
    assert (curve['cash'] >= -1e-7).all()
    np.testing.assert_allclose(curve['equity'], curve['cash'] + curve['invested'] + curve['receivables'],
                               rtol=1e-12, atol=1e-6)
    assert (orders['shares'] % 100 == 0).all()
    assert (orders['planned_hold'] == orders['strategy'].map(HOLDS)).all()
    np.testing.assert_allclose(orders['limit_price'], orders['reference'] * 1.03, atol=1e-7)
    order_caps = orders['decision_date'].map(curve['equity']).clip(upper=CAPITAL) / SLOTS
    assert (orders['reserved_cash'] <= order_caps + 1e-6).all()
    ranks = trades.loc[trades['exit_reason'].eq('scheduled_close')]
    assert (ranks['holding_sessions'] >= ranks['strategy'].map(HOLDS)).all()
    by_sleeve = holdings.groupby(['date', 'strategy'])['cost'].sum()
    for date, day in orders.groupby('decision_date'):
        held = holdings.loc[holdings['date'].eq(date)]
        assert day['code'].is_unique and set(day['code']).isdisjoint(held['code'])
        assert len(day) + len(held) <= SLOTS
        assert day['reserved_cash'].sum() <= curve.at[date, 'cash'] + 1e-6
        actual = day.loc[day['state'].eq('filled')]
        assert (actual['price'] <= actual['limit_price'] + 1e-6).all()
        sleeve = min(curve.at[date, 'equity'], CAPITAL) / len(members)
        for owner, group in day.groupby('strategy'):
            room = max(0., sleeve - by_sleeve.get((date, owner), 0.))
            assert group['reserved_cash'].sum() <= room + 1e-6, (date, owner)
            assert group['rank'].is_monotonic_increasing


def concentration(holdings, key):
    total = holdings['value'].sum()
    daily = holdings.groupby('date')['value'].sum()
    row, details = {}, []
    for kind in ('code', 'sector'):
        by_day = holdings.groupby(['date', kind])['value'].sum().reset_index()
        fractions = by_day['value'] / by_day['date'].map(daily)
        row[f'mean_largest_{kind}_pct'] = 100 * fractions.groupby(by_day['date']).max().mean()
        row[f'mean_{kind}_hhi'] = fractions.pow(2).groupby(by_day['date']).sum().mean()
        exposure = holdings.groupby(kind)['value'].sum().sort_values(ascending=False, kind='stable')
        for name, value in exposure.items():
            details.append({'account': key, 'kind': kind, 'label': name, 'yen_days': value, 'share_pct': 100 * value / total})
        row[f'top_{kind}'] = exposure.index[0]
        row[f'top_{kind}_pct'] = 100 * exposure.iloc[0] / total
    return row, details


def segment(curve, first, last, fills, ends, members, name):
    selected = curve.iloc[first:last + 1]
    equity = curve['equity'].iloc[first - 1:last + 1]
    index_hold = curve['topix_hold_equity'].iloc[first - 1:last + 1]
    matched = curve['topix_matched_pnl_to_date'].iloc[first - 1:last + 1]
    risk = recovery(equity.to_numpy())
    for kind in ('peak', 'trough', 'end'):
        risk[f'max_dd_{kind}_date'] = equity.index[risk.pop(f'max_dd_{kind}_index')]
    last_high = np.flatnonzero(equity.to_numpy() >= equity.max() - 1e-8)[-1]
    risk.update(ending_dd_pct=100 * (equity.iloc[-1] / equity.iloc[last_high] - 1),
                unfinished_recovery_days=len(equity) - 1 - last_high,
                last_high_date=equity.index[last_high])
    index_risk = recovery(index_hold.to_numpy())
    pnl = equity.iloc[-1] - equity.iloc[0]
    matched_pnl = matched.iloc[-1] - matched.iloc[0]
    buyhold_pnl = index_hold.iloc[-1] - index_hold.iloc[0]
    pnl_by_strategy = {}
    for key in members:
        part = curve[f'{key}_pnl_to_date'].iloc[first - 1:last + 1]
        pnl_by_strategy[key] = part.iloc[-1] - part.iloc[0]
    np.testing.assert_allclose(sum(pnl_by_strategy.values()), pnl, rtol=1e-12, atol=1e-5)
    gains = sum(value for value in pnl_by_strategy.values() if value > 1e-7)
    losses = -sum(value for value in pnl_by_strategy.values() if value < -1e-7)
    return {
        'period': name, 'first_session': selected.index[0], 'last_session': selected.index[-1],
        'starting_equity': equity.iloc[0], 'ending_equity': equity.iloc[-1],
        'pnl_yen': pnl, 'return_pct': 100 * pnl / equity.iloc[0],
        'topix_matched_yen': matched_pnl, 'topix_matched_excess_yen': pnl - matched_pnl,
        'topix_hold_yen': buyhold_pnl, 'topix_hold_return_pct': 100 * buyhold_pnl / index_hold.iloc[0],
        'topix_hold_gap_yen': pnl - buyhold_pnl, 'topix_hold_dd_pct': index_risk['max_dd_pct'],
        'topix_hold_peak_to_recovery_days': index_risk['peak_to_recovery_days'],
        'topix_hold_trough_to_recovery_days': index_risk['trough_to_recovery_days'],
        'topix_hold_longest_recovery_days': index_risk['longest_recovery_days'],
        'topix_hold_longest_recovered': index_risk['longest_recovered'],
        'topix_hold_max_dd_recovered': index_risk['max_dd_recovered'],
        'average_invested_pct': 100 * (selected['invested'] / selected['equity']).mean(),
        'filled_entries': len(fills[fills['execution_date'].between(selected.index[0], selected.index[-1])]),
        'closed_positions': len(ends[ends['exit_date'].between(selected.index[0], selected.index[-1])]),
        **risk, 'positive_strategy_pnl_yen': gains, 'negative_strategy_pnl_abs_yen': losses,
        'offset_yen': min(gains, losses), **{f'{k}_pnl_yen': value for k, value in pnl_by_strategy.items()},
    }


def portfolio(case, row, topix):
    name, members = row['id'], row['members']
    directory = OUT / 'accounts' / name
    curve = pd.read_csv(directory / 'curve.csv.gz', dtype={'date': str}).set_index('date')
    frames = [pd.read_csv(directory / f'{key}.csv.gz', dtype={'code': str}) for key in (
        'orders', 'trades', 'closed_trades', 'holdings')]
    orders, trades, ends, holdings = frames
    pending = original.load(directory / 'open-positions.json')
    raw = original.load(directory / 'metrics.json')
    assert raw['fixed_protocol_sha256'] == original.sha(FIXED)
    fills = orders.loc[orders['state'].eq('filled')]
    assert len(fills) == raw['entry_count'] == len(ends) + len(pending)
    assert len(ends) == raw['trades']
    check_account(curve, orders, holdings, trades, members)
    dates = curve.index.tolist()
    assert [dates[1], dates[-1]] == case['period']
    closes = topix['close'].reindex(dates[1:])
    assert closes.notna().all()
    curve['topix_hold_equity'] = np.r_[CAPITAL, CAPITAL * closes / topix.at[dates[1], 'open']]
    curve['topix_matched_pnl_to_date'] = track_match(dates, trades, pending, topix)
    curve['topix_matched_excess_to_date'] = curve['equity'] - CAPITAL - curve['topix_matched_pnl_to_date']
    curve['account'] = name
    periods = [(1, len(dates) - 1, '通期')]
    for width in (4, 7):
        labels = pd.Series(dates[1:]).str[:width]
        periods += [(part.index[0] + 1, part.index[-1] + 1, label) for label, part in labels.groupby(labels)]
    rows = [{'account': name, 'members': len(members), **segment(curve, a, b, fills, ends, members, label)}
            for a, b, label in periods]
    overall, annual = rows[0], rows[1:3]
    for item, year in zip(annual, YEARS):
        for col, suffix in (('pnl_yen', 'pnl'), ('topix_matched_yen', 'topix'), ('topix_matched_excess_yen', 'excess')):
            np.testing.assert_allclose(item[col], raw[f'{year}_{suffix}'], rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose([overall['max_dd_pct'], overall['pnl_yen'], overall['topix_matched_yen']],
                               [raw['max_dd_pct'], raw['total_pnl'], raw['total_topix']], rtol=1e-12, atol=1e-6)
    conc, groups = concentration(holdings, name)
    collisions = original.load(directory / 'order-overlaps.json')
    overall.update(conc, open_at_end=len(pending), unresolved_events=raw['unresolved_valuation']['event_count'],
                   reserved_slot_conflicts=sum(int(r['count']) for r in collisions if r['reason'] == 'same_morning'),
                   already_held_conflicts=sum(int(r['count']) for r in collisions if r['reason'] == 'held'),
                   positive_and_excess_years=sum(r['pnl_yen'] > 0 and r['topix_matched_excess_yen'] > 0 for r in annual),
                   mixed_months=sum(r['offset_yen'] > 0 for r in rows[3:]),
                   mixed_profit_months=sum(r['offset_yen'] > 0 and r['pnl_yen'] >= 0 for r in rows[3:]))
    return rows, curve.reset_index(), groups


def main():
    protocol = original.load(FIXED)
    topix = pd.read_csv(original.TOPIX, dtype={'date': str})
    topix = topix[topix['date'].between(*protocol['period'])].set_index('date')
    totals, annual, monthly, curves, exposure = [], [], [], [], []
    for row in protocol['configurations']:
        periods, curve, groups = portfolio(protocol, row, topix)
        totals.append(periods[0])
        annual.extend(periods[1:3])
        monthly.extend(periods[3:])
        curves.append(curve)
        exposure.extend(groups)
    totals = pd.DataFrame(totals)
    singles = totals[totals['members'].eq(1)].set_index('account')
    leader = singles['pnl_yen'].idxmax()
    reference = []
    for r in totals.to_dict('records'):
        members = r['account'].split('+')
        b = singles.loc[members, 'pnl_yen'].idxmax()
        s, overall = singles.loc[b], singles.loc[leader]
        compare = {'account': r['account'], 'best_member_single': b, 'best_overall_single': leader,
                   'member_profit_retained_pct': 100 * r['pnl_yen'] / s['pnl_yen'],
                   'best_overall_profit_retained_pct': 100 * r['pnl_yen'] / overall['pnl_yen'],
                   'member_dd_improvement_pp': r['max_dd_pct'] - s['max_dd_pct'],
                   'member_longest_recovery_days_saved': s['longest_recovery_days'] - r['longest_recovery_days'],
                   'member_stock_concentration_change_pp': r['mean_largest_code_pct'] - s['mean_largest_code_pct'],
                   'member_sector_concentration_change_pp': r['mean_largest_sector_pct'] - s['mean_largest_sector_pct']}
        shielded = (r['open_at_end'] == r['unresolved_events'] == 0 and r['positive_and_excess_years'] == 2
                    and r['longest_recovered'] and compare['member_dd_improvement_pp'] > 1e-7
                    and compare['member_longest_recovery_days_saved'] > 0)
        compare['candidate'] = len(members) > 1 and shielded
        reference.append(compare)
    totals = totals.merge(pd.DataFrame(reference), on='account', validate='one_to_one')
    monthly = pd.DataFrame(monthly)
    for filename, frame in (
        ('comparison.csv', totals), ('annual.csv', pd.DataFrame(annual)), ('monthly.csv', monthly),
        ('offset-months.csv', monthly.loc[monthly['offset_yen'].gt(0)]),
        ('daily-balances.csv', pd.concat(curves, ignore_index=True)), ('concentration.csv', pd.DataFrame(exposure)),
    ):
        frame.to_csv(OUT / filename, encoding='utf-8-sig', index=False)
    print(f'Reconciled {len(totals)} accounts, {len(annual)} annual rows and {len(monthly)} monthly rows.')


if __name__ == '__main__':
    main()
