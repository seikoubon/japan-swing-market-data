"""Daily event simulation; all order decisions use information available by prior close."""
from collections import deque
from dataclasses import asdict, dataclass
from datetime import date
from itertools import groupby
from math import floor, isfinite
from time import perf_counter

VERSION = 'stage2-v1'


@dataclass(frozen=True)
class Config:
    window: int = 25
    threshold: float = -0.10
    hold_days: int = 10
    capital: float = 5_000_000
    max_positions: int = 10
    lot: int = 100
    fee_bps: float = 5
    slippage_bps: float = 10
    participation: float = 0.01
    write_off_unresolved: bool = False
    min_entry_price: float = 0.0

    def __post_init__(self):
        if any(not isfinite(v) for v in asdict(self).values()):
            raise ValueError('Parameters must be finite')
        if any(type(v) is not int or v < 1 for v in
               (self.window, self.hold_days, self.max_positions, self.lot)):
            raise ValueError('Window, holding period, slots and lot must be positive integers')
        if self.min_entry_price < 0:
            raise ValueError('Minimum entry price cannot be negative')
        if self.capital <= 0 or not -1 < self.threshold < 0 or not 0 < self.participation <= 1:
            raise ValueError('Invalid capital, threshold or participation')
        if not 0 <= self.fee_bps < 10000 or not 0 <= self.slippage_bps < 10000:
            raise ValueError('Invalid costs')


def positive(x):
    return x is not None and isfinite(x) and x > 0


def simulate(rows, cfg=Config(), *, prepared=None, strategy='S1', settlements=None):
    """Rows ordered by session, code: (date, session, code, episode, O,C,Vo,factor,ExRT,eligible).

    An absent held security is a hard error: no invented delisting proceeds.
    Missing opens defer exits but cancel entries. Null closes mark at prior close.
    """
    cash, positions, histories, pending = cfg.capital, {}, {}, []
    trades, curve = [], []
    count = 0
    signal_seconds = portfolio_seconds = 0.0
    previous_session = None
    rejected = 0
    unresolved = []
    receivables = []
    settled_events = []

    def write_off(code, p, day, session, reason):
        unresolved.append({'date': str(day), 'code': code, 'reason': reason,
                           'prior_mark_value': p['shares'] * p['mark'], 'shares': p['shares'],
                           'cost_basis': p['cost'], 'classification':
                           'unclassified_membership_disappearance' if reason == 'missing_membership_zero_recovery'
                           else reason, 'classification_basis': 'observed input only; no corporate-event master'})
        trades.append({**p, 'code': code, 'exit_date': str(day), 'exit_price': 0,
                       'proceeds': 0, 'pnl': -p['cost'], 'exit_reason': reason,
                       'holding_sessions': session - p['entry_session']})
        del positions[code]

    days = (prepared.days(strategy) if prepared is not None else
            ((day, list(stream)) for day, stream in groupby(rows, key=lambda r: r[0])))
    for day, bars in days:
        t = perf_counter()
        count += len(bars)
        by_code = bars if prepared is not None else {r[2]: r for r in bars}
        if len(by_code) != len(bars):
            raise ValueError('Duplicate date/code')
        session = bars.session if prepared is not None else bars[0][1]
        if previous_session is not None and session != previous_session + 1:
            raise ValueError('Missing market session')
        previous_session = session
        for claim in list(receivables):
            if claim['payment_date'] <= str(day):
                cash += claim['amount']
                receivables.remove(claim)
        for code, p in list(positions.items()):
            r = by_code.get(code)
            if r is None or r[3] != p['episode']:
                event = settlements.missing(code, day) if settlements else None
                if event is not None:
                    amount = p['shares'] * event.cash_per_share
                    claim = {'code': code, 'amount': amount, 'payment_date': event.payment_date,
                             'source_url': event.source_url}
                    if event.payment_date == str(day):
                        cash += amount
                    else:
                        receivables.append(claim)
                    settled_events.append({**claim, 'date': str(day), 'shares': p['shares']})
                    trades.append({**p, 'code': code, 'exit_date': str(day),
                                   'exit_price': event.cash_per_share, 'proceeds': amount,
                                   'pnl': amount - p['cost'], 'exit_reason': 'verified_cash_settlement',
                                   'holding_sessions': session - p['entry_session']})
                    del positions[code]
                    continue
                if not cfg.write_off_unresolved:
                    raise ValueError(f'Unresolved delisting/missing held security: {day} {code}')
                write_off(code, p, day, session, 'missing_membership_zero_recovery')
        action_rows = (list(by_code[code] for code in sorted(positions)) if prepared is not None else bars)
        for r in action_rows:
            _, _, code, _, op, close, volume, factor, rights, _ = r
            if not positive(factor):
                raise ValueError(f'Missing/invalid corporate action factor: {day} {code}')
            for value in (op, close, volume):
                if value is not None and (not isfinite(value) or value < 0):
                    raise ValueError('Nonfinite or negative market value')
            if code in positions and factor != 1:
                if rights == '3':
                    if not cfg.write_off_unresolved:
                        raise ValueError('Rights issue during holding requires explicit cashflow model')
                    write_off(code, positions[code], day, session, 'rights_zero_recovery')
                    continue
                p = positions[code]
                shares = p['shares'] / factor
                if abs(shares - round(shares)) > 1e-7:
                    if not cfg.write_off_unresolved:
                        raise ValueError('Fractional corporate-action shares require cash-in-lieu data')
                    write_off(code, p, day, session, 'fractional_action_zero_recovery')
                    continue
                p['shares'] = round(shares)
                p['mark'] *= factor
        fee, slip = cfg.fee_bps / 10000, cfg.slippage_bps / 10000
        # Exit after exactly hold_days open-to-open intervals; overdue orders retry daily.
        for code, p in list(positions.items()):
            op = by_code[code][4]
            if session - p['entry_session'] >= cfg.hold_days and positive(op):
                proceeds = p['shares'] * op * (1 - slip) * (1 - fee)
                cash += proceeds
                trades.append({**p, 'code': code, 'exit_date': str(day),
                               'exit_price': op * (1 - slip), 'proceeds': proceeds,
                               'pnl': proceeds - p['cost'],
                               'holding_sessions': session - p['entry_session']})
                del positions[code]
        budget = (cash + sum(p['shares'] * p['mark'] for p in positions.values())
                  + sum(c['amount'] for c in receivables)) / cfg.max_positions
        for deviation, code, episode, previous_volume in pending:
            if code in positions or len(positions) >= cfg.max_positions:
                continue
            r = by_code.get(code)
            if r is None or r[3] != episode or not positive(r[4]) or r[4] < cfg.min_entry_price or r[8] == '3':
                rejected += 1
                continue
            # Only prior-day volume is used; today's full-day volume is future information.
            price = r[4] * (1 + slip)
            shares = cfg.lot * floor(min(budget / (price * (1 + fee)),
                                        cash / (price * (1 + fee)),
                                        previous_volume / r[7] * cfg.participation) / cfg.lot)
            if shares <= 0:
                rejected += 1
                continue
            cost = shares * price * (1 + fee)
            cash -= cost
            positions[code] = {'entry_date': str(day), 'entry_session': session, 'episode': episode,
                               'entry_price': price, 'shares': shares, 'cost': cost, 'mark': r[4],
                               'signal_deviation': deviation}
        stale = 0
        for code, p in positions.items():
            close = by_code[code][5]
            if positive(close):
                p['mark'] = close
            else:
                stale += 1
        if cash < -1e-6 or len(positions) > cfg.max_positions:
            raise ValueError('Cash or position-count invariant violated')
        invested = sum(p['shares'] * p['mark'] for p in positions.values())
        claims = sum(c['amount'] for c in receivables)
        curve.append({'date': str(day), 'equity': cash + invested + claims, 'cash': cash,
                      'receivables': claims,
                      'invested': invested, 'stale_positions': stale})
        portfolio_seconds += perf_counter() - t
        t = perf_counter()
        if prepared is not None:
            pending = bars.signals
            continue
        pending = []
        for r in bars:
            _, _, code, episode, _, close, volume, factor, _, eligible = r
            key = (code, episode)
            last, values = histories.get(key, (-2, deque(maxlen=cfg.window)))
            if last != session - 1:
                values.clear()
            if factor != 1:
                values = deque((v * factor for v in values), maxlen=cfg.window)
            if positive(close):
                values.append(close)
            else:
                values.clear()
            histories[key] = (session, values)
            if eligible and len(values) == cfg.window and positive(volume):
                deviation = close / (sum(values) / cfg.window) - 1
                if deviation <= cfg.threshold + 1e-12:
                    pending.append((deviation, code, episode, volume))
        pending.sort()  # deepest deviation, then stable code order
        # Bound memory and prevent carrying histories through non-membership gaps.
        histories = {k: v for k, v in histories.items() if v[0] == session}
        signal_seconds += perf_counter() - t
    if not curve:
        raise ValueError('No market rows in selected period')
    t = perf_counter()
    peak, drawdown = cfg.capital, 0.0
    years, annual = {}, cfg.capital
    for point in curve:
        peak = max(peak, point['equity'])
        point['drawdown'] = point['equity'] / peak - 1
        drawdown = min(drawdown, point['drawdown'])
        years[point['date'][:4]] = point['equity']
    yearly = {}
    for year, equity in years.items():
        yearly[year] = equity / annual - 1 if annual else None
        annual = equity
    days = (date.fromisoformat(curve[-1]['date']) - date.fromisoformat(curve[0]['date'])).days
    wins = sum(max(0, t['pnl']) for t in trades)
    losses = -sum(min(0, t['pnl']) for t in trades)
    result = {'settled_events': settled_events, 'receivables': receivables, 'unresolved_events': unresolved, 'valuation_basis':
              'zero-recovery stress scenario' if cfg.write_off_unresolved else 'strict', 'rows': count, 'trades': trades, 'curve': curve, 'open_positions': positions,
              'rejected_entries': rejected, 'metrics': {
                  'final_equity': curve[-1]['equity'],
                  'total_return': curve[-1]['equity'] / cfg.capital - 1,
                  'cagr': (curve[-1]['equity'] / cfg.capital) ** (365.25 / days) - 1 if days else None,
                  'max_drawdown': drawdown, 'profit_factor': wins / losses if losses else None,
                  'trade_count': len(trades),
                  'win_rate': sum(t['pnl'] > 0 for t in trades) / len(trades) if trades else None,
                  'mean_pnl': sum(t['pnl'] for t in trades) / len(trades) if trades else None,
                  'mean_holding_sessions': sum(t['holding_sessions'] for t in trades) / len(trades)
                  if trades else None,
                  'utilization': sum(p['invested'] / p['equity'] if p['equity'] else 0 for p in curve) / len(curve),
                  'yearly_returns': yearly, 'topix_excess_return': None}}
    # Accounting attribution only: add back direct debits, without recomputing orders/reinvestment.
    cumulative = 0.0
    adjusted_peak = cfg.capital
    adjusted_dd = 0.0
    by_day = {}
    for event in unresolved:
        by_day[event['date']] = by_day.get(event['date'], 0) + event['prior_mark_value']
    for point in curve:
        cumulative += by_day.get(point['date'], 0)
        adjusted = point['equity'] + cumulative
        adjusted_peak = max(adjusted_peak, adjusted)
        adjusted_dd = min(adjusted_dd, adjusted / adjusted_peak - 1)
        point['accounting_addback_equity'] = adjusted
    result['provisional_impact'] = {
        'event_count': len(unresolved), 'direct_mark_debit_jpy': cumulative,
        'written_off_cost_basis_jpy': sum(e['cost_basis'] for e in unresolved),
        'accounting_addback_final_equity': curve[-1]['equity'] + cumulative,
        'accounting_addback_max_drawdown': adjusted_dd,
        'max_drawdown_difference': drawdown - adjusted_dd,
        'basis': 'Direct-debit attribution only; no reinvestment replay, no actual settlement values, '
                 'not a strategy return or a lower bound'}
    realized = sum(trade['pnl'] for trade in trades)
    unrealized = sum(p['shares'] * p['mark'] - p['cost'] for p in positions.values())
    residual = curve[-1]['equity'] - cfg.capital - realized - unrealized
    if abs(residual) > max(1e-6, abs(curve[-1]['equity']) * 1e-10):
        raise ValueError('Independent terminal PnL reconciliation failed')
    result['accounting_audit'] = {'minimum_cash': min(p['cash'] for p in curve),
        'realized_pnl': realized, 'unrealized_pnl': unrealized, 'reconciliation_error': residual,
        'entry_price_under_100_count': sum(t['entry_price'] < 100 for t in trades),
        'entry_price_under_10_count': sum(t['entry_price'] < 10 for t in trades),
        'normal_exit_pnl': sum(t['pnl'] for t in trades if not t.get('exit_reason')),
        'unresolved_exit_pnl': sum(t['pnl'] for t in trades if 'zero_recovery' in t.get('exit_reason',''))}
    return result, {'indicators' : signal_seconds, 'portfolio': portfolio_seconds,
                    'aggregation': perf_counter() - t}
