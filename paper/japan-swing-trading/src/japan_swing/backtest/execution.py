"""Prior-close orders, restricted corporate entitlements and explicit valuation uncertainty."""
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from math import floor, isfinite, sqrt
from time import perf_counter

from .corporate import CorporateBook
from .engine import Config, positive
from .settlement import asset_components, receipt_terms


@dataclass(frozen=True)
class ExecutionConfig(Config):
    model: str = 'prior-close-v1'
    min_prior_close: float = 100
    min_daily_value: float = 10_000_000
    min_average_value: float = 10_000_000
    min_average_volume: float = 0
    buy_limit_buffer: float = .03
    impact_bps_at_one_percent: float = 10
    unknown_lot_policy: str = 'exclude'
    unresolved_policy: str = 'freeze'
    price_limit_guard: bool = True
    receipt_policy: str = 'verified_only'

    def __post_init__(self):
        # Config's validator expects only numeric stage-2 fields.
        from dataclasses import fields
        Config(**{f.name: getattr(self, f.name) for f in fields(Config)})
        if self.lot != 100 or self.min_entry_price != 0:
            raise ValueError('Stage 3 uses the lot ledger and min_prior_close, not legacy lot/min_entry_price overrides')
        if self.model != 'prior-close-v1' or self.unknown_lot_policy not in ('assume100', 'exclude'):
            raise ValueError('Invalid execution/lot model')
        if self.unresolved_policy not in ('freeze', 'error', 'stress_zero') or self.write_off_unresolved:
            raise ValueError('Stage 3 requires an explicit unresolved_policy; legacy writeoff flag is forbidden')
        if any(not isfinite(v) or v < 0 for v in (self.min_prior_close, self.min_daily_value,
                self.min_average_value, self.min_average_volume, self.impact_bps_at_one_percent)):
            raise ValueError('Invalid execution threshold')
        if not 0 <= self.buy_limit_buffer <= 1:
            raise ValueError('Invalid price buffer')
        if self.receipt_policy not in ('verified_only', 'announced_bank_transfer'):
            raise ValueError('Invalid receipt evidence policy')


# Standard TSE daily limits. This is only a prior-reference/open-price queue-risk proxy;
# special base prices and multi-day expanded limits need additional official observations.
def limit_width(price):
    table = [(100,30),(200,50),(500,80),(700,100),(1000,150),(1500,300),(2000,400),
             (3000,500),(5000,700),(7000,1000),(10000,1500),(15000,3000),(20000,4000),
             (30000,5000),(50000,7000),(70000,10000),(100000,15000),(150000,30000),
             (200000,40000),(300000,50000),(500000,70000),(700000,100000),
             (1000000,150000),(1500000,300000),(2000000,400000),(3000000,500000),
             (5000000,700000),(7000000,1000000),(10000000,1500000),(15000000,3000000),
             (20000000,4000000),(30000000,5000000),(50000000,7000000)]
    return next((width for upper,width in table if price < upper), 10000000)


def simulate_execution(prepared, cfg, strategy='S1', book=None, research=None, stop_loss=None):
    if stop_loss is not None and stop_loss not in (.05, .10):
        raise ValueError('Only preregistered close-based stops 5% and 10% are supported')
    started = perf_counter()
    book = book or CorporateBook()
    if research:
        research.validate_book(book)
    cash, positions, claims, pending = cfg.capital, {}, [], []
    curve, trades, orders, events, resolved, dividends = [], [], [], [], [], []
    counts = Counter()
    seen_events = set()
    sequence = 0
    dividend_income = 0.0
    settlement_log = []
    previous = None
    stop_events = []
    fee = cfg.fee_bps / 10000

    def exposure():
        return sum(p['shares'] * p['mark'] for p in positions.values())

    def claim_value():
        return sum(c.get('amount', 0) for c in claims)

    def unresolved(p, when, reason):
        key = (p['id'], reason)
        if key in seen_events:
            return
        seen_events.add(key)
        events.append({'position_id':p['id'], 'code':p['code'], 'date':when, 'reason':reason,
                       'shares':p['shares'], 'prior_mark_value':p['shares']*p['mark'],
                       'cost_basis':p['cost'], 'status':'unresolved_no_assumed_settlement'})
        if cfg.unresolved_policy == 'error':
            raise ValueError('Unresolved corporate event prevents strict valuation')
        if cfg.unresolved_policy == 'stress_zero':
            sell(p, p['shares'], 0, when, 'performance_only_zero', session)
        else:
            p['restricted'] = True

    def sell(p, qty, price, when, reason, session):
        nonlocal cash
        cost = p['cost'] * qty / p['shares']
        proceeds = qty * price * (1-fee)
        cash += proceeds
        trades.append({'position_id':p['id'], 'code':p['code'], 'entry_date':p['entry_date'],
                       'entry_price':p['entry_price'], 'exit_date':when, 'shares':qty,
                       'exit_price':price, 'cost':cost, 'proceeds':proceeds, 'pnl':proceeds-cost,
                       'holding_sessions':session-p['entry_session'], 'exit_reason':reason})
        p['shares'] -= qty
        p['cost'] -= cost
        if p['shares'] < 1e-8:
            del positions[p['id']]

    def liquidity(day_bars, code, factor=1):
        r = day_bars.get(code) if day_bars else None
        x = day_bars.execution(code) if r else None
        if not r or not positive(r[6]) or not x or not positive(x['average_volume']) or not positive(x['value']):
            return None
        return {'volume':min(r[6], x['average_volume'])/factor,
                'value':min(x['value'], x['average_value']), 'reference':r[5]*factor}

    def fill_price(side, op, reference, qty, volume):
        width = limit_width(reference)
        if cfg.price_limit_guard and ((side=='buy' and op >= reference+width-1e-9)
                or (side=='sell' and op <= reference-width+1e-9)):
            return None, 'daily_limit_queue_proxy'
        impact = cfg.impact_bps_at_one_percent * sqrt((qty/volume)/.01)
        slip = (cfg.slippage_bps + impact)/10000
        if slip >= 1:
            return None, 'impact_out_of_model_range'
        return op*(1+slip if side=='buy' else 1-slip), None

    for number, (when_date, bars) in enumerate(prepared.days(strategy)):
        when, session = str(when_date), bars.session
        if research:
            research.entitle(when, positions, claims, dividends)
        # Entitlements use holdings before ex-date actions. Unknown future amounts are not valued yet.
        for d in book.dividends:
            if d['ex_date'] == when:
                qty = sum(p['shares'] for p in positions.values() if p['code']==d['code'] and not p.get('event'))
                if qty:
                    claim = {'kind':'dividend', 'code':d['code'], 'shares':qty, 'terms':d, 'recognized':False}
                    claims.append(claim)
                    dividends.append({'code':d['code'], 'ex_date':when, 'entitled_shares':qty,
                                      'source_url':d['source_url']})
        for c in list(claims):
            if c.get('research_dividend') or c['kind'] == 'cash_entitlement':
                continue  # Stage 4 receipts become available at the close, never before that day's open.
            if c['kind']=='dividend' and not c['recognized'] and c['terms']['amount_known_at'] <= when:
                c['amount'] = c['shares']*c['terms']['cash_per_share']
                c['recognized'] = True
                dividend_income += c['amount']
            payment = c.get('payment_date') or c.get('terms',{}).get('payment_date')
            if payment and payment <= when and 'amount' in c:
                cash += c['amount']
                claims.remove(c)
        for p in list(positions.values()):
            converted_today = False
            if p.get('successor_unresolved'):
                continue  # A prior missing/rights event cannot be unlocked by an old delivery date.
            r = bars.get(p['code'])
            missing = r is None or r[3] != p['episode']
            if missing and not p.get('event') and not p.get('restricted'):
                action = book.actions.get((p['code'], when))
                if research:
                    action = research.action(p, when, action)
                if action is None:
                    unresolved(p, when, 'missing_membership')
                    continue
                p['event'] = action
                p['restricted'] = True
            action = p.get('event')
            if action and action['kind'] in ('cash_entitlement', 'research_cash_entitlement'):
                if cfg.unresolved_policy == 'error' and action['status'] != 'verified':
                    raise ValueError('Unresolved corporate event prevents strict valuation')
                if not p.get('entitlement_logged'):
                    p['entitlement_logged'] = True
                    events.append({'position_id':p['id'], 'code':p['code'], 'date':when,
                        'reason':'cash_receipt_conditions_unverified', 'shares':p['shares'],
                        'cost_basis':p['cost'], 'prior_mark_value':p['shares']*p['mark'],
                        'status':'pending_consideration_or_receipt'})
                # No future amount enters equity, order sizing or free cash before publication.
                if when < max(action['effective_date'], action['amount_known_at'], action['event_known_at']):
                    continue
                if (action['consideration_basis'] == 'consolidation_fraction'
                        and p['shares'] >= action['consolidation_denominator']):
                    # Such a holder retains whole private shares; do not cash out the entire holding.
                    for e in events:
                        if e['position_id'] == p['id']:
                            e['status'] = 'unresolved_whole_private_share_entitlement'
                    continue
                amount = p['shares']*action['cash_per_share']
                payment, basis = (research.receipt(action) if research else receipt_terms(action, cfg.receipt_policy))
                claims.append({'kind':'cash_entitlement', 'code':p['code'], 'position_id':p['id'],
                    'amount':amount, 'cost_basis':p['cost'], 'shares':p['shares'],
                    'payment_date':payment, 'receipt_basis':basis, 'slot_reserved':True, 'terms':action})
                trades.append({'position_id':p['id'], 'code':p['code'], 'entry_date':p['entry_date'],
                    'entry_price':p['entry_price'], 'exit_date':when, 'shares':p['shares'],
                    'cost':p['cost'], 'exit_price':action['cash_per_share'], 'proceeds':amount,
                    'pnl':amount-p['cost'], 'holding_sessions':session-p['entry_session'],
                    'exit_reason':'verified_consideration_receivable_not_cash'})
                settlement_log.append({'transition':'receivable_recognized', 'position_id':p['id'],
                    'code':p['code'], 'date':when, 'amount':amount, 'cost_basis':p['cost'],
                    'effective_date':action['effective_date'], 'amount_known_at':action['amount_known_at'],
                    'source_url':action['source_url'], 'receipt_basis':basis})
                if research:
                    research.recognition(settlement_log[-1], action, p)
                    trades[-1]['amount_evidence'] = settlement_log[-1]['amount_evidence']
                    trades[-1]['receipt_evidence'] = settlement_log[-1]['receipt_evidence']
                    if action.get('research_amount'):
                        trades[-1]['exit_reason'] = 'research_assumed_consideration_receivable_not_cash'
                del positions[p['id']]
                continue
            if action and action['kind']=='cash':
                if when < action['effective_date']:
                    continue
                event = book.cash(action)
                amount = p['shares']*event.cash_per_share
                # Keep cash unavailable until the verified payment day, including same-day payments.
                proceeds = amount
                trades.append({'position_id':p['id'],'code':p['code'],'entry_date':p['entry_date'],
                    'entry_price':p['entry_price'],'exit_date':when,'shares':p['shares'],'cost':p['cost'],
                    'exit_price':event.cash_per_share,'proceeds':proceeds,'pnl':proceeds-p['cost'],
                    'holding_sessions':session-p['entry_session'],'exit_reason':'verified_cash'})
                if event.payment_date <= when:
                    cash += amount
                else:
                    claims.append({'kind':'cash','code':p['code'],'amount':amount,'payment_date':event.payment_date})
                resolved.append({'code':p['code'],'date':when,'amount':amount,'event':action})
                del positions[p['id']]
                continue
            if action and not p.get('converted') and when >= action['effective_date']:
                old_code, old_shares = p['code'], p['shares']
                p['shares'] = float(Decimal(str(old_shares))*Decimal(str(action['ratio'])))
                if stop_loss is not None:
                    p['stop_basis'] /= action['ratio']
                p['mark'] /= action['ratio']
                p['code'] = action['successor_code']
                p['converted'] = when
                converted_today = True
                r = bars.get(p['code'])
                p['episode'] = r[3] if r else None
                resolved.append({'position_id':p['id'],'date':when,'kind':'verified_exchange_terms',
                    'old_code':old_code,'new_code':p['code'],'old_shares':old_shares,'new_shares':p['shares'],
                    'cost_basis':p['cost'],'source_url':action['source_url']})
                if not action.get('delivery_date') or not action.get('tradable_date'):
                    unresolved(p, when, 'exchange_delivery_or_tradability_unverified')
                    if p['id'] not in positions:
                        continue
            if action:
                if p.get('converted'):
                    if r is None or (p['episode'] is not None and r[3] != p['episode']):
                        unresolved(p, when, 'successor_missing_membership')
                        if p['id'] in positions:
                            p['successor_unresolved'] = True
                        continue
                    elif p['episode'] is None:
                        p['episode'] = r[3]
                    if action.get('delivery_date') and action.get('tradable_date') and when >= max(action['delivery_date'],action['tradable_date']):
                        p['restricted'] = False
                        # The delivered successor is now an ordinary holding. Retaining the
                        # predecessor event would suppress its dividends and later actions.
                        del p['event']
                        del p['converted']
                        action = None
                else:
                    continue
            if p.get('restricted') and not p.get('converted'):
                continue
            if r and not converted_today and r[7] != 1:
                if r[8]=='3':
                    unresolved(p,when,'rights_consideration_unverified')
                    if p['id'] in positions and p.get('converted'):
                        p['successor_unresolved'] = True
                    continue
                p['shares'] /= r[7]
                if stop_loss is not None:
                    p['stop_basis'] *= r[7]
                if abs(p['shares']-round(p['shares'])) < 1e-7:
                    p['shares'] = round(p['shares'])
                p['mark'] *= r[7]
                resolved.append({'position_id':p['id'],'date':when,'kind':'price_factor_quantity_conversion',
                                 'factor':r[7],'shares_after':p['shares'],'basis':'J-Quants factor; non-rights assumption'})
            if p['id'] not in positions:
                continue
            # Odd/fractional shares stay on the balance sheet; ordinary exchange sale cannot dispose of them.
            lot, basis = book.lot(p['code'],when,str(previous.date) if previous else when,cfg.unknown_lot_policy)
            p['odd_shares'] = p['shares'] % lot if lot else p['shares']
            if lot and p['odd_shares'] > 1e-7:
                unresolved(p,when,'odd_or_fractional_shares_no_disposal_terms')
                if p['id'] not in positions:
                    continue
                # Whole lots may still be sold when delivery and ordinary tradability are verified.
                p['restricted'] = bool(action and (not action.get('delivery_date') or not action.get('tradable_date') or when < action['tradable_date']))
        # Pending orders were fixed at the previous close. Failed orders do not replenish the candidate list.
        for order in pending:
            r = bars.get(order['code'])
            log = {**order,'execution_date':when,'state':'unfilled'}
            reason = None
            p = positions.get(order.get('position_id')) if order['side']=='sell' else None
            if order['side']=='sell' and (p is None or p.get('restricted') or p['code'] != order['code']):
                reason = 'position_restricted_or_converted'
            elif not r or r[3] != order['episode'] or not positive(r[4]):
                reason = 'no_observed_open_or_membership'
            elif r[7] != 1 or r[8]=='3':
                # Cancel a pre-action order; submit a fresh quantity on the new share basis next close.
                reason = 'corporate_action_order_cancel'
            else:
                qty = order['shares']
                price, reason = fill_price(order['side'],r[4],order['reference'],qty,order['liquidity_volume'])
                if not reason and order['side']=='buy' and price > order['limit_price']+1e-9:
                    reason = 'buy_limit_exceeded'
                if not reason and order['side']=='buy':
                    cost = qty*price*(1+fee)
                    if cost > order['reserved_cash']+1e-7 or cost > cash+1e-7:
                        raise ValueError('Precommitted cash reservation violated')
                    cash -= cost
                    sequence += 1
                    positions[sequence]={'id':sequence,'code':order['code'],'episode':order['episode'],
                        'entry_date':when,'entry_session':session,'entry_price':price,'shares':qty,'cost':cost,
                        'mark':r[4], 'lot_basis':order['lot_basis']}
                    if stop_loss is not None:
                        positions[sequence]['stop_basis'] = price
                elif not reason:
                    sell(p,qty,price,when,order.get('exit_reason','ordinary_open'),session)
                if not reason:
                    counts[order['side']+'_fills'] += 1
                    log.update(state='filled',price=price)
            if reason:
                counts['unfilled_'+order['side']] += 1
                counts[reason] += 1
                log['reason'] = reason
            orders.append(log)
        for p in positions.values():
            r = bars.get(p['code'])
            if (r and r[3]==p['episode'] and positive(r[5])
                    and not p.get('successor_unresolved')
                    and (not p.get('restricted') or p.get('converted'))):
                p['mark'] = r[5]
        for c in list(claims):
            if c['kind'] != 'cash_entitlement' or not c['payment_date'] or when < c['payment_date']:
                continue
            cash += c['amount']
            claims.remove(c)
            settlement_log.append({'transition':'cash_available_at_close', 'code':c['code'],
                'position_id':c['position_id'], 'date':when, 'amount':c['amount'],
                'receipt_basis':c['receipt_basis'], 'source_url':c['terms'].get('payment_source_url') or c['terms'].get('receipt_source_url')})
            for e in events:
                if e['position_id'] == c['position_id'] and e['reason'] == 'cash_receipt_conditions_unverified':
                    e['status'] = ('resolved' if c['receipt_basis'] == 'verified_receipt' else
                        'research_assumption_completed' if research else 'modeled_receipt_not_verified')
            resolved.append({'code':c['code'], 'date':when, 'amount':c['amount'], 'kind':c['receipt_basis']})
        if research:
            added_cash, income = research.close(when, positions, claims, events, settlement_log)
            cash += added_cash
            dividend_income += income
        invested = exposure()
        uncertain = sum((p['shares'] if p.get('restricted') else p.get('odd_shares', 0))*p['mark']
                        for p in positions.values())
        equity = cash+invested+claim_value()
        occupied = len(positions)+sum(c.get('slot_reserved', False) for c in claims)
        if cash < -1e-6 or occupied>cfg.max_positions:
            raise ValueError('Cash/position invariant violated')
        curve.append({'date':when,'equity':equity,'cash':cash,'invested':invested,
                      'receivables':claim_value(),'restricted_reference_value':uncertain,
                      'asset_components':asset_components(cash, positions, claims)})
        if research:
            research.mark_curve(curve[-1], positions, claims)
        pending = []
        if stop_loss is not None:
            for p in positions.values():
                r = bars.get(p['code'])
                if (not p.get('restricted') and not p.get('stop_triggered') and r
                        and r[3] == p['episode'] and positive(r[5])
                        and r[5] <= p['stop_basis']*(1-stop_loss)+1e-9):
                    p['stop_triggered'] = when  # Latched: partial/unfilled exits keep their stop instruction.
                    stop_events.append({'position_id':p['id'],'code':p['code'],'date':when,
                        'close':r[5],'split_adjusted_entry_price':p['stop_basis'],
                        'threshold':stop_loss,'shares_at_trigger':p['shares']})
        next_day = prepared.meta['days'][number+1][0] if number+1<len(prepared.meta['days']) else None
        if next_day:
            for p in positions.values():
                if p.get('restricted') or (not p.get('stop_triggered') and session+1-p['entry_session'] < cfg.hold_days):
                    continue
                lot,basis = book.lot(p['code'],next_day,when,cfg.unknown_lot_policy)
                liq = liquidity(bars,p['code'])
                if not lot or not liq:
                    counts['exit_no_prior_liquidity_or_lot'] += 1
                    continue
                qty = lot*floor(min(p['shares'], liq['volume']*cfg.participation,
                                  liq['value']*cfg.participation/liq['reference'])/lot)
                if qty<=0:
                    counts['exit_quantity_below_lot'] += 1
                    continue
                pending.append({'side':'sell','code':p['code'],'position_id':p['id'],'episode':p['episode'],
                    'shares':qty,'reference':liq['reference'],'liquidity_volume':liq['volume'],
                    'decision_date':when,'lot':lot,'lot_basis':basis})
                if p.get('stop_triggered'):
                    pending[-1]['exit_reason'] = 'close_stop_next_open'
            available = cash
            slots = cfg.max_positions-occupied  # No anticipation of tomorrow's sale proceeds or slots.
            budget = (research.budget(cash, positions) if research else equity)/cfg.max_positions
            held = {p['code'] for p in positions.values()}
            for rank,code,episode,volume in bars.signals:
                if code in held:
                    continue
                r,x = bars.get(code),bars.execution(code)
                reasons=[]
                if not r[9] or x['product']!=11:
                    reasons.append('historical_universe')
                if r[5] < cfg.min_prior_close:
                    reasons.append('minimum_prior_close')
                for name,threshold,key in [('value',cfg.min_daily_value,'daily_value'),
                        ('average_value',cfg.min_average_value,'average_value'),
                        ('average_volume',cfg.min_average_volume,'average_volume')]:
                    if not positive(x[name]) or x[name]<threshold:
                        reasons.append(key)
                if reasons:
                    counts['liquidity_excluded'] += 1
                    for reason in reasons:
                        counts['excluded_'+reason] += 1
                    continue
                lot,basis = book.lot(code,next_day,when,cfg.unknown_lot_policy)
                if not lot:
                    counts['unknown_lot_excluded'] += 1
                    continue
                if slots<=0:
                    counts['no_slot_at_decision'] += 1
                    continue
                liq = liquidity(bars,code)
                if not liq:
                    counts['liquidity_excluded'] += 1
                    continue
                limit = r[5]*(1+cfg.buy_limit_buffer)
                qty = lot*floor(min(budget/(limit*(1+fee)),available/(limit*(1+fee)),
                    liq['volume']*cfg.participation,liq['value']*cfg.participation/limit)/lot)
                if qty<=0:
                    counts['quantity_or_cash_below_lot'] += 1
                    continue
                reserved = qty*limit*(1+fee)
                available -= reserved
                slots -= 1
                held.add(code)
                counts['lot_'+basis] += 1
                pending.append({'side':'buy','code':code,'episode':episode,'shares':qty,'limit_price':limit,
                    'reserved_cash':reserved,'reference':r[5],'liquidity_volume':liq['volume'],
                    'decision_date':when,'lot':lot,'lot_basis':basis,'rank':rank,'market':x['market'],
                    'product':x['product'],'prior_volume':volume,'prior_value':x['value'],
                    'average_volume':x['average_volume'],'average_value':x['average_value']})
            curve[-1]['reserved_cash'] = cash-available
        previous = bars
    if not curve:
        raise ValueError('Empty market period')
    peak, dd, annual = cfg.capital,0,cfg.capital
    years={}
    for point in curve:
        peak=max(peak,point['equity'])
        point['drawdown']=point['equity']/peak-1
        dd=min(dd,point['drawdown'])
        years[point['date'][:4]]=point['equity']
    yearly={}
    for year,value in years.items():
        yearly[year]=value/annual-1 if annual else None
        annual=value
    # Compare complete position lifecycles, not partial-fill legs, with the stage-2 trade definition.
    grouped = {}
    for trade in trades:
        item = grouped.setdefault(trade['position_id'], {'position_id':trade['position_id'],
            'entry_date':trade['entry_date'],'exit_date':trade['exit_date'],'pnl':0.0,'fill_legs':0})
        item['pnl'] += trade['pnl']
        item['fill_legs'] += 1
        item['exit_date'] = trade['exit_date']
    pending_ids = {c['position_id'] for c in claims if c.get('slot_reserved')}
    closed = [v for k,v in grouped.items() if k not in positions and k not in pending_ids]
    closed_pnl = sum(t['pnl'] for t in closed)
    wins=sum(max(0,t['pnl']) for t in closed)
    losses=-sum(min(0,t['pnl']) for t in closed)
    days=(date.fromisoformat(curve[-1]['date'])-date.fromisoformat(curve[0]['date'])).days
    realized=sum(t['pnl'] for t in trades)
    unrealized=sum(p['shares']*p['mark']-p['cost'] for p in positions.values())
    residual=curve[-1]['equity']-cfg.capital-realized-unrealized-dividend_income
    if abs(residual)>max(1e-6,abs(curve[-1]['equity'])*1e-10):
        raise ValueError('Independent cash/claims/positions PnL reconciliation failed')
    event_history = events
    events = [e for e in events if e['status'] != 'resolved' and
              not (research and e['status'] == 'research_assumption_completed')]
    metrics={'final_equity':curve[-1]['equity'],'total_return':curve[-1]['equity']/cfg.capital-1,
        'cagr':(curve[-1]['equity']/cfg.capital)**(365.25/days)-1 if days else None,'max_drawdown':dd,
        'profit_factor':wins/losses if losses else None,'trade_count':len(closed),
        'execution_exit_legs':len(trades),
        'win_rate':sum(t['pnl']>0 for t in closed)/len(closed) if closed else None,
        'mean_pnl':closed_pnl/len(closed) if closed else None,
        'utilization':sum(p['invested']/p['equity'] if p['equity'] else 0 for p in curve)/len(curve),
        'yearly_returns':yearly,'unfilled_orders':counts['unfilled_buy']+counts['unfilled_sell'],
        'liquidity_excluded':counts['liquidity_excluded'],'unresolved_event_count':len(events)}
    result={'rows':prepared.meta['rows'],'metrics':metrics,'formal_metrics':None,
        'valuation_basis':'NON-FORMAL: prior-close daily-open estimate; restricted assets use reference marks',
        'valuation_complete':not events and not any(c.get('recognized') is False for c in claims),
        'formal_evaluation_allowed':False, 'dividend_coverage_verified':False,
        'uncovered_dividend_entitlement_count':None,
        'limitations':['Daily O is not verified opening-auction liquidity','Dividends cover only supplied verified ledger',
                       'Historical lots before 2018-10-01 require individual evidence',
                       'Price limits are a reference-price proxy; tick sizes and expanded limits not reconstructed',
                       'Price-factor action type not independently complete'],
        'curve':curve,'trades':trades,'closed_trades':closed,'orders':orders,'open_positions':list(positions.values()),
        'asset_components':curve[-1]['asset_components'], 'corporate_event_history':event_history,
        'settlement_log':settlement_log, 'receipt_policy':cfg.receipt_policy,
        'unresolved_valuation':{'event_count':len(events),
            'unconfirmed_consideration_reference':curve[-1]['asset_components']['unpriced_restricted_assets_reference'],
            'exchange_delivery_pending_reference':curve[-1]['asset_components']['exchange_delivery_pending_reference'],
            'unconfirmed_receipt_known_amount':sum(c['amount'] for c in claims
                if c['kind']=='cash_entitlement' and c['terms']['status']!='verified'),
            'unconfirmed_dividend_amount':None},
        'formal_evaluation_reasons':['Unverified corporate consideration/receipt where listed',
            'Dividend coverage incomplete', 'Daily-bar execution and historical lot limitations'] + (
            ['Public bank-transfer timing is a model, not individual account receipt evidence']
            if cfg.receipt_policy != 'verified_only' else []),
        'receivables':claims,'unresolved_events':events,'settled_events':resolved,'dividend_entitlements':dividends,
        'execution_audit':dict(counts),'accounting_audit':{'realized_pnl':realized,'unrealized_pnl':unrealized,
            'recognized_dividend_income':dividend_income,'closed_position_pnl':closed_pnl,'reconciliation_error':residual,
            'minimum_cash':min(p['cash'] for p in curve)},
        'provisional_impact':{'policy':cfg.unresolved_policy,'unresolved_count':len(events),
            'restricted_reference_value':curve[-1]['restricted_reference_value'],
            'basis':'Reference marks are not liquidation proceeds, performance or a portfolio bound'}}
    if research:
        research.finish(result, prepared)
    if stop_loss is not None:
        result['stop_policy'] = {'loss_fraction':stop_loss,'trigger':'close <= split-adjusted entry fill*(1-loss)',
            'execution':'next open subject to existing constraints; latched until disposed',
            'priority':'stop before holding-period expiry on the same close'}
        result['stop_events'] = stop_events
    return result, {'condition_simulation':perf_counter()-started}
