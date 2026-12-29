"""Apply each proposed change on the original OC, swing and IBS/NR7 engines."""

from dataclasses import dataclass
import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from equity_inputs import ROOT, ARCHIVE, LOT, SECTORS, module


@dataclass(frozen=True)
class Case:
    idea: int
    base: str
    flag: str
    action: str
    control: str = ''

    @property
    def key(self):
        suffix = f'/{self.control}' if self.control else ''
        return f'{self.idea:02}/{self.base}{suffix}'


def suite():
    yield Case(2,'IBS5','fall_jump','gate')
    yield Case(2,'IBS','fall_jump','gate','既存出口')
    yield Case(4,'S2','term','veto')
    yield Case(5,'NR7','iv_low','gate')
    yield Case(8,'IBS5','oi_high','veto')
    yield Case(8,'IBS','oi_high','veto','既存出口')
    yield Case(12,'IBS5','fall_jump','stock_sector')
    yield Case(12,'IBS','fall_jump','stock_sector','既存出口')
    yield Case(17,'S2','skew_high','half')
    yield Case(18,'S2','term','close')
    for base in ('S2','S2-10'):
        yield Case(19,base,'skew_turn','early')
        yield Case(20,base,'iv_high','sector_cap')
    for base in ('OC','S2'):
        for idea,flag,action in [
            (1,'skew_high','veto'),(3,'calm','gate'),(6,'gap_high','veto'),
            (7,'pcr_high','decliners'),(9,'skew_high','beta_low'),(10,'calm','beta_high'),
            (11,'fall_jump','industry'),(13,'call_lead','relative'),
            (14,'call_break','beta_high'),(15,'put_break','beta_cut'),(16,'sq_pin','rv')]:
            yield Case(idea,base,flag,action)
        yield Case(6,base,'iv_high','veto','ATM IV単独')
        yield Case(11,base,'all','industry','業種強さ単独')
        yield Case(14,base,'round_up','beta_high','価格節目')
        yield Case(15,base,'round_down','beta_cut','価格節目')
        yield Case(16,base,'sq_only','rv','SQ単独')


def translate(case, market, flags):
    base = case.base.replace('-10','').replace('IBS5','IBS')
    source = market.ranks[base]
    flags = np.ones(len(source),np.int8) if case.flag=='all' else flags[case.flag].to_numpy(dtype=np.int8,na_value=-1)
    output = source.copy()
    for day in range(len(source)):
        entry = day + 1
        if entry >= len(source):
            break
        picks = source[day]
        active = flags[entry]==1
        action = case.action
        if action in ('gate','decliners') and not active or action=='veto' and active:
            output[day] = picks[:0]
            continue
        if not active or not len(picks):
            continue
        if action=='decliners':
            output[day] = picks[market.scores['return1'][day,picks]<0]
        elif action=='beta_cut':
            values = market.scores['beta'][day,picks]
            known = np.flatnonzero(np.isfinite(values))
            remove = known[np.argsort(-values[known],kind='stable')[:len(known)//2]]
            keep = np.ones(len(picks),bool)
            keep[remove] = False
            output[day] = picks[keep]
        elif action in ('beta_low','beta_high','industry','stock_sector','relative','rv'):
            key = 'beta' if action.startswith('beta_') else action
            values = market.scores[key][day,picks]
            if action in ('industry','relative'):
                # Prefer the qualifying cohort, preserving original rank within each side.
                values = np.where(np.isfinite(values), -(values>0).astype(int), 0)
            if action=='beta_high':
                values = -values
            output[day] = picks[np.argsort(values,kind='stable')]
    return output, flags


@dataclass
class Account:
    nav: np.ndarray
    invested: np.ndarray
    buy: pd.DataFrame
    sell: pd.DataFrame
    capital: float
    extras: dict


COLUMNS = ['date','code','shares','gross','entry','pnl','reason']


def trades(records):
    return pd.DataFrame(records,columns=COLUMNS)


class Engines:
    def __init__(self):
        self.oc = module('option_original_oc',ROOT/'paper_runtime/open-close-exploration-20261119/run.py')
        # Import the legacy replay before the swing loader adjusts the sibling paths.
        self.legacy = module('option_original_ibs_nr7',ARCHIVE/'nr7-ibs-shared-20261118/backtest.py')
        self.swing = module('option_original_swing',ARCHIVE/'swing-transfer-20261120/full/account.py')
        self.engine, self.engine_hash = self.swing.simulator()
        self.overlay = swing_overlay(self.swing)
        self.legacy_fixed = fixed_ibs_replay(self.legacy)
        records = json.loads(LOT.read_text(encoding='utf-8-sig'))
        self.lots = self.swing.pilot.swing.CorporateBook(r for r in records if r['verified'])

    def intraday(self,m,picks,first,last):
        frame, ledger, stats = self.oc.simulate(m,'OC-05',[picks[t-1][:10] for t in range(first,last+1)],
                                               list(range(first,last+1)))
        capital = self.oc.PLAN['capital']
        nav = frame.set_index('day').reindex(m.dates).nav.to_numpy(copy=True)
        invest = np.zeros(len(m.dates))
        b, s = [], []
        for row in ledger.loc[ledger.status.eq('closed')].itertuples():
            notional = row.shares*row.open
            invest[m.index.get_loc(row.day)] += notional
            b.append((row.day,row.code,row.shares,notional,row.day,np.nan,'open'))
            s.append((row.day,row.code,row.shares,row.shares*row.close,row.day,row.pnl,'close'))
        return Account(nav,invest,trades(b),trades(s),capital,stats)

    def original_legacy(self,m,picks,base,first,last):
        engine = self.legacy
        bit = 4 if base=='NR7' else 5
        ranked = [list(zip(day.tolist(),[1<<bit]*len(day))) for day in picks]
        replay = self.legacy_fixed if base=='IBS5' else engine.replay
        with patch.multiple(engine.study,DATES=m.dates,CODES=m.codes):
            # The original dated-lot lookup binds a reference to the original arr dict.
            old = engine.arr.copy()
            engine.arr.clear()
            engine.arr.update(m.arr)
            try:
                result = replay(ranked,first,last,m.raw,5e6,10)
            finally:
                engine.arr.clear()
                engine.arr.update(old)
                engine.prior.lot_size.cache_clear()
        b, s = [], []
        for row in result['orders']:
            if row['status']!='bought':
                continue
            date, code, qty = row['date'],row['code'],row['shares']
            b.append((date,code,qty,row['entry_price']*qty,date,np.nan,row['lot_source']))
            if row['exit_kind']=='sold':
                proceeds = (row['cost']+row['pnl_yen'])/(1-engine.FEE)
                s.append((row['exit_date'],code,qty,proceeds,date,row['pnl_yen'],'open'))
        nav, invested = np.full(len(m.dates),np.nan),np.zeros(len(m.dates))
        nav[first:last+1],invested[first:last+1] = result['nav'][1:],result['invested'][1:]
        return Account(nav,invested,trades(b),trades(s),5e6,dict(result['stats'][bit]))

    def swing_run(self,m,picks,base,first,last,case=None,flag=None,reference=False):
        before = m.sessions
        m.sessions = list(range(first,last+1))
        hold = 10 if base=='S2-10' else 5
        ranked = {}
        for entry in m.sessions:
            d = entry-1
            ranked[entry] = [(rank,str(m.codes[j]),str(m.ep[d,j]),float(m.b['v'][d,j]),1)
                             for rank,j in enumerate(picks[d],1)]
        prepared = self.swing.AccountInput(m,ranked,(5,0),1.)
        active = set(np.flatnonzero(flag==1)) if flag is not None else set()
        action = case.action if case is not None else ''
        prepared.half = active if action=='half' else set()
        prepared.close_today = active if action=='close' else set()
        prepared.early = active if action=='early' else set()
        prepared.sector_cap = active if action=='sector_cap' else set()
        prepared.sector = lambda day,code: int(m.sectors[day,m.code_index[code]])
        cfg = self.swing.pilot.swing.ExecutionConfig(hold_days=hold,capital=self.swing.CAPITAL,
            max_positions=5,fee_bps=0,slippage_bps=0,impact_bps_at_one_percent=0,min_prior_close=0,
            min_daily_value=0,min_average_value=0,unknown_lot_policy='assume100')
        try:
            original = self.engine if reference else self.overlay
            result,_ = original(prepared,cfg,book=self.lots)
        finally:
            m.sessions = before
        b, s = [], []
        for row in result['orders']:
            if row['state']=='filled':
                day, code, qty, p = (row[k] for k in ('execution_date','code','shares','price'))
                b.append((day,code,qty,p*qty,day,np.nan,row['lot_basis']))
        for row in result['trades']:
            if row['exit_reason'] not in ('scheduled_close','option_close','option_early_open'):
                continue
            s.append((row['exit_date'],row['code'],row['shares'],row['exit_price']*row['shares'],
                      row['entry_date'],row['pnl'],row['exit_reason']))
        f = pd.DataFrame(result['curve']).set_index('date').reindex(m.dates)
        return Account(f.equity.to_numpy(copy=True),f.invested.to_numpy(copy=True),trades(b),trades(s),cfg.capital,
                       {'open_positions':len(result['open_positions']), 'metrics':result['metrics']})

    def run(self,m,picks,base,first,last,case=None,flag=None,reference=False):
        if base=='OC':
            return self.intraday(m,picks,first,last)
        if base.startswith('S2'):
            return self.swing_run(m,picks,base,first,last,case,flag,reference)
        return self.original_legacy(m,picks,base,first,last)


def fixed_ibs_replay(engine):
    from inspect import getsource
    source = getsource(engine.replay)
    old = 'due=(day-pos.day>=5) if pos.method==4 else bool(arr["sell"][day-1,j] & (1<<5))'
    assert source.count(old)==1
    local = {}
    exec(compile(source.replace(old,'due=day-pos.day>=5'),engine.__file__,'exec'),vars(engine),local)
    return local['replay']


def swing_overlay(account):
    from textwrap import dedent, indent
    pilot = account.pilot
    make = pilot.create_close_pilot
    early = indent(dedent("""
        if session in prepared.early:
            for p in positions.values():
                if p['entry_session'] < session:
                    p['option_early'] = True
        for p in list(positions.values()):
            if not p.get('option_early') or p.get('restricted'):
                continue
            r = bars.get(p['code'])
            if not r or r[3] != p['episode'] or not positive(r[4]) or not positive(r[7]):
                continue
            liq = liquidity(previous,p['code'],r[7])
            lot, _ = book.lot(p['code'],when,str(previous.date),cfg.unknown_lot_policy)
            if not lot or not liq or not positive(liq['reference']):
                continue
            qty = lot*floor(min(p['shares'],liq['volume']*cfg.participation,
                                liq['value']*cfg.participation/liq['reference'])/lot)
            if qty:
                price, reason = fill_price('sell',r[4],liq['reference'],qty,liq['volume'])
                if not reason:
                    sell(p,qty,price,when,'option_early_open',session)
    """).lstrip('\n'), ' '*8)
    overrides = (
        ("        for p in positions.values():\n            r = bars.get(p['code'])\n",
         early+"        for p in positions.values():\n            r = bars.get(p['code'])\n"),
        ("            if p.get('restricted') or session+1-p['entry_session'] < cfg.hold_days:",
         "            today_only = p['entry_session'] in prepared.close_today\n"
         "            if p.get('restricted') or (not today_only and session+1-p['entry_session'] < cfg.hold_days):"),
        ("sell(p, qty, r[5], when, 'scheduled_close', session)",
         "sell(p, qty, r[5], when, 'option_close' if today_only else 'scheduled_close', session)"),
        ("            for rank,code,episode,volume,direction in candidates:",
         "            untapped_cash = 0.0\n"
         "            if session+1 in prepared.half:\n"
         "                budget[1] *= .5\n"
         "                side_available[1] *= .5\n"
         "                untapped_cash = available * .5\n"
         "                available *= .5\n"
         "            sector_orders = Counter()\n"
         "            for rank,code,episode,volume,direction in candidates:\n"
         "                sector = prepared.sector(session,code)\n"
         "                if session+1 in prepared.sector_cap and sector_orders[sector] >= 2:\n"
         "                    continue"),
        ("                side_occupied[direction] += 1",
         "                side_occupied[direction] += 1\n"
         "                sector_orders[sector] += 1"),
        ("            curve[-1]['reserved_cash'] = cash-available",
         "            curve[-1]['reserved_cash'] = cash-available-untapped_cash"),
    )
    with patch.object(pilot,'create_close_pilot',side_effect=lambda existing:make((*existing,*overrides))):
        return account.simulator()[0]
