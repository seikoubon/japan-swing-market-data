"""Replay the archived buy-only plans without modifying their evidence."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
R = OUT.parent
A = R / 'hour-2m-20261119'
B = R / 'hour-2m-20261119-2213'
D = R / 'hour-2m-20261120-0041'
sys.path[:0] = [str(B), str(A), str(D)]
import engine

STUDIES = {
    'MC04': (B, 'micro_MC04', 'micro_queue'),
    'QC4': (A, 'queria_cashflow', 'queria_cashflow'),
    'NZ001': (D, 'reserve_compliance', 'reserve_compliance'),
    'NH001': (D, 'forecast_capacity', 'forecast_capacity'),
}
CAPITAL = 2_000_000

def read(path):
    return json.loads(path.read_bytes())

def baseline_market():
    engine.OUT = OUT
    engine.base.OUT = OUT
    path = OUT / 'protocol.json'
    if not path.exists():
        engine.save(path, {'purpose':'archived baseline reproduction only','period':['2022-01-04','2023-12-29']})
    market = engine.base.Market()
    frozen = read(B/'inputs.json')
    restored = read(OUT/'inputs.json')
    assert all(restored[k]==frozen[k] for k in ('flags','labels','meta','mapped_slices','first','last','sessions'))
    return market

def baseline_signal(key, market):
    original, batch, module = STUDIES[key]
    frozen = read(original/batch/'freeze.json')
    mod = importlib.import_module(module)
    assert engine.sha(Path(mod.__file__)) == frozen['code'], key
    if key=='MC04':
        model = mod.matching.Matched(market,mod.H[key][-1])
        return model.predict
    mod.OUT = original
    if key=='QC4':
        mod.Q=original/'queria-data'
    if hasattr(mod,'save'):
        mod.save = lambda p,v: engine.save(OUT/'baseline-inputs'/p.name,v)
    if key=='NH001':
        import pit
        pins=original/'source-financials.json'
        assert pins.is_file()
        pit.OUT=original
        for name,digest in read(pins).items():
            assert engine.sha(pit.DATA/name)==digest, name
    data=mod.prepare(market)
    return lambda day: mod.signals(day,data)[key]

def settle_holdout(m,t,orders):
    out=[]
    for order in orders:
        j=order['j']
        b=m.b[t,j]
        x=m.x[t,j]
        q=dict(open=float(b['o']),close=float(b['c']),high=float(x['h']),low=float(x['l']),
               volume=float(b['v']),factor=float(b['f']),ul=int(m.ul[t,j]),ll=int(m.ll[t,j]),
               rights=bool(b['r']),issue_ok=bool(b['ep']>0 and b['ep']==m.b[t-1,j]['ep'] and b['ok']==1))
        flat=q['open']==q['close']==q['high']==q['low'] and q['open']>0
        valid=np.isfinite(q['open']) and q['open']>0 and q['issue_ok'] and not q['rights'] and q['factor']==1
        note=''
        if valid and flat and (q['ul'] not in (0,1) or q['ll'] not in (0,1)):
            fill=engine.base.execute(order,None)
            note='flat_flags_unknown'
        elif valid and (not np.isfinite(q['close']) or q['close']<=0):
            mark=dict(q,close=q['open'],high=np.inf,low=-np.inf)
            fill=engine.base.execute(order,mark)
            fill['status']='close_unconfirmed'
            note='missing_close_mark'
        else:
            fill=engine.base.execute(order,q)
            if not valid:
                note='no_open' if not np.isfinite(q['open']) or q['open']<=0 else 'corporate_or_issue_exception'
            elif fill['status']=='entry_locked':
                note='flat_upper_entry_unfilled'
            elif fill['locked_exit']:
                fill['status']='close_unconfirmed'
                note='locked_exit_mark'
            elif q['close']==q['low'] and q['ll']==1:
                note='lower_limit_at_close_allocation_unknown'
            elif q['open']==q['high'] and q['ul']==1:
                note='upper_limit_at_open_allocation_unknown'
            elif fill['bound_exception']:
                note='opening_price_exceeds_reserved_price'
        alt=round(order['shares']*(q['close']-q['open'])) if note and np.isfinite([q['close'],q['open']]).all() and min(q['close'],q['open'])>0 else None
        out.append(dict(day=str(m.dates[t]),decision=str(m.dates[t-1]),
                        **{k:v for k,v in order.items() if k!='j'},**fill,execution_note=note,
                        hypothetical_full_fill_pnl_yen=alt))
    return out

def long_replay(market, key, signal, periods, slots, output, oc=None, strict=False):
    if oc is None:
        sectors=engine.panels(market)
    nav=CAPITAL
    rows=[]
    ledger=[]
    for t in periods:
        cap=min(CAPITAL,nav)
        if oc is None:
            day=engine.Day(market,t,sectors)
            orders,skips=engine.plan(day,signal(day),cap,'buy',slots)
        else:
            orders,skips=oc(t,cap,slots)
        fills=settle_holdout(market,t,orders) if strict else engine.base.settle(market,t,orders)
        gross=sum(x['entry_yen'] for x in fills)
        pnl=sum(x['pnl'] for x in fills)
        n=sum(x['filled']>0 for x in fills)
        assert gross<=nav+1e-6 and gross<=cap+1e-6
        rows.append(dict(day=str(market.dates[t]),start=nav,nav=nav+pnl,pnl=pnl,buy=n,short=0,
            under_lot=skips,utilization=gross/nav,breach=0,submitted=len(fills),
            locks=sum(r['locked_exit'] for r in fills),bounds=sum(r['bound_exception'] for r in fills)))
        ledger.extend(fills)
        nav+=pnl
    d=pd.DataFrame(rows)
    columns=['day','decision','code','side','shares','reference_close','max_open_yen','rank','reserved_yen',
             'fee_per_share','plan_status','open_yen','close_yen','filled','entry_yen','trading_pnl',
             'special_fee','pnl','locked_exit','bound_exception','status']
    if strict:
        columns+=['execution_note','hypothetical_full_fill_pnl_yen']
    o=pd.DataFrame(ledger,columns=columns)
    output.mkdir(parents=True,exist_ok=False)
    d.to_csv(output/'daily.csv',index=False)
    o.to_csv(output/'orders.csv.gz',index=False)
    return d,o

def verify_baseline(key,d,o):
    original,batch,_=STUDIES[key]
    archived=original/batch/(key+'-long')
    old_d=pd.read_csv(archived/'daily.csv')
    old_o=pd.read_csv(archived/'orders.csv.gz',dtype={'code':str})
    pd.testing.assert_frame_equal(d,old_d,check_dtype=False,atol=1e-9,rtol=1e-10)
    pd.testing.assert_frame_equal(o[old_o.columns],old_o,check_dtype=False,atol=1e-9,rtol=1e-10)
    return {'status':'exact orders and daily balances','orders':len(o),'final_nav':d.nav.iloc[-1],
            'archived_orders_sha256':engine.sha(archived/'orders.csv.gz')}

def main(keys):
    market=baseline_market()
    for key in keys:
        print('starting',key,flush=True)
        study,batch,_=STUDIES[key]
        slots=read(study/batch/'freeze.json')['slots']['long']
        output=OUT/'baseline'/key
        signal=baseline_signal(key,market)
        d,o=long_replay(market,key,signal,market.sessions,slots,output)
        proof=verify_baseline(key,d,o)
        engine.save(output/'verification.json',proof)
        print(key,proof,flush=True)

if __name__=='__main__':
    main(sys.argv[1:] or list(STUDIES))
