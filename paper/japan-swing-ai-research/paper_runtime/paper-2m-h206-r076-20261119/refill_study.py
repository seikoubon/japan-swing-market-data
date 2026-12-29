"""One order-construction diagnostic on the previously examined 698 sessions."""
from core import HERE, RULES, account_day, execute, frame, csv, now, read, save, sha
from accounts import metrics
from refill_inputs import OUT
from refill import scan,original_ranks
import pandas as pd
import numpy as np

def summarize(name,d,o):
    m=metrics(d,o,'all');row=dict(account=name,net_pct=m['net_pct'],dd_pct=m['dd_pct'],
        trade_days=m['trade_days'],both_days=int(((d.buy_fills>0)&(d.short_fills>0)).sum()),ending=m['end'],
        locked_exit=m['locked_exit'],bounds=m['bounds'])
    for side in ('buy','short'):
        p=o[o.side==side];prefix=side+'_'
        row[prefix+'examined']=len(p)
        row[prefix+'lot']=int((p.plan_status=='under_lot').sum())
        row[prefix+'lot_pct']=100*row[prefix+'lot']/len(p) if len(p) else np.nan
        row[prefix+'promoted_sent']=int(((p['rank']>5)&(p.shares>0)).sum())
        row[prefix+'promoted_filled']=int(((p['rank']>5)&(p.filled>0)).sum())
        row[prefix+'util_pct']=100*(d[prefix+'gross']/d[prefix+'cap']).mean() if len(p) else np.nan
        row[prefix+'mean_gross']=d[prefix+'gross'].mean()
        assert d[prefix+'under_lot'].sum()==row[prefix+'lot']
        assert (d[prefix+'gross']<=d[prefix+'cap']+1.e-6).all()
        gross=(p.filled*p.open_yen).where(p.filled>0,0)
        np.testing.assert_allclose(gross,p.entry_yen)
    pnl=o.groupby('day').pnl.sum().reindex(d.day,fill_value=0).to_numpy()
    np.testing.assert_allclose(pnl,d.pnl)
    np.testing.assert_allclose(2000000+np.cumsum(pnl),d.nav)
    return row

def run():
    import paper
    paper.verify_frozen()
    if (OUT/'complete.json').exists():
        print('Already completed');return
    inputs=OUT/'inputs'; meta=read(inputs/'complete.json')
    for f,h in meta['files'].items():assert sha(inputs/f)==h
    s=frame(inputs/'sessions.csv');w=frame(inputs/'watch.csv.gz');q=frame(inputs/'quotes.csv.gz')
    watch={day:paper.watches(g) for day,g in w.groupby('day')}
    quotes={day:g.set_index('code').to_dict('index') for day,g in q.groupby('day')}
    save(OUT/'protocol.json',dict(fixed_utc=now(),accounts={n:RULES['accounts'][n] for n in ('pair2','cash2')},
         rule='Inspect ranks without a rank cutoff until five one-lot-affordable names per sleeve or queue exhaustion. Then original collision and reserve rules; no replacement for other skips.',
         promoted='original rank >=6 and shares submitted; filled also recorded',manual_board_filter=False,source_sha=sha(inputs/'complete.json'),planner_sha=sha(HERE/'refill.py')))
    comparison=[]
    for name in ('pair2','cash2'):
        old=HERE/'accounts/holdout'/name
        frozen=read(HERE/'delivery-sha256.json')
        for f in ['daily.csv','orders.csv.gz']:assert sha(old/f)==frozen[(old/f).relative_to(HERE).as_posix()]
        comparison.append(summarize(name,frame(old/'daily.csv'),frame(old/'orders.csv.gz')))
        spec=RULES['accounts'][name];nav=spec[0];daily=[];all_orders=[]
        for t in s.itertuples():
            subset,seen=scan(watch.get(t.day,{}),spec,nav)
            day,base=account_day(subset,quotes.get(t.day,{}),spec,nav)
            orders=original_ranks(base,seen,spec,nav)
            for o in orders:
                if o['plan_status']=='under_lot':
                    o.update(execute(o,None));side=o['side']
                    day[side+'_selected']+=1;day[side+'_under_lot']+=1
                o.update(day=t.day,decision=t.decision)
            all_orders.extend(orders);daily.append(dict(day=t.day,decision=t.decision,**day));nav=day['nav']
        d=pd.DataFrame(daily);o=pd.DataFrame(all_orders);comparison.append(summarize('refill_'+name,d,o))
        csv(d,OUT/name/'daily.csv');csv(o,OUT/name/'orders.csv.gz')
    df=pd.DataFrame(comparison).set_index('account')
    for stem in ('','refill_'):
        for name in ('pair2','cash2'):
            for metric in ('net_pct','dd_pct'):
                df.loc[stem+name,metric+'_vs_cash_pp']=df.loc[stem+name,metric]-df.loc[stem+'cash2',metric]
    csv(df.reset_index(),OUT/'comparison.csv')
    save(OUT/'complete.json',dict(utc=now(),comparison_sha=sha(OUT/'comparison.csv'),sessions=len(s)))
    print(df.round(3).T.to_string())
if __name__=='__main__':run()

