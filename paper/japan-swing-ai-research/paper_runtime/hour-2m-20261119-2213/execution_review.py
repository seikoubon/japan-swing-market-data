"""Check every submitted reservation and daily allocation against calendar, capital and recorded priorities."""
import json
import numpy as np
import pandas as pd
from engine import OUT,base,save,sha,now
def run():
    cal=np.load(base.FLAGS,allow_pickle=False)['dates']
    check={'accounts':0,'submitted':0,'unfilled':0,'observed_rank_skips':0,'skips_after_last_order_or_empty_side':0}
    rows=[];lot_proof={};delays=[]
    for p in sorted(OUT.glob('*/results.json')):
        f=p.parent;rs=json.loads(p.read_bytes());config=json.loads((f/'freeze.json').read_bytes())
        for k in config['rules']:
            pair_buy=None;pair_d=None
            for mode in ('long','pair','cash'):
                path=f/(k+'-'+mode);r=next(v for v in rs if v['id']==k and v['account']==mode)
                d=pd.read_csv(path/'daily.csv').set_index('day');cols=['day','decision','side','code','shares','rank','filled','entry_yen','pnl','reserved_yen','reference_close','max_open_yen']
                try:o=pd.read_csv(path/'orders.csv.gz',dtype={'code':str})
                except pd.errors.EmptyDataError:o=pd.DataFrame(columns=cols)
                check['accounts']+=1;expected=d.submitted.sum();assert expected==len(o)
                if mode=='pair':pair_d=d
                identical_cols=['day','side','code','shares','rank','filled','entry_yen','pnl','reserved_yen','reference_close','max_open_yen']
                buy=o[o.side=='buy'][identical_cols].reset_index(drop=True)
                if mode=='pair':pair_buy=buy
                if mode=='cash':pd.testing.assert_frame_equal(pair_buy,buy,check_dtype=False)
                slots=config['slots']['long' if mode=='long' else 'pair_per_side']
                skips=d.under_lot.copy()*0
                if len(o):
                    assert np.array_equal(cal[cal.searchsorted(o.day.to_numpy())-1],o.decision)
                    assert np.all((o.filled==0)|(o.filled==o.shares)) and (o.fee_per_share==0).all() and (o.special_fee==0).all()
                    assert ((o.status=='filled')|(o.filled==0)|o.locked_exit|o.bound_exception).all()
                    if not lot_proof:
                        lot_proof={price:base.upper(price) for price in o.reference_close.unique()}
                    for price in set(o.reference_close)-lot_proof.keys():lot_proof[price]=base.upper(price)
                    np.testing.assert_allclose(o.reference_close.map(lot_proof),o.max_open_yen)
                    np.testing.assert_allclose(o.entry_yen,np.where(o.filled>0,o.filled*o.open_yen.fillna(0),0),atol=1e-5)
                    money=o.groupby(['day','side']).reserved_yen.sum()
                    budget=np.minimum(2e6,(pair_d if mode=='cash' else d).start)/(1 if mode=='long' else 2)
                    assert (money.to_numpy()<=budget.reindex(money.index.get_level_values('day')).to_numpy()+1e-6).all()
                    booked=o.groupby('day').entry_yen.sum().reindex(d.index,fill_value=0);np.testing.assert_allclose(booked/d.start,d.utilization)
                    assert o.groupby(['day','side'])['rank'].diff().dropna().gt(0).all()
                    stat=o.groupby(['day','side'])['rank'].agg(['max','size']);assert (stat['size']<=slots).all()
                    skips=(stat['max']-stat['size']).groupby('day').sum().reindex(d.index,fill_value=0)
                    full=(stat['size']==slots).groupby('day').sum().reindex(d.index,fill_value=0)==(2 if mode=='pair' else 1)
                    assert (d.under_lot[full]==skips[full]).all()
                assert (d.under_lot>=skips).all()
                if mode=='cash':continue
                check['submitted']+=len(o);check['unfilled']+=len(o)-r['trades']
                check['observed_rank_skips']+=int(skips.sum());check['skips_after_last_order_or_empty_side']+=int((d.under_lot-skips).sum())
                fills=d.buy+d.short;active=d[fills>0];used=active.buy+active.short
                rows.append(dict(id=k,account=mode,selected=r['registered'],distinct=r['distinct'],days=len(active),inactive_days=int((fills==0).sum()),names_per_active_day=float(used.mean()) if len(active) else None,
                    mean_names_all_days=float(fills.mean()),buy_only_days=int(((d.buy>0)&(d.short==0)).sum()),short_only_days=int(((d.buy==0)&(d.short>0)).sum()),both_days=r['both_days'],full_days=r['full_days'],
                    under_lot=r['under_lot'],skipped_before_observed_orders=int(skips.sum()),daily_mean_entry_yen=float((d.utilization*d.start).mean()),executions=r['trades'],submitted=len(o),unfilled=len(o)-r['trades']))
    data=pd.DataFrame(rows);data.to_csv(OUT/'account-capacity.csv',index=False,encoding='utf-8-sig')
    save(OUT/'execution-review.json',dict(asof=now().isoformat(),status='passed',**check,rules=data.id.nunique(),traded_accounts=int((data.days>0).sum()),zero_trade_accounts=int((data.days==0).sum()),executions=int(data.executions.sum()),capacity_sha=sha(OUT/'account-capacity.csv'),note='約定件数・繰下げは戦略案間で重複する。現金対照は金額・順位照合に含め、延べ執行件数から除外。'))
    print(check,len(data),flush=True)
if __name__=='__main__':run()
