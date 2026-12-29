"""Reproduce the office accounts and evaluate the frozen 2m order adaptation."""
from importlib.util import spec_from_file_location, module_from_spec
import io
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from replay import OUT,R,engine,read,long_replay
from holdout_market import START,END,PANEL_START,raw
from holdout_run import freeze,statistics,write_detail,heldout_market

OFFICE=R.parent/'paper_runtime'/'open-close-exploration-20261119'
ZIP=None
ARC='paper_runtime/open-close-exploration-20261119/'
KEYS=('OC-23','OC-18')

def original():
    # The archived helper contributes only these two arithmetic metrics to the office runner.
    helper=ModuleType('reconcile_accounts')
    def metrics(nav):
        curve=np.array(nav)
        return {'net_pct':float(100*(curve[-1]/curve[0]-1)),
                'dd_pct':float(100*np.min(curve/np.maximum.accumulate(curve)-1))}
    helper.metrics=metrics
    sys.modules[helper.__name__]=helper
    spec=spec_from_file_location('oc_original',OFFICE/'run.py')
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    with ZipFile(ZIP) as z:
        pin=__import__('json').loads(z.read(ARC+'run-inputs.json'))
    assert engine.sha(OFFICE/'run.py')==pin['implementation_sha256']
    assert engine.sha(OFFICE/'plan.json')==pin['plan_sha256']
    for p in mod.INPUTS:
        assert engine.sha(p)==pin['inputs'][p.relative_to(R.parent).as_posix()], p
    return mod

def rank(m,t,key):
    d=t-1
    ids=np.flatnonzero(m.eligible[d])
    if key=='OC-23':
        mask=np.isin(m.codes[ids],list(m.pub.get(m.dates[d-1],())))&(m.intra[d,ids]>=.02)
    elif key=='OC-18':
        price=m.c[d-60:d+1,ids]
        hist=m.streak[d,ids]
        window=np.where(np.arange(len(price))[::-1,None]<hist,price,np.nan)
        y=window[1:]/window[:-1]-1
        x=m.topret[d-59:d+1]
        dx=x-x.mean()
        beta=np.sum((y-y.mean(axis=0))*dx[:,None],axis=0)/(dx@dx)
        mask=(m.top[d]/m.top[d-5]-1<=-.02)&(beta>=0)&(beta<=.6)
    else:
        raise ValueError(key)
    found=ids[mask]
    order=np.lexsort((m.codes[found],-m.liq[d,found]))
    return found[order]

def planner(m,key,t,budget,slots):
    d=t-1
    orders=[]
    skips=0
    for priority,j in enumerate(rank(m,t,key),1):
        ref=float(m.raw[d,j]['c'])
        ceiling=engine.base.upper(ref)
        shares=int(budget/slots//(ceiling*100))*100
        if not shares:
            skips+=1
            continue
        orders.append(dict(j=int(j),code=str(m.codes[j]),side='buy',shares=shares,reference_close=ref,
                           max_open_yen=ceiling,rank=priority,reserved_yen=shares*ceiling,
                           fee_per_share=0,plan_status='submit'))
        if len(orders)==slots:
            break
    return orders,skips

def office_baseline():
    protocol=freeze()
    module=original()
    m=module.Market()
    m.b,m.x=m.raw,m.extra
    days=np.flatnonzero(m.dates>='2022-01-04').tolist()
    with ZipFile(ZIP) as z:
        for key in KEYS:
            old=z.read(ARC+key+'/orders.csv')
            reference=pd.read_csv(io.BytesIO(old),dtype={'code':str})
            picks=[rank(m,t,key)[:10] for t in days]
            assert [list(m.codes[p]) for p in picks]==[list(reference.loc[reference.day==m.dates[t],'code']) for t in days]
            d,o,_=module.simulate(m,key,picks,days)
            reference_daily=pd.read_csv(io.BytesIO(z.read(ARC+key+'/daily.csv')))
            for c in ('day','decision','code'):
                if c in o:o[c]=o[c].astype(str)
            pd.testing.assert_frame_equal(o,reference,check_dtype=False,atol=1e-8,rtol=1e-11)
            pd.testing.assert_frame_equal(d,reference_daily,check_dtype=False,atol=1e-8,rtol=1e-11)
            orig=OUT/'baseline-5m'/key
            orig.mkdir(parents=True,exist_ok=False)
            d.to_csv(orig/'daily.csv',index=False)
            o.to_csv(orig/'orders.csv.gz',index=False)
            engine.save(orig/'verification.json',{'status':'exact orders and daily balances','matched_orders':len(o),
                'source_zip_sha256':engine.sha(ZIP),'ending_yen':d.nav.iat[-1],
                'reference_entry':ARC+key,'period':['2022-01-04','2023-12-29'],'office_cost_bp':10})
            folder=OUT/'oc-adaptation'/key
            cap=protocol['candidates'][key]
            f,g=long_replay(m,key,None,days,cap['slots'],folder,oc=lambda t,b,s:planner(m,key,t,b,s),strict=True)
            summary=statistics(f,g)
            summary.update(candidate=key,period_role='already used development period; operational feasibility only',
                           adaptation_protocol=cap['adapter'],min_gate=cap['qualification'])
            write_detail(folder,f,g,summary)
            print(key,'office reproduction exact',summary['total_pct'],summary['days'],summary['locks'],summary['unresolved'],flush=True)

def build_oc(key,m):
    b,x=m.b,m.x
    present=np.isfinite(b['f'])&(b['f']>0)
    factor=np.cumprod(np.where(present,b['f'],1.),axis=0)
    c=np.where(m.valid,b['c']/factor,np.nan)
    open_price=np.where(m.valid,b['o']/factor,np.nan)
    liq=pd.DataFrame(np.where(present&np.isfinite(x['va'])&(x['va']>=0),x['va'],np.nan)).rolling(20,min_periods=20).median().to_numpy()
    eligible=np.zeros_like(m.valid)
    for year,sec in m.sectors.items():
        ix=np.flatnonzero(np.char.startswith(m.dates,str(year)))
        eligible[ix]=m.valid[ix]&(liq[ix]>=1e8)&(b['c'][ix]*100*1.0005<=500_000)&(sec!='')&(b['ep'][ix]==m.anchors[year])
    switches=np.cumsum(np.vstack([np.zeros((1,len(m.codes)),int),b['ep'][1:]!=b['ep'][:-1]]),axis=0)
    eligible[:19]=False
    eligible[19:] &= switches[19:]==switches[:-19]
    o=SimpleNamespace(c=c,intra=c/open_price-1,streak=m.streak,eligible=eligible,liq=liq,raw=b,codes=m.codes,dates=m.dates)
    proof={'adapter':engine.sha(Path(__file__)),'2022_2023_adapter_result_sha256':engine.sha(OUT/'oc-adaptation'/key/'summary.json'),
           'eligibility':'Same office filters apart from funded order quantities; 20 market days and continuous episode; prior November sector panel.'}
    if key=='OC-18':
        indices=raw('indices','Date,Code,C',PANEL_START,END)
        x=indices[indices.Code.eq('0000')].set_index(indices[indices.Code.eq('0000')].Date.dt.strftime('%Y-%m-%d'))
        assert x.index.is_unique
        o.top=x.C.reindex(m.dates).to_numpy()
        assert np.isfinite(o.top).all()
        o.topret=np.r_[np.nan,o.top[1:]/o.top[:-1]-1]
        proof['topix_partitions']={p.name:engine.sha(p) for p in __import__('holdout_market').dated_files('indices',PANEL_START,END)}
    else:
        from holdout_financial import financial_source
        f,proof['publications']=financial_source()
        f=f[f.DocType.str.contains('FinancialStatements',na=False)&f.verified.eq(True)&f.DiscTime.notna()]
        o.pub={str(date.date()):set(v.Code) for date,v in f.groupby('DiscDate')}
    return lambda t,b,s:planner(o,key,t,b,s),proof

if __name__=='__main__':
    office_baseline()
