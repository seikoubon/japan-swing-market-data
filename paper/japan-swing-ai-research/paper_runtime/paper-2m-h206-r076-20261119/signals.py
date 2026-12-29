"""Recreate three frozen watchlists from J-Quants, using only data available by each decision close."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
from bisect import bisect_left,bisect_right
from collections import defaultdict
from datetime import date
import argparse
from sources import *

MARKETS="('0111','0112','0113','0101','0102','0104','0106','0107')"
MARKET=f"(Mkt in {MARKETS} and ProdCat='011' and right(Code,1)='0')"
LABELS=ROOT/"paper_runtime/autonomous-sector-20261118/round2/sectors.csv"
WATCH=["decision","day","strategy","rank","code","reference_close"]
def freshness(a,b):return (date.fromisoformat(a)-date.fromisoformat(b)).days<=45
def feature_tables(cal):
    def get(f):return pd.read_csv(DER/f,dtype={'Code':str})
    annual={d:g.set_index('Code').cfo_positive for d,g in get('annual.csv.gz').groupby('decision')}
    cap={d:g.set_index('Code').MktCap*1e6 for d,g in get('valuation.csv.gz').groupby('day')}
    increases={d:set(g.Code) for d,g in get('short-increases.csv.gz').groupby('publication')};ik=sorted(increases)
    paired=defaultdict(set)
    for pub,g in get('filings.csv.gz').groupby('publication'):
        i=bisect_left(cal,pub)
        if i<10:continue
        j=bisect_left(ik,cal[i-10]);k=bisect_left(ik,pub)
        paired[pub]=set(g.Code)&set().union(*(increases[s] for s in ik[j:k]))
    return annual,cap,paired
def select_year(con,cal,year,decisions,ft,rank_limit=10):
    annual,cap,events=ft;ak=sorted(annual);ck=sorted(cap);ek=sorted(events)
    anchor=cal[bisect_left(cal,f'{year-1}-12-01')-1]
    history=cal[min(bisect_left(cal,anchor),bisect_left(cal,decisions[0])-65):bisect_right(cal,decisions[-1])]
    # Include 65 bars even for the first trading day of the decision year.
    first=min(bisect_left(cal,history[0]),bisect_left(cal,decisions[0])-65);history=cal[first:bisect_right(cal,decisions[-1])]
    lo,hi=history[0],history[-1]
    code_list=con.execute("select distinct Code from master where Date between ? and ? order by Code",[lo,hi]).fetchall()
    codes=np.array([x[0] for x in code_list]);ix=pd.Index(codes);dx=pd.Index(history);shape=(len(history),len(codes))
    bars={k:np.full(shape,np.nan) for k in ('o','c','h','l','v','va','f')};master=np.zeros(shape,bool);eligible=np.zeros(shape,bool);rights=np.zeros(shape,bool)
    for month in sorted(set(d[:7] for d in history)):
        d0=max(lo,month+'-01');d1=min(hi,str(pd.Period(month).end_time.date()))
        params=[d0,d1]
        m=con.execute(f"select cast(Date as varchar) as day,Code,{MARKET} ok from master where Date between ? and ?",params).df()
        ii,jj=dx.get_indexer(m.day),ix.get_indexer(m.Code);assert (ii>=0).all() and (jj>=0).all() and not m.duplicated(['day','Code']).any()
        master[ii,jj]=True;eligible[ii,jj]=m.ok.fillna(False)
        b=con.execute("select cast(Date as varchar) as day,Code,O o,C c,H h,L l,Vo v,Va va,AdjFactor f,ExRT from prices where Date between ? and ?",params).df()
        ii,jj=dx.get_indexer(b.day),ix.get_indexer(b.Code);good=(ii>=0)&(jj>=0)
        assert not b.duplicated(['day','Code']).any()
        for k in bars:bars[k][ii[good],jj[good]]=b[k].to_numpy(dtype=float,na_value=np.nan)[good]
        rights[ii[good],jj[good]]=b.ExRT.eq('3').fillna(False).to_numpy(bool)[good]
    # Match Stage6 listing episodes, corporate actions, adjusted history and rolling median.
    b=bars;present=(b['f']>0)&master;factor=np.cumprod(np.where(present,b['f'],1.),axis=0)
    valid=present&eligible&(~rights)&(b['v']>0)&(b['o']>0)&(b['c']>0)&(b['l']>0)&(b['h']>=b['l'])
    close=np.where(valid,b['c']/factor,np.nan);vol=np.where(valid,b['v']*factor,np.nan);op=np.where(valid,b['o']/factor,np.nan)
    liq=pd.DataFrame(np.where(present&(b['va']>=0),b['va'],np.nan)).rolling(20,min_periods=20).median().to_numpy()
    streak=np.zeros(shape,np.int16);age=np.zeros(shape,np.int16)
    for i in range(len(history)):
        streak[i]=np.where(valid[i],1+(streak[i-1] if i else 0),0)
        age[i]=np.where(master[i],1+(age[i-1] if i else 0),0)
    anchor_row=history.index(anchor)
    anchor_sectors=con.execute(f"select Code,S33 from master where Date=? and {MARKET} and S33 is not null and S33 not in ('9999','-','')",[anchor]).df().set_index('Code').S33
    if year<=2023:
        lab=pd.read_csv(LABELS,dtype={'code':str},keep_default_na=False)
        sec=lab[lab.use_year==year].set_index('code').sector.reindex(codes,fill_value='').to_numpy()
    else:sec=anchor_sectors.reindex(codes,fill_value='').to_numpy()
    top=con.execute("select cast(Date as varchar) as day,C from indices where Code='0000' and Date between ? and ? order by Date",[lo,hi]).df().set_index('day').C.reindex(history).to_numpy()
    if not np.isfinite(top).all() or not master.any(axis=1).all() or not present.any(axis=1).all():raise ValueError('Market-wide data gap')
    market_ret=np.r_[np.nan,top[1:]/top[:-1]-1];cache={};records=[]
    for day in decisions:
        i=history.index(day);eligible_day=valid[i]&(liq[i]>=1e8)&(b['c'][i]*100<=5e5)&(sec!='')&(age[i]>=max(20,i-anchor_row+1))
        ad=ak[bisect_right(ak,day)-1];vd=ck[bisect_left(ck,day)-1]
        if (ad,vd) not in cache:
            cf=annual[ad].reindex(codes).to_numpy(float);mc=cap[vd].reindex(codes).to_numpy(float)
            cache[ad,vd]=(mc>0)&(cf/mc>=.12)
        rel=close[i]/close[i-20]-1<=np.prod(1+market_ret[i-19:i+1])-1
        g206=eligible_day&(streak[i]>=21)&cache[ad,vd]&freshness(day,ad)&freshness(day,vd)&rel
        pubs=ek[bisect_right(ek,history[i-2]):bisect_right(ek,history[i-1])]
        g288=eligible_day&(streak[i]>=2)&(op[i]>close[i-1])&(close[i]>close[i-1])&np.isin(codes,list(set().union(*(events[d] for d in pubs))))
        r76=np.zeros(len(codes),bool)
        for sector in np.unique(sec[eligible_day]):
            j=np.flatnonzero(eligible_day&(sec==sector)&(streak[i]>=43))
            if len(j)<10:continue
            v=vol[i-41:i,j];z=np.diff(np.log(v),axis=0);z-=z.mean(0);z/=np.sqrt((z*z).sum(0));rho=z.T@z
            np.fill_diagonal(rho,-np.inf);p=np.argmax(np.nan_to_num(rho,nan=-np.inf),axis=1)
            ratio=vol[i,j]/np.median(v[-20:],axis=0)
            r76[j]=(rho[np.arange(len(j)),p]>=.4)&(ratio[p]>=2)&(close[i,j[p]]>op[i,j[p]])&(ratio<=1)
        entry=cal[bisect_right(cal,day)]
        for name,mask in [('H206',g206),('R076',r76),('H288',g288)]:
            ids=np.flatnonzero(mask);rank=ids[np.lexsort((codes[ids],-liq[i,ids]))[:rank_limit]]
            records.extend((day,entry,name,n+1,codes[j],b['c'][i,j]) for n,j in enumerate(rank))
    return records
def quotes_for(con,sessions,watch):
    want=watch[['day','code','decision']].drop_duplicates()
    con.register('watch_keys',want)
    try:
        query="""select w.day,w.code, p.O as open,p.H as high,p.L as low,p.C as close,p.Vo as volume,coalesce(try_cast(p.UL as integer),255) ul,
          coalesce(try_cast(p.LL as integer),255) ll,p.AdjFactor as factor,(m.Code is not null and prev.Code is not null) issue_ok,
          coalesce(p.ExRT='3',false) rights
          from watch_keys w left join prices p on p.Date=cast(w.day as date) and p.Code=w.code
          left join master m on m.Date=cast(w.day as date) and m.Code=w.code
          left join master prev on prev.Date=cast(w.decision as date) and prev.Code=w.code order by w.day,w.code"""
        q=con.execute(query).df()
    finally:con.unregister('watch_keys')
    assert len(q)==len(want);return q[QUOTE]
def build(mode,decision=None,entry=None,full_ranks=False):
    from sessions import extended
    con=db();observed=days(con);cal=extended(observed) if mode=='live' else observed
    if mode=='holdout':
        stage_tail=read(CACHE/'meta.json')['days'][-1][0]
        if (HERE/'accounts/holdout/complete.json').exists():raise RuntimeError('Historical holdout already sealed')
        if not (DER/'manifest.json').is_file():raise ValueError('Run sources.py --coverage first')
        last=min(stage_tail,cal[-1]);entries=[d for d in cal if '2024-01-01'<=d<=last];folder=HERE/'inputs/holdout'
    elif mode=='check':
        entries=[d for d in cal if '2023-01-04'<=d<='2023-12-29'];folder=HERE/'inputs/check'
    else:
        if not entry or not decision or decision not in observed or decision>=entry:raise ValueError('Decision day is missing from synchronized data')
        feature_pin=read(DER/'features.json')
        if feature_pin['manifest_sha']!=sha(DATA/'.remote.json'):raise ValueError('Refresh point-in-time features after storage pull')
        for table,field in [('valuation','Date'),('prices','Date'),('financials','DiscDate'),('short_sales','DiscDate'),('master','Date'),('indices','Date')]:
            available=str(con.execute(f'select max({field}) from {table}').fetchone()[0])
            if available<decision:
                from source_audit import receipt_ranges
                covered=any(lo<=decision<=hi for lo,hi in receipt_ranges().get(table,[]))
                if table not in ('financials','short_sales') or not covered:
                    raise ValueError(f'{table} only through {available}. Check the update receipt before proceeding')
        if entry not in cal:
            raise ValueError('Entry session absent from canonical calendar; supply an official session in the live calendar supplement')
        if cal[cal.index(entry)-1]!=decision:raise ValueError('Not adjacent market sessions')
        entries=[entry];folder=HERE/'inputs'/('refill-live' if full_ranks else 'live')/entry
    decisions=[cal[cal.index(d)-1] for d in entries];ft=feature_tables(cal);all_rows=[]
    for y in sorted({int(d[:4]) for d in decisions}):
        with np.errstate(divide='ignore',invalid='ignore'):
            all_rows.extend(select_year(con,cal,y,[d for d in decisions if int(d[:4])==y],ft,rank_limit=None if full_ranks else 10))
    w=pd.DataFrame(all_rows,columns=WATCH);s=pd.DataFrame(dict(day=entries,decision=decisions));csv(s,folder/'sessions.csv');csv(w,folder/'watch.csv.gz')
    if mode!='live':csv(quotes_for(con,s,w),folder/'quotes.csv.gz')
    save(folder/'input.json',dict(built_utc=now(),first=entries[0],last=entries[-1],calendar_previous=decisions[0],rule_sha=sha(HERE/'rules.json'),watch_sha=sha(folder/'watch.csv.gz'),sessions=len(entries),rank_rows=len(w)))
    print(mode,entries[0],entries[-1],len(entries),len(w),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['check','holdout','live']);a.add_argument('--decision');a.add_argument('--entry');p=a.parse_args();build(p.mode,p.decision,p.entry)

