"""Build the held-out equity panel with the archived November universe rule."""
from pathlib import Path
import re
import sys
import unicodedata

import duckdb
import numpy as np
import pandas as pd

from replay import OUT, R, engine, read
sys.path.insert(0, str(OUT/'dependencies'))

BASE = engine.base
DATA = Path.home()/'japan-swing-trading/data'
SOURCES = OUT/'market-sources'
PANEL_START = '2023-07-03'
START = '2024-01-04'
END = '2025-12-30'
def labels():
    import hashlib, json
    raw=(SOURCES/'sectors.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[0]:
        raise ValueError("JPX industry table digest")
    if hashlib.sha256(Path(BASE.LABELS).read_bytes()).hexdigest()!=Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[1]:
        raise ValueError("Industry history digest")
    old=pd.read_csv(BASE.LABELS,dtype={'code':str},keep_default_na=False)
    return pd.concat([old,pd.DataFrame(json.loads(raw)["rows"],columns=old.columns)],ignore_index=True)

def dated_files(kind,first,last):
    paths=[p for p in sorted((DATA/'clean'/kind).glob('*.parquet')) if first[:7]<=p.stem<=last[:7]]
    expected=list(pd.period_range(first[:7],last[:7],freq='M').astype(str))
    assert [p.stem for p in paths]==expected,(kind,expected,[p.stem for p in paths])
    return paths

def raw(kind,columns,first,last):
    paths=dated_files(kind,first,last)
    with duckdb.connect(config={'threads':2}) as c:
        return c.read_parquet([str(p) for p in paths],union_by_name=True).project(columns).df()

class HeldoutMarket:
    def __init__(self):
        meta=read(BASE.CACHE/'meta.json')
        dates=np.array([x[0] for x in meta['days']])
        self.codes=np.array(meta['codes'])
        lo,hi=dates.searchsorted([PANEL_START,END])
        assert dates[lo]==PANEL_START and dates[hi]==END
        self.dates=dates[lo:hi+1]
        shape=(len(dates),len(self.codes))
        raw_b=np.memmap(BASE.CACHE/'bars.bin',mode='r',dtype=BASE.BAR,shape=shape)
        self.b=raw_b[lo:hi+1]
        self.x=np.memmap(BASE.CACHE/'execution.bin',mode='r',dtype=BASE.EXTRA,shape=shape)[lo:hi+1]
        b,x=self.b,self.x
        valid=(b['ok']==1)&(b['r']==0)&(b['ep']>0)&(b['v']>0)&(b['o']>0)&(b['c']>0)&(b['f']>0)&(x['l']>0)&(x['h']>=x['l'])
        self.valid=valid
        self.streak=np.zeros(valid.shape,dtype=np.int16);self.streak[0]=valid[0]
        for t in range(1,len(self.dates)):
            self.streak[t]=np.where(valid[t],1+self.streak[t-1]*(b['ep'][t]==b['ep'][t-1]),0)
        self.liq=pd.DataFrame(np.where(valid,x['va'],np.nan)).rolling(20,min_periods=20).median().to_numpy()
        with np.errstate(invalid='ignore',divide='ignore'):
            self.intra=np.where(valid,b['c']/b['o']-1,np.nan)
        self.eligible=np.zeros_like(valid)
        self.anchors={}
        self.sectors={}
        lab=labels()
        for year in (2023,2024,2025):
            a=int(dates.searchsorted(f'{year-1}-12-01'))-1
            self.anchors[year]=raw_b['ep'][a]
            sec=lab[(lab.use_year==year)&lab.sector.ne('')].set_index('code').sector.reindex(self.codes).fillna('').to_numpy()
            self.sectors[year]=sec
            ix=np.flatnonzero(np.char.startswith(self.dates,str(year)))
            self.eligible[ix]=valid[ix]&(self.streak[ix]>=60)&(self.liq[ix]>=1e8)&(b['c'][ix]*100<=500_000)&(sec!='')&(b['ep'][ix]==self.anchors[year])
        self.sessions=list(np.flatnonzero(self.dates>=START))
        assert self.dates[self.sessions[0]]==START
        mkt=raw('prices','Date,Code,UL,LL,O,H,L,C,Vo,AdjFactor,Va',PANEL_START,END)
        mkt['ds']=mkt.Date.dt.strftime('%Y-%m-%d')
        mkt=mkt[mkt.ds.isin(self.dates)&mkt.Code.isin(self.codes)]
        assert not mkt.duplicated(['ds','Code']).any()
        i=self.dates.searchsorted(mkt.ds.to_numpy())
        j=pd.Index(self.codes).get_indexer(mkt.Code)
        assert (j>=0).all()
        self.ul=np.full(valid.shape,255,dtype=np.uint8);self.ll=self.ul.copy()
        same=np.ones(len(mkt),dtype=bool)
        for k,values in [('O',b['o']),('H',x['h']),('L',x['l']),('C',b['c']),('Vo',b['v']),('AdjFactor',b['f']),('Va',x['va'])]:
            src=mkt[k].to_numpy()
            eq=np.isclose(src,values[i,j],rtol=0,atol=1e-7,equal_nan=True)
            same &= eq|((src==0)|~np.isfinite(src))&((values[i,j]==0)|~np.isfinite(values[i,j]))
        self.ul[i[same],j[same]]=pd.to_numeric(mkt.UL,errors='coerce').fillna(255).to_numpy(np.uint8)[same]
        self.ll[i[same],j[same]]=pd.to_numeric(mkt.LL,errors='coerce').fillna(255).to_numpy(np.uint8)[same]
        matched=np.zeros_like(valid)
        matched[i[same],j[same]]=True
        # Price histories must match the local canonical cash-market quotes before holdout results.
        disagreement=(~matched)&valid
        assert not disagreement.any(),('valid price rows disagree',int(disagreement.sum()))
        self.price_sources={p.name:engine.sha(p) for p in dated_files('prices',PANEL_START,END)}
        self.source_info={
            'market_cache_meta_sha256':engine.sha(BASE.CACHE/'meta.json'),
            'bars_slice_sha256':engine.sha(BASE.CACHE/'bars.bin'),
            'execution_cache_sha256':engine.sha(BASE.CACHE/'execution.bin'),
            'price_partition_sha256':self.price_sources,'matched_valid_prices':int(valid.sum()),
            'valid_prices_with_missing_stop_flag':int((valid&((self.ul==255)|(self.ll==255))).sum()),
            'sessions':len(self.sessions),'period':[START,END],
            'jpx_november':{n:{'url':u,'sha256':engine.sha(SOURCES/n)} for n,u in SOURCES_JPX.items()},
            'eligible_daily_median':float(np.median(self.eligible[self.sessions].sum(1))),
            'eligible':{y:int((v!='').sum()) for y,v in self.sectors.items()},
        }
