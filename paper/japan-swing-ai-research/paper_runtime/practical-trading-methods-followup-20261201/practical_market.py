"""Read the existing domestic Clean store. A bounded date range also supports prospective planning."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from research_workspace import temporary_duckdb
from practical_account import upper

def month_rank(m,idx,drop=()):
    ends=np.flatnonzero(m.dates.month[:-1]!=m.dates.month[1:])
    prev=ends[ends<idx]
    if len(prev)<12:return {}
    a,b=prev[-12],prev[-1]
    adj=m.c*m.scale if not hasattr(m,'adj') else m.adj
    ok=m.eligible(idx)&np.isfinite(adj[a])&np.isfinite(adj[b])&(np.isfinite(m.logret[a+1:b+1]).mean(axis=0)>=.95)
    ix=np.flatnonzero(ok)
    out={}
    for key,scores in [('A',np.nansum(m.night[a+1:b+1],axis=0)),('B',np.log(adj[b]/adj[a])),('C',np.nansum(m.logret[a+1:b+1]-m.night[a+1:b+1],axis=0))]:
        ids=ix[np.argsort(-scores[ix],kind='stable')]
        out[key]=[m.codes[j] for j in ids if m.codes[j] not in drop]
    return out

class Market:
    def __init__(self,clean,first,end,work,lots):
        self.clean=clean
        with temporary_duckdb(threads=2,memory_limit='550MB') as db:
            files=lambda n:[str(p) for p in sorted((clean/n).glob('????-??.parquet')) if first[:7]<=p.stem<=end[:7]]
            db.read_parquet(files('master'),union_by_name=True).create_view('m')
            db.read_parquet(files('prices'),union_by_name=True).create_view('p')
            mask="((ProdCat='011' and right(Code,1)='0') or Code in ('13060','13210'))"
            self.codes=list(db.execute('select distinct Code from m where '+mask+' order by 1').fetchnumpy()['Code'])
            self.j={c:i for i,c in enumerate(self.codes)}
            self.dates=pd.DatetimeIndex(db.execute('select distinct Date from p where Date between ? and ? order by 1',[first,end]).df().Date)
            self.days=self.dates.strftime('%Y-%m-%d').tolist()
            self.shape=len(self.days),len(self.codes)
            self.arrays=[]
            def array(n,dtype='float64',v=np.nan):
                value=np.memmap(work/(n+'.bin'),mode='w+',dtype=dtype,shape=self.shape);value[:]=v
                self.arrays.append(value);setattr(self,n,value)
            for n in 'o h l c vol va cap scale mark adj'.split():array(n)
            for n in ['night','logret','adv','ibs']:array(n,'float32')
            array('factor',v=1)
            for n in ['listed','up','down','rights','margin','sector']:array(n,'int16',0)
            for f in files('prices'):
                nm=Path(f).name
                df=db.execute("""select m.Date,m.Code,p.O,p.H,p.L,p.C,p.Vo,p.Va,v.MktCap,p.AdjFactor,p.UL,p.LL,p.ExRT,m.Mrgn,m.S17
                 from read_parquet(?) m left join read_parquet(?) p using(Date,Code) left join read_parquet(?) v using(Date,Code)
                 where m.Date between ? and ? and """+mask,[str(clean/'master'/nm),f,str(clean/'valuation'/nm),first,end]).df()
                if df.empty:continue
                i=self.dates.get_indexer(df.Date); j=df.Code.map(self.j).to_numpy()
                assert (i>=0).all() and not df.duplicated(['Date','Code']).any()
                good=(df.Vo>0)&(df.O>0)&(df.L>0)&df.O.between(df.L,df.H)&df.C.between(df.L,df.H)
                for n,col in zip('o h l c'.split(),'O H L C'.split()):getattr(self,n)[i,j]=df[col].where(good)
                for n,col in zip(['vol','va','cap'],['Vo','Va','MktCap']):getattr(self,n)[i,j]=df[col]
                self.factor[i,j]=df.AdjFactor.where(df.AdjFactor.gt(0),1)
                for n,col in [('up','UL'),('down','LL'),('rights','ExRT'),('margin','Mrgn'),('sector','S17')]:
                    getattr(self,n)[i,j]=pd.to_numeric(df[col],errors='coerce').fillna(0)
                self.listed[i,j]=1
            self.idx=db.execute("select Date,O,C from read_parquet(?,union_by_name=true) where Code='0000' order by Date",[files('indices')]).df().set_index('Date').reindex(self.dates)
        self.stocks=np.array([c not in ('13060','13210') for c in self.codes])
        for a in range(0,len(self.codes),100):
            ix=np.s_[:,a:a+100];sc=np.cumprod(1/self.factor[ix],axis=0);self.scale[ix]=sc
            adj=self.c[ix]*sc;self.adj[ix]=adj
            carried=pd.DataFrame(adj).ffill().to_numpy();self.mark[ix]=carried/sc
            self.logret[1:,ix[1]]=np.log(adj[1:]/carried[:-1]);self.night[1:,ix[1]]=np.log((self.o[ix]*sc)[1:]/carried[:-1])
            self.adv[ix]=pd.DataFrame(self.va[ix]).rolling(20,min_periods=19).median()
            span=(self.h[ix]-self.l[ix])*sc
            self.ibs[ix]=np.divide((self.c[ix]-self.l[ix])*sc,span,out=np.full_like(span,np.nan),where=span>0)
        self.lots={}
        for x in json.loads(lots.read_text(encoding='utf-8')):
            if x.get('verified'):self.lots.setdefault(x['code'],[]).append((x['trading_date'],x['new_lot']))
        for xs in self.lots.values():xs.sort()
    def close(self):
        for a in self.arrays:a._mmap.close()
    def eligible(self,i):return self.stocks&(self.listed[i]>0)&(self.adv[i]>=1e8)&(self.c[i]>0)
    def ibs_names(self,p):
        ix=np.flatnonzero(self.eligible(p)&(self.ibs[p]<.1))
        return [self.codes[j] for j in ix[np.argsort(-self.adv[p,ix],kind='stable')[:30]]]
    def lot(self,day,c):
        if c=='13060':return 10
        if c=='13210':return 10 if day>='2026-10-05' else 1
        if c=='18680' and '2018-09-26'<=day<='2018-10-12':return 1000
        if day>='2018-10-01':return 100
        earlier=[lot for d,lot in self.lots.get(c,[]) if d<=day]
        return earlier[-1] if earlier else 0

