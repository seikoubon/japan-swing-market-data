"""Rebuild the point-in-time features from the locally synchronized canonical clean partitions."""
from collections import Counter
from itertools import groupby
import importlib.util
import duckdb
from core import *

DER=HERE/"inputs/derived"
KINDS=("valuation","short_sales","financials","prices","master","calendar","indices")
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
def db():
    con=duckdb.connect(config={"threads":3,"memory_limit":"2GB"})
    for kind in KINDS:
        con.read_parquet(str(DATA/"clean"/kind/"*.parquet"),union_by_name=True).create_view(kind)
    return con
def days(con):
    return [str(r[0]) for r in con.execute("SELECT Date FROM calendar WHERE HolDiv IN ('1','2') ORDER BY Date").fetchall()]
def coverage(con):
    remote=read(DATA/".remote.json")["files"]; hashes={}; records=[]
    for kind in KINDS:
        col="DiscDate" if kind in ("short_sales","financials") else "Date"
        part=con.execute(f"select strftime({col},'%Y-%m'),min({col}),max({col}),count(distinct {col}),count(*) from {kind} group by 1 order by 1").fetchall()
        per={p[0]:p[1:] for p in part}
        for month in pd.period_range('2016-11',max(per),freq='M').astype(str):
            p=DATA/"clean"/kind/(month+".parquet");key=p.relative_to(DATA).as_posix()
            if not p.is_file() or key not in remote:raise ValueError(f"Missing source partition/manifest entry {kind} {month}")
            h=sha(p)
            if h!=remote[key]:raise ValueError(f"Local source differs from remote manifest: {kind} {month}")
            hashes[key]=h
            lo,hi,n,rows=per.get(month,("", "",0,0));records.append(dict(source=kind,month=month,first=str(lo),last=str(hi),days=n,rows=rows,status="covered" if rows else "covered_no_records",sha256=h))
    csv(pd.DataFrame(records),DER/"coverage.csv");save(DER/"manifest.json",dict(verified_utc=now(),files=hashes))
def features(con):
    DER.mkdir(parents=True,exist_ok=True)
    annual_fn=module("fiscal",ROOT/"paper_runtime/overnight-search-20261118/features.py").annual_snapshots
    extra=module("extra",ROOT/"paper_runtime/candidate-search-i-20261119/pit_features.py").annual_extra
    short_fn=module("short_events",ROOT/"paper_runtime/candidate-search-ab-20261119/pit_features.py").normalize
    from sessions import extended
    observed=days(con);cal=extended(observed);starts=[i for i in range(2,len(cal)) if cal[i][:7]!=cal[i-1][:7] and cal[i]>='2022-01-01' and cal[i-2]<=observed[-1]]
    monthends=[cal[i-1] for i in starts]; vals=pd.DataFrame({"day":[cal[i-2] for i in starts]})
    cols='Code,DocType,CurPerType,DiscTime,DiscNo,_row_hash,NP,CFO,CFI,CFF,OP,Sales,TA,Eq,CashEq,TrShFY,ShOutFY,DivTotalAnn,ChgByASRev,ChgNoASRev,ChgAcEst,RetroRst,MatChgSub,SigChgInC'.split(',')
    cols += [f'cast({k} as varchar) {k}' for k in ('DiscDate','CurFYSt','CurFYEn','CurPerSt','CurPerEn')]
    r=con.execute('select '+','.join(cols)+" from financials where DiscDate>=DATE '2018-01-01'")
    keys=[v[0] for v in r.description]; rows=[dict(zip(keys,v)) for v in r.fetchall()];index={v['_row_hash']:v for v in rows}
    annual=annual_fn(rows,monthends)
    for v in annual:
        v['cfo_positive']=extra(index[v['row_hash']],index.get(v['previous_hash']))['cfo_positive']
    csv(pd.DataFrame(annual)[['decision','Code','publication','row_hash','cfo_positive']],DER/'annual.csv.gz')
    del rows,index,annual
    con.register('dates_wanted',vals)
    cap=con.execute('select cast(Date as varchar) as day, Code, MktCap from valuation join dates_wanted on Date=cast(day as date)').df()
    assert not cap.duplicated(['day','Code']).any()
    csv(cap,DER/'valuation.csv.gz')
    filing=con.execute("select distinct Code,cast(DiscDate as varchar) publication from financials where contains(DocType,'FinancialStatements') and DiscDate>=DATE '2021-01-01'").df()
    csv(filing,DER/'filings.csv.gz')
    fields='Code,SSName,FundName,DICName,Notes,PrevRptRatio,ShrtPosToSO,_row_hash'
    cur=con.execute('select '+fields+','+','.join(f'cast({k} as varchar) {k}' for k in ['CalcDate','PrevRptDate','DiscDate'])+' from short_sales order by Code')
    keys=[v[0] for v in cur.description]
    def stream():
        while chunk:=cur.fetchmany(10000):
            for row in chunk:yield dict(zip(keys,row))
    hits=[];by_month=Counter()
    for code,part in groupby(stream(),lambda r:r['Code']):
        sample=list(part)
        for r in sample:by_month[code,r['DiscDate'][:7]]+=1
        events,_=short_fn(sample)
        for e in events:
            if e['valid'] and e['current_ratio']-e['previous_ratio']>=.002:
                hits.append([code,e['publication'],e['calc'],e['previous_ratio'],e['current_ratio'],e['event_id']])
    csv(pd.DataFrame(hits,columns=['Code','publication','calc','previous_ratio','current_ratio','event_id']),DER/'short-increases.csv.gz')
    csv(pd.DataFrame([(c,m,n) for (c,m),n in by_month.items()],columns=['Code','month','publications']),DER/'short-publication-counts.csv.gz')
    save(DER/'features.json',dict(manifest_sha=sha(DATA/'.remote.json'),observed_through=observed[-1],built_utc=now(),published_increases=len(hits)))
    print('published increases',len(hits),'issuer-months with publications',len(by_month),flush=True)
if __name__=='__main__':
    import sys
    c=db()
    if '--coverage' in sys.argv:coverage(c)
    else:features(c)

