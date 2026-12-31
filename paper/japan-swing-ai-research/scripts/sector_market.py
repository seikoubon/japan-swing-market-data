"""Load the already verified clean projection. Does not initiate market requests."""
from pathlib import Path
import hashlib
from datetime import date
import numpy as np
import pandas as pd
from research_workspace import temporary_duckdb
from sector_inputs import select,FIELDS
from sector_session import COLUMNS,ACCOUNTS


def files(clean,kind,first,last,manifest):
    result=[]
    for period in pd.period_range(first[:7],last[:7],freq="M"):
        path=Path(clean)/kind/(str(period)+".parquet")
        key="clean/"+kind+"/"+path.name
        if not path.is_file() or key not in manifest:
            raise ValueError("missing clean partition")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=manifest[key]:
                raise ValueError("unverified clean partition")
        result.append(str(path))
    return result


def load_friday(clean,day,calendar,manifest,*,schema=None):
    if day not in calendar or date.fromisoformat(day).weekday()!=4:
        raise ValueError("not a trading Friday")
    j=calendar.index(day)
    if j<120 or calendar!=sorted(set(calendar)):
        raise ValueError("insufficient calendar")
    dates=calendar[j-120:j+1]
    first=dates[0]
    # Include a full prior year and prior quarter plus reporting lag before the earliest of the 120 days.
    begin=(pd.Timestamp(first)-pd.DateOffset(months=24)).strftime("%Y-%m-01")
    if schema is not None:
        from paper_requirements import verify_access
        for key in ACCOUNTS:
            for ds in ("financials","master","prices"):
                verify_access(key,ds,(begin if ds=="financials" else first)[:7],COLUMNS[ds],schema=schema)
    with temporary_duckdb(threads=2,memory_limit="520MB") as db:
        for kind in ("prices","master","financials"):
            path=files(clean,kind,begin if kind=="financials" else first,day,manifest)
            db.read_parquet(path,union_by_name=True).create_view(kind)
        f=db.execute("select "+",".join(FIELDS)+",_row_hash from financials where DiscDate between ? and ? order by DiscDate,DiscTime,DiscNo",[begin,day]).df()
        q=db.execute("""select Date, Code, C, Va, AdjFactor, ExRT,
            if(ProdCat='011' and right(Code,1)='0',S33,'0') S33 from master join prices using(Date,Code)
            where Date between ? and ? order by Date,Code""",[first,day]).df()
        counts={k:int(db.execute("select count(*) from "+k+" where Date=?",[day]).fetchone()[0]) for k in ("master","prices")}
    if q.duplicated(["Date","Code"]).any() or f.DiscNo.duplicated().any():
        raise ValueError("ambiguous versions")
    codes=np.unique(q.Code.to_numpy(str))
    d=pd.DatetimeIndex(dates).get_indexer(q.Date)
    i=pd.Index(codes).get_indexer(q.Code)
    if set(d)!=set(range(121)) or counts["prices"]!=counts["master"] or (d==120).sum()!=counts["prices"]:
        raise ValueError("mismatched trading sessions")
    inputs={}
    for key in ("C","Va","AdjFactor","ExRT","S33"):
        v=pd.to_numeric(q[key],errors="raise")
        categorical=key in ("ExRT","S33")
        a=np.full((121,len(codes)),0 if categorical else np.nan,dtype=int if categorical else float)
        a[d,i]=v.fillna(0) if categorical else v
        inputs[key]=a
    current=f.loc[f.DiscDate==pd.Timestamp(day)]
    counts["financials"]=len(current)
    rows={}
    for disc,when,h in current[["DiscNo","DiscTime","_row_hash"]].itertuples(index=False,name=None):
        if not h or not when:
            raise ValueError("incomplete disclosure")
        rows[str(disc)]=dict(hash=h,published=pd.Timestamp(day+" "+when,tz="Asia/Tokyo").isoformat())
    def compute():
        result=select(f,dates,codes,inputs,{120})[120]
        result["picks"]={arm:[str(codes[k]) for k in picks] for arm,picks in result["picks"].items()}
        result["day"]=j
        return result
    return rows,counts,compute
