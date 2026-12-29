"""Frozen all-pairs screens on the common local J-Quants snapshot."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "paper_runtime/basic-strategy-backtest-remaining-20261123/indicators.py"
spec = spec_from_file_location("pair_original_indicators", RULES)
indicators = module_from_spec(spec)
spec.loader.exec_module(indicators)
moving, smooth, safe_ratio = indicators.moving, indicators.smooth, indicators.safe_ratio

ORIGINAL = {"A08":5, "A09":5, "H04":5, "SW-020":10}
RANKED_GROUPS = {"BS07":"low", "D04":"high", "D05":"low"}
STRATEGIES = {**ORIGINAL, **dict.fromkeys(RANKED_GROUPS, 5), "SW-015":20}
MARKETS = ("0111", "0112", "0113", "0101", "0102", "0104", "0106", "0107")


def paths(data, name, through):
    return [str(p) for p in sorted((data/"clean"/name).glob("*.parquet")) if p.stem<=through[:7]]


def make_views(db,data,through):
    for name in ("prices","master","indices"):
        db.read_parquet(paths(data,name,through),union_by_name=True).create_view(name)
    # All source rows reachable by the screen stop at the previous decision day.
    db.execute("""
        CREATE TEMP TABLE sessions AS SELECT i.Date,(row_number() OVER(ORDER BY i.Date)-1)::INTEGER s
        FROM indices i WHERE i.Code='0000' AND i.O>0 AND i.C>0 AND i.Date<=?::DATE
        AND i.Date<>DATE '2020-10-01'
        AND EXISTS(SELECT 1 FROM master m WHERE m.Date=i.Date)
        AND EXISTS(SELECT 1 FROM prices p WHERE p.Date=i.Date AND p.Vo>0)
    """,[through])
    db.execute("""
        CREATE TEMP TABLE universe AS SELECT m.Code,m.Date,s
        FROM master m JOIN sessions USING(Date)
        WHERE m.Mkt IN (SELECT unnest(?)) AND m.ProdCat='011' AND right(m.Code,1)='0'
    """,[list(MARKETS)])


def macd_cross(close, targets):
    total=np.zeros((3,close.shape[1]))
    counts=np.zeros(total.shape,dtype=np.int16)
    prior=np.full(close.shape[1],np.nan)
    selected={}
    for i, values in enumerate(close):
        fast=smooth(total[0],counts[0],values,12,2/13)
        slow=smooth(total[1],counts[1],values,26,2/27)
        macd=fast-slow
        hist=macd-smooth(total[2],counts[2],macd,9,2/10)
        if i in targets:
            selected[i]=(hist>0)&(prior<=0)
        prior=hist
    return selected


def screens(data, targets):
    """Return one shared ranked list per strategy and decision date."""
    targets=sorted(set(targets))
    horizon=targets[-1]
    with duckdb.connect(config={"threads":4,"memory_limit":"1650MB"}) as db:
        make_views(db,data,horizon)
        dates=[d for d, in db.execute("SELECT Date::varchar FROM sessions ORDER BY s").fetchall()]
        if not dates or dates[-1]!=horizon or any(day not in dates for day in targets):
            raise ValueError(f"株価・銘柄マスター・TOPIXの共通日付に {horizon} がありません")
        if db.execute("SELECT 1 FROM universe GROUP BY Date,Code HAVING count(*)>1 LIMIT 1").fetchone():
            raise ValueError("銘柄マスターのキーが重複しています")
        positions={dates.index(d):j for j,d in enumerate(targets)}
        codes=np.array([c for c, in db.execute("SELECT DISTINCT Code FROM universe ORDER BY Code").fetchall()])
        shape=len(targets),len(codes)
        ranked={sid:np.zeros(shape,dtype=bool) for sid in STRATEGIES}
        state={key:np.full(shape,np.nan,dtype=dtype) for key,dtype in
               (("ret1",float),("ret20",float),("liq",np.float32),("raw",np.float32))}
        scores={sid:np.full(shape,np.nan,dtype=np.float32) for sid in RANKED_GROUPS}
        for offset in range(0,len(codes),512):
            block=codes[offset:offset+512]
            rows=db.execute("""
                SELECT p.Code,d.s,u.s IS NOT NULL AS member,p.O,p.H,p.L,p.C,p.Vo,p.Va,p.AdjFactor,
                       coalesce(p.ExRT,'')='3' rights
                FROM prices p JOIN sessions d USING(Date) LEFT JOIN universe u USING(Code,s)
                WHERE p.Code IN (SELECT unnest(?))
            """,[block.tolist()]).fetchnumpy()
            indices=rows["s"],np.searchsorted(block,rows["Code"])
            if len(np.unique(indices[0]*len(block)+indices[1]))!=len(rows["s"]):
                raise ValueError("株価のキーが重複しています")

            def dense(key,dtype=float,empty=np.nan):
                result=np.full((len(dates),len(block)),empty,dtype=dtype)
                values=rows[key]
                result[indices]=values.astype(dtype).filled(empty) if np.ma.isMaskedArray(values) else values
                return result

            o,h,l,c,vol,va,factor=[dense(k) for k in ("O","H","L","C","Vo","Va","AdjFactor")]
            rights=dense("rights",bool,False)
            member=dense("member",bool,False)
            basis=np.cumprod(np.where((factor>0)&~rights,factor,1),axis=0)
            valid=member&(c>0)&(o>0)&(vol>0)&(l>0)&(h>=l)&(factor>0)&~rights
            op,high,low,close=[np.where(valid,a/basis,np.nan) for a in (o,h,l,c)]
            macd=macd_cross(close,positions)
            section=slice(offset,offset+len(block))
            for t,row in positions.items():
                liq=moving(np.where(valid[t-19:t+1]&(va[t-19:t+1]>0),va[t-19:t+1],np.nan),20,"median")[-1]
                state["liq"][row,section]=liq
                state["raw"][row,section]=c[t]
                state["ret1"][row,section]=close[t]/close[t-1]-1
                state["ret20"][row,section]=close[t]/close[t-20]-1
                # Preserve the original float32 threshold comparisons and windows.
                gap=np.asarray(op[t]/close[t-1]-1,dtype=np.float32)
                ranked["H04"][row,section]=gap<=-.01
                ranked["A09"][row,section]=macd[t]
                roof=moving(high[t-20:t],20,"max")[-1]
                floor=moving(low[t-20:t],20,"min")[-1]
                ranked["A08"][row,section]=np.isfinite(roof)&np.isfinite(close[t])&(close[t]<floor)
                ranked["SW-015"][row,section]=(close[t]/close[t-60]-1>0)&(close[t]/close[t-5]-1<0)
                lowest=moving(low[t-251:t+1],252,"min")[-1]
                scores["BS07"][row,section]=safe_ratio(close[t],lowest)-1
                width=safe_ratio(high[t-20:t+1]-low[t-20:t+1],close[t-21:t])
                scores["D04"][row,section]=safe_ratio(width[-1],moving(width[:-1],20,"median")[-1])
                returns=safe_ratio(close[t-251:t+1],close[t-252:t])-1
                scores["D05"][row,section]=safe_ratio(moving(returns[-20:],20,"std")[-1],
                                                      moving(returns,252,"std")[-1])
        output={}
        for row,day in enumerate(targets):
            ret1=state["ret1"][row]
            ret20=state["ret20"][row]
            breadth=np.nansum(np.where(np.isfinite(ret1),ret1>0,np.nan))/np.isfinite(ret1).sum()
            mean=np.nansum(ret20)/np.isfinite(ret20).sum()
            ranked["SW-020"][row]=(breadth>.5)&(ret20-mean<0)
            liquid=state["liq"][row]>=1e8
            for sid,side in RANKED_GROUPS.items():
                score=scores[sid][row]
                eligible=np.flatnonzero(liquid&np.isfinite(score))
                count=len(eligible)//5
                if count:
                    ordered=eligible[np.argsort(score[eligible],kind="stable")]
                    ranked[sid][row,ordered[:count] if side=="low" else ordered[-count:]]=True
            choices={}
            for sid,selected in ranked.items():
                ix=np.flatnonzero(selected[row]&liquid)
                order=ix[np.lexsort((ix,-state["liq"][row,ix]))]
                choices[sid]=[[str(codes[j]),float(state["liq"][row,j]),float(state["raw"][row,j])] for j in order]
            output[day]={"decision_date":day,"breadth":float(breadth),"market_return20_mean":float(mean),
                         "ranks":choices}
    return output
