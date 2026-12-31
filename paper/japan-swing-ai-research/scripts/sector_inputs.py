"""Industry inputs shared by the five paper books. No IO, broker or future prices."""
from itertools import zip_longest
import numpy as np
import pandas as pd

FIELDS = ("Code DiscDate DiscTime DiscNo DocType CurPerType CurPerSt CurPerEn CurFYSt CurFYEn "
          "Sales OP MatChgSub SigChgInC RetroRst ChgNoASRev").split()


def events(frame, codes, dates, hour="21:00"):
    x = frame[FIELDS].copy()
    if x.DiscNo.isna().any() or not x.DiscNo.is_unique:
        raise ValueError("ambiguous disclosure vintage")
    x["i"] = pd.Index(codes).get_indexer(x.Code)
    x = x.loc[(x.i >= 0) & x.DocType.str.contains("FinancialStatements") &
              ~x.DocType.str.endswith("_REIT")].copy()
    x["pub"] = pd.to_datetime(x.DiscDate.astype(str) + " " + x.DiscTime.astype(str),format="ISO8601")
    if x.pub.isna().any():
        raise ValueError("missing publication time")
    x["ym"] = x.CurPerEn.dt.year * 12 + x.CurPerEn.dt.month
    x["amb"] = x.duplicated(["i", "ym", "pub"], keep=False)
    x["q"] = x.CurPerType.map({"1Q":1,"2Q":2,"3Q":3,"FY":4})
    a = (x.dropna(subset=["q"]).sort_values(["pub","DiscNo"])
         .drop_duplicates(["i","ym"]).reset_index(drop=True))
    a["basis"] = a.DocType.str.split("_", n=1).str[-1]
    ok = ((a.CurFYEn-a.CurFYSt).dt.days.between(360,370) & a.CurFYSt.eq(a.CurPerSt) &
          ((a.CurPerEn-a.CurFYSt).dt.days+1-91.31*a.q).abs().le(9) &
          (a.q.ne(4)|a.CurPerEn.eq(a.CurFYEn)) & a.DocType.str[:2].eq(a.CurPerType) &
          ~a.amb & ~a[["MatChgSub","SigChgInC","RetroRst","ChgNoASRev"]].eq("true").any(axis=1) &
          a.basis.str.split("_").str[-1].isin(["JP","IFRS","US"]))
    index = pd.MultiIndex.from_frame(a[["i","ym"]])
    def lag(n, values):
        ix = index.get_indexer(pd.MultiIndex.from_arrays([a.i,a.ym-n*3]))
        p = a.iloc[ix].reset_index(drop=True)
        valid = ((ix>=0) & ok & ok.iloc[ix].reset_index(drop=True) & (p.pub<a.pub) &
                 ((a.q-p.q-n)%4==0) & p.basis.eq(a.basis))
        if n==4:
            valid &= (a.CurPerEn-p.CurPerEn).dt.days.between(358,372)
        return values.iloc[ix].reset_index(drop=True).where(valid)
    prior = lag(4,a.OP)
    scale = np.maximum(np.maximum(prior.abs(),1e6),lag(4,a.Sales).abs().fillna(0)*.005)
    a["og"] = (a.OP.where(ok)-prior)/scale
    a["acc"] = a.og-lag(1,a.og)
    a["d"] = (pd.DatetimeIndex(dates)+pd.Timedelta(hour+":00")).searchsorted(a.pub,side="right")
    return a.loc[a.d<len(dates),["i","ym","d","pub","og","acc"]].sort_values(["d","i","ym"]).reset_index(drop=True)


def rank(d, sectors, close, liq, momentum, current, previous):
    valid = current.n >= 5
    old = previous.up.where(previous.n >= 5)
    raw = {"A":current.acc.where(valid), "B":(current.up-old).where(valid),
           "C":-pd.Series(momentum).groupby(sectors).mean().reindex(current.index).where(valid)}
    result, weights, chosen = {}, {}, {}
    for arm, values in raw.items():
        u = values.dropna()
        weights[arm] = max(.1,(u.nlargest(3).mean()-u.median())/u.std()) if len(u)>3 and u.std()>0 else 1.
        if arm=="C":
            u = u.map(lambda v:float(format(v,".8g")))
        chosen[arm] = list(map(int,u.sort_values(ascending=False,kind="stable").index[:3]))
        columns = []
        for sector in chosen[arm]:
            ids = np.flatnonzero((sectors==sector) & (close>0) & (liq>0))
            columns.append(ids[np.argsort(-liq[ids],kind="stable")[:30]])
        result[arm] = [int(i) for row in zip_longest(*columns) for i in row if i is not None][:30]
    return dict(day=int(d),sectors=chosen,picks=result,weights={k:float(v/sum(weights.values())) for k,v in weights.items()})


def aggregate(f, sectors, d, ids):
    r = ids[(ids>=0) & (f["d"][ids]>d-60) & (sectors>0)]
    if (f["d"][r]>d).any():
        raise ValueError("future statement")
    og = f["og"][r]
    z = pd.DataFrame(dict(sector=sectors[f["i"][r]],acc=f["acc"][r],
                          up=np.where(np.isfinite(og),og>0,np.nan)))
    return z.groupby("sector").agg(n=("up","count"),up=("up","mean"),acc=("acc","median"))


def select(frame, dates, codes, data, nights, cutoff="21:00"):
    if not nights:
        return {}
    if min(nights)<119 or max(nights)>=len(dates):
        raise ValueError("insufficient market history")
    f = events(frame,codes,dates,cutoff)
    table = {k:f[k].to_numpy() for k in ["i","d","og","acc"]}
    last = np.full(len(codes),-1,dtype=int)
    required = sorted(set(nights) | {d-60 for d in nights})
    blocks, result, cursor = {}, {}, 0
    for d in required:
        end = table["d"].searchsorted(d,side="right")
        np.maximum.at(last,table["i"][cursor:end],np.arange(cursor,end))
        cursor = end
        blocks[d] = aggregate(table,data["S33"][d],d,last)
        if d not in nights:
            continue
        c = data["C"]
        r = slice(d-59,d+1)
        ex = data["ExRT"][r]
        adj = data["AdjFactor"][r]
        factors = np.where(np.isfinite(adj)&(ex!=3),adj,1.)
        if (factors<=0).any():
            raise ValueError("invalid split")
        with np.errstate(invalid="ignore",divide="ignore"):
            mom = c[d]/c[d-60]*np.exp(-np.log(factors).sum(axis=0))-1.
        mom[(ex==3).any(axis=0)|(c[d-60]<=0)|(c[d]<=0)] = np.nan
        v = data["Va"][d-19:d+1]
        enough = np.isfinite(v).sum(axis=0)>=15
        liq = np.zeros(len(codes))
        liq[enough] = np.nanmedian(v[:,enough],axis=0)
        result[d] = rank(d,data["S33"][d],c[d],liq,mom,blocks[d],blocks[d-60])
    return result
