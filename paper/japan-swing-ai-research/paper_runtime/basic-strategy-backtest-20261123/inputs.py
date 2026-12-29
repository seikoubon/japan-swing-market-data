"""Point-in-time price panels and filing-based monthly valuations."""

from collections import defaultdict
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CLEAN = ROOT.parent / "japan-swing-trading/data/clean"
sys.path.insert(0, str(ROOT))
from market import MARKETS, digest


def load_views(db):
    inputs = []
    for name in ("prices", "master", "indices", "financials", "valuation"):
        files = sorted((CLEAN / name).glob("*.parquet"))
        inputs.extend(files)
        db.read_parquet([str(p) for p in files], union_by_name=True).create_view(name)
        columns = {"prices": "Date,Code", "master": "Date,Code", "indices": "Date,Code",
                   "valuation": "Date,Code", "financials": "Code,DiscNo"}[name]
        if db.execute(f"SELECT 1 FROM {name} GROUP BY {columns} HAVING count(*)>1 LIMIT 1").fetchone():
            raise ValueError(f"Duplicate snapshot key: {name}")
    return inputs


def wilder(close, streak):
    """Same arithmetic seed and recurrence as japan_swing.backtest.signals.Indicators."""
    score = np.full_like(close, np.nan)
    gains, losses = np.zeros(close.shape[1]), np.zeros(close.shape[1])
    for t in range(1, len(close)):
        change = np.where(streak[t] >= 2, close[t] - close[t-1], 0)
        gain, loss = np.maximum(change, 0), np.maximum(-change, 0)
        gains = np.where(streak[t] <= 1, 0, np.where(streak[t] <= 15, gains+gain, (gains*13+gain)/14))
        losses = np.where(streak[t] <= 1, 0, np.where(streak[t] <= 15, losses+loss, (losses*13+loss)/14))
        seed = streak[t] == 15
        gains[seed] /= 14
        losses[seed] /= 14
        total = gains + losses
        rsi = np.divide(100*gains, total, out=np.full_like(total, 50), where=total>0)
        score[t] = np.where(streak[t]>=15, rsi, np.nan)
    return score


def check_rsi():
    path = ROOT.parent / "japan-swing-trading/src/japan_swing/backtest/signals.py"
    spec = spec_from_file_location("shared_indicators", path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    close = np.cumsum(np.random.default_rng(123).normal(size=180)) + 100
    reference = mod.Indicators()
    expected = [reference.update(x, x)[2]["rsi"] for x in close]
    np.testing.assert_allclose(wilder(close[:, None], np.arange(1, 181)[:, None])[:, 0],
                               np.asarray(expected, dtype=float), atol=1e-12)
    return digest(path)


def price_panel(db):
    idx = db.execute("""
        SELECT Date,O,C FROM indices WHERE Code='0000' AND O>0 AND C>0
          AND Date<>DATE '2020-10-01'
          AND EXISTS (SELECT 1 FROM master m WHERE m.Date=indices.Date)
          AND EXISTS (SELECT 1 FROM prices p WHERE p.Date=indices.Date AND p.Vo>0)
        ORDER BY Date
    """).df()
    db.register("sessions_frame", pd.DataFrame({"d": idx.Date, "s": np.arange(len(idx), dtype=np.int32)}))
    db.execute("CREATE TEMP TABLE sessions AS FROM sessions_frame")
    db.execute("""
        CREATE TEMP TABLE universe AS
        SELECT m.Code, m.Date, s, try_cast(m.S33 AS SMALLINT) sector
        FROM master m JOIN sessions ON d=m.Date
        WHERE m.Mkt IN (SELECT unnest(?)) AND m.ProdCat='011' AND right(m.Code,1)='0'
        """, [list(MARKETS)])
    codes = np.asarray([k for k, in db.execute("SELECT DISTINCT Code FROM universe ORDER BY Code").fetchall()])
    shape = (len(idx), len(codes))
    groups = {n: np.full(shape, np.nan, dtype=np.float32)
              for n in ("liq", "rsi", "r5", "r10", "r60", "r126", "r252", "distance", "range_pos", "beta")}
    ao = np.full(shape, np.nan, dtype=np.float64)
    raw_close = np.full(shape, np.nan, dtype=np.float32)
    hard = np.zeros(shape, dtype=bool)
    sectors = np.full(shape, -1, dtype=np.int16)
    actions = {}
    top_ret = idx.C.pct_change().to_numpy()
    for start in range(0, len(codes), 512):
        batch = codes[start:start+512]
        q = db.execute("""
            SELECT p.Code, d.s, u.s IS NOT NULL AS member, coalesce(u.sector,-1) sector,
                   p.O,p.H,p.L,p.C,p.Va,p.Vo,p.AdjFactor,coalesce(p.ExRT,'')='3' rights
            FROM prices p JOIN sessions d ON d.d=p.Date
            LEFT JOIN universe u USING(Code,s)
            WHERE p.Code IN (SELECT unnest(?))
        """, [batch.tolist()]).fetchnumpy()
        ij = q["s"], np.searchsorted(batch, q["Code"])
        model_shape = (shape[0], len(batch))
        def dense(name, dtype=float, fill=np.nan):
            result = np.full(model_shape, fill, dtype=dtype)
            result[ij] = q[name].filled(fill) if np.ma.isMaskedArray(q[name]) else q[name]
            return result
        raw = dense("C")
        fac, vol, bad = dense("AdjFactor"), dense("Vo"), dense("rights", bool, False)
        bad |= (raw>0) & (~np.isfinite(fac) | (fac<=0))
        actual = np.isfinite(fac) & (fac>0) & (fac!=1) & ~bad
        for j, code in enumerate(batch):
            locs = np.flatnonzero(actual[:, j] | bad[:, j])
            if locs.size:
                actions[code] = [(idx.Date.iloc[t], float(fac[t, j]) if actual[t, j] else None)
                                 for t in locs]
        mult = np.cumprod(np.where(actual, fac, 1.0), axis=0)
        o, lo, hi = dense("O"), dense("L"), dense("H")
        trade = (raw>0) & (vol>0) & (o>0) & ~bad
        valid = trade & (lo>0) & (hi>=lo) & dense("member", bool, False)
        close = np.where(valid, raw/mult, np.nan)
        streak = np.zeros(model_shape, dtype=np.int16)
        streak[0] = valid[0]
        for t in range(1, len(idx)):
            streak[t] = np.where(valid[t], streak[t-1]+1, 0)
        block = np.s_[:, start:start+len(batch)]
        ao[block], raw_close[block] = np.where(trade, o/mult, np.nan), raw
        hard[block], sectors[block] = bad, dense("sector", np.int16, -1)
        va = dense("Va")
        groups["liq"][block] = pd.DataFrame(np.where(valid & (va>0), va, np.nan)).rolling(20).median()
        groups["rsi"][block] = wilder(close, streak)
        for n in (5, 10, 60, 126, 252):
            groups[f"r{n}"][n:, start:start+len(batch)] = np.where(
                streak[n:]>n, close[n:]/close[:-n]-1, np.nan)
        bottom = pd.DataFrame(np.where(valid, lo/mult, np.nan)).rolling(252).min().to_numpy()
        top = pd.DataFrame(np.where(valid, hi/mult, np.nan)).rolling(252).max().to_numpy()
        groups["distance"][block] = close/bottom-1
        groups["range_pos"][block] = np.divide(close-bottom, top-bottom,
                                               out=np.full_like(close,np.nan), where=top>bottom)
        r = np.vstack((np.full((1,len(batch)), np.nan), close[1:]/close[:-1]-1))
        mean = pd.DataFrame(r).rolling(252).mean().to_numpy()
        cross = pd.DataFrame(r*top_ret[:,None]).rolling(252).mean().to_numpy()
        mr = pd.Series(top_ret).rolling(252)
        groups["beta"][block] = (cross-mean*mr.mean().to_numpy()[:,None])/mr.var(ddof=0).to_numpy()[:,None]
        print(f"prices {start+len(batch)}/{len(codes)}", flush=True)
    assert np.nanmin(ao)>0 and idx.Date.is_monotonic_increasing
    return idx, codes, ao, raw_close, hard, sectors, groups, actions


def info(docs, decision):
    """Use first-known publication time and the relevant fiscal target, not historical valuation."""
    docs = [a for a in docs if a.DiscDate < decision]
    periods = [a for a in docs if a.filing and pd.notna(a.CurPerEn) and a.CurPerEn<a.DiscDate]
    annual = [a for a in periods if a.annual and pd.notna(a.CurFYSt)
              and 350<=(a.CurPerEn-a.CurFYSt).days<=380]
    annual_rank = lambda a: (a.CurPerEn, a.consolidated, a.DiscDate, a.clock, a.DiscNo)
    last = max(annual, key=annual_rank, default=None)
    usable = [a for a in periods if (decision-a.CurPerEn).days<=500]
    book = max((a for a in usable if np.isfinite(a.BPS)), key=annual_rank, default=None)
    shares = max((a for a in usable if np.isfinite(a.ShOutFY) and a.ShOutFY>0),
                 key=annual_rank, default=None)
    if last is None or (decision-last.CurPerEn).days>500:
        return book, shares, None, None, None
    first = last.CurPerEn + pd.Timedelta(days=1)
    eps, divs = [], []
    for a in docs:
        nxt = a.annual and pd.notna(a.NxtFYEn) and a.CurFYEn==last.CurPerEn
        if nxt:
            start, end = a.NxtFYSt if pd.notna(a.NxtFYSt) else first, a.NxtFYEn
            ee, dd = a.NxFEPS, a.NxFDivAnn
            ii, ff = a.NxFDiv2Q, a.NxFDivFY
        elif not a.annual:
            start, end = a.CurFYSt, a.CurFYEn
            ee, dd = a.FEPS, a.FDivAnn
            ii, ff = a.FDiv2Q if np.isfinite(a.FDiv2Q) else a.Div2Q, a.FDivFY
        else:
            continue
        if pd.isna(start) or pd.isna(end) or start!=first or not 350<=(end-start).days<=380 or (decision-end).days>120:
            continue
        rec = (a.DiscDate, a.clock, a.consolidated, a.DiscNo, start, dd, ii, ff)
        if nxt or (a.filing and not (last.consolidated and not a.consolidated)) or a.DocType=="EarnForecastRevision":
            eps.append((a.DiscDate, a.clock, a.consolidated, a.DiscNo, start, ee))
        if nxt or (a.filing and not (last.consolidated and not a.consolidated)) or a.DocType=="DividendForecastRevision" or np.isfinite(dd):
            divs.append(rec)
    order = lambda z: (z[0],z[1],z[2],z[3])
    return book, shares, last, max(eps, key=order, default=None), max(divs,key=order,default=None)


def monthly_values(db, idx, codes, raw, liq, actions, months):
    fields = """Code,DiscDate,DiscNo,coalesce(DiscTime,'') clock,DocType,
       contains(DocType,'FinancialStatements') filing,starts_with(DocType,'FYFinancialStatements') annual,
       contains(DocType,'_Consolidated_') consolidated, CurPerEn,CurFYSt,CurFYEn,NxtFYSt,NxtFYEn,
       BPS,ShOutFY,ROE,coalesce(ShEq,Eq) equity,FEPS,NxFEPS,FDivAnn,NxFDivAnn,FDiv2Q,FDivFY,Div2Q,
       NxFDiv2Q,NxFDivFY"""
    docs = defaultdict(list)
    for a in db.execute(f"SELECT {fields} FROM financials WHERE NOT contains(DocType,'REIT') ORDER BY Code,DiscDate,clock,DiscNo").df().itertuples(index=False):
        docs[a.Code].append(a)
    answer = []
    for t in months:
        date = idx.Date.iloc[t]
        for j in np.flatnonzero(liq[t]>=1e8):
            code = codes[j]
            prev = docs.get(code, [])
            book, shares, last, eps, div = info(prev, date)
            acts = [(d,f) for d,f in actions.get(code,[]) if d<=date]
            close = raw[t,j]
            pbr = per = roe = cap = dy = np.nan
            eq_bad = forecast_bad = False
            flags = []
            if book and book.BPS>0 and not any(d>book.CurPerEn for d,_ in acts):
                pbr = close/book.BPS
            if shares:
                after = [f for d,f in acts if d>shares.CurPerEn]
                if None not in after:
                    cap = close*shares.ShOutFY/np.prod(after)/1e6
            if last and np.isfinite(last.equity):
                eq_bad = last.equity<=0
                if not eq_bad:
                    roe = last.ROE
            if eps and np.isfinite(eps[5]) and not any(d>=eps[4] for d,_ in acts):
                forecast_bad = eps[5]<=0
                if not forecast_bad:
                    per = close/eps[5]
            if div and np.isfinite(div[5]) and div[5]>=0:
                if any(d>=div[4] for d,_ in acts):
                    flags.append("split")
                elif np.isfinite(div[6]) and np.isfinite(div[7]) and abs(div[5]-div[6]-div[7])>0.05:
                    flags.append("components_conflict")
                else:
                    dy = div[5]/close
            answer.append((t,j,code,date,pbr,per,cap,roe,dy,forecast_bad,eq_bad,
                           book.DiscDate if book else pd.NaT, shares.DiscDate if shares else pd.NaT,
                           last.DiscDate if last else pd.NaT,eps[0] if eps else pd.NaT,
                           div[0] if div else pd.NaT,"|".join(flags)))
    result = pd.DataFrame(answer, columns=["t","j","code","decision","pbr","per","cap","roe","dy",
        "forecast_bad","equity_bad","book_release","shares_release","roe_release","eps_release","div_release","div_exclusion"])
    for col in ("book_release","shares_release","roe_release","eps_release","div_release"):
        assert (result[col].dropna()<result.loc[result[col].notna(),"decision"]).all()
    return result
