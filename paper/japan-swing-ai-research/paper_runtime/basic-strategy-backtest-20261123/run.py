"""Run the eleven frozen basket tests with the existing J-Quants snapshot."""

import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

from inputs import CLEAN, digest, check_rsi, load_views, price_panel, monthly_values

OUT = Path(__file__).resolve().parent
STUDIES = [
    ("BS01","低PBR","pbr",0,"low"),
    ("BS02","低予想PER","per",0,"low"),
    ("BS03","時価総額","cap",0,"low"),
    ("BS04","高実績ROE","roe",0,"high"),
    ("BS05","高予想配当利回り","dy",0,"high"),
    ("BS06","RSI14","rsi",5,"low"),
    ("BS07","52週安値への接近","distance",5,"low"),
    ("BS08","市場ベータ","beta",0,"low"),
    ("BS09","10日モメンタム","r10",5,"high"),
    ("BS10","60日モメンタム","r60",10,"high"),
    ("BS11","252日モメンタム","r252",0,"high"),
]
CORE = ("low","middle","high")
START = pd.Timestamp("2017-01-01")


def rank_split(score, blocks=None, min_names=5):
    eligible = np.flatnonzero(np.isfinite(score))
    result = {k: [] for k in CORE}
    labels = np.zeros(len(score), dtype=int) if blocks is None else blocks
    for label in np.unique(labels[eligible]):
        if label == -1:
            continue
        group = eligible[labels[eligible]==label]
        if len(group)<min_names:
            continue
        ids = group[np.argsort(score[group],kind="stable")]
        n = len(ids)
        p20, p40, p60 = n//5, n*2//5, n*3//5
        for key, pick in zip(CORE, (ids[:p20], ids[p40:p60], ids[-p20:])):
            result[key].extend(pick.tolist())
    return {k:np.array(a,dtype=int) for k,a in result.items()}


def strata(value, number, blocks=None):
    labels = np.full(len(value), -1, dtype=int)
    areas = np.zeros(len(value), dtype=int) if blocks is None else blocks
    for area in np.unique(areas[np.isfinite(value)]):
        if area == -1:
            continue
        ids = np.flatnonzero((areas==area)&np.isfinite(value))
        ranked = ids[np.argsort(value[ids],kind="stable")]
        labels[ranked] = area*number+np.arange(len(ranked))*number//len(ranked)
    return labels


def method(f, t, score, eligible, sectors, panel, ledger, fset):
    score = np.where(eligible, score, np.nan)
    if f=="rsi":
        return {"main":{"low":np.flatnonzero(score<=30),
                        "middle":np.flatnonzero((score>30)&(score<70)),
                        "high":np.flatnonzero(score>=70)}}
    arms = {"main":rank_split(score)}
    if f=="pbr":
        arms["sector"] = rank_split(score, sectors[t], 10)
    if f=="cap":
        liq_blocks = strata(np.where(np.isfinite(score),panel["liq"][t],np.nan),5)
        arms["liquidity_quintiles"] = rank_split(score, liq_blocks)
    if f=="distance":
        arms["range_position"] = rank_split(np.where(np.isfinite(score),panel["range_pos"][t],np.nan))
        arms["sector"] = rank_split(score, sectors[t], 10)
        blocks = strata(np.where(np.isfinite(score),panel["r126"][t],np.nan),3,sectors[t])
        arms["sector_and_halfyear"] = rank_split(score, blocks,10)
    if f=="beta" and t>=20:
        regime = "market_up20" if ledger[t]>ledger[t-20] else "market_down20"
        arms[regime] = arms["main"]
    if f in ("per","roe"):
        blocked = fset["forecast_bad" if f=="per" else "equity_bad"]
        arms["main"]["nonpositive"] = np.flatnonzero(eligible & blocked)
        arms["main"]["missing"] = np.flatnonzero(eligible & ~blocked & ~np.isfinite(score))
    return arms


def trades(prices, bad, idx, a, b, picks, units):
    px = prices[a:b+1,picks].copy()
    entered = np.isfinite(px[0])
    frozen = np.maximum.accumulate(bad[a:b+1,picks],axis=0)
    valid = np.isfinite(px) & ~frozen & entered
    loc = np.maximum.accumulate(np.where(valid,np.arange(len(px))[:,None],0),axis=0)
    last = np.take_along_axis(px, loc, axis=0)
    rel = np.divide(last,px[0],out=np.ones_like(last),where=entered)
    book = rel.mean(axis=1)
    bm = 1 + entered.mean() * (idx[a:b+1]/idx[a]-1)
    assert np.isfinite(book).all() and np.isfinite(bm).all()
    pnl = (rel[-1]-1)[entered] / len(picks)
    return (book[1:]/book[:-1]-1)/units, (bm[1:]/bm[:-1]-1)/units, entered, valid[-1], pnl, book[-1]-1, bm[-1]-1


def csv(frame, file):
    frame.to_csv(OUT/file,index=False,encoding="utf-8-sig",float_format="%.10g")


def run():
    start = perf_counter()
    with duckdb.connect(config={"threads":4,"memory_limit":"1800MB","temp_directory":str(OUT.parents[1]/".tmp/basic-study-duck")}) as db:
        inputs = load_views(db)
        stamp = [(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs]
        guide = check_rsi()
        dates,codes,op,raw,bad,sectors,panel,actions = price_panel(db)
        months = np.flatnonzero(dates.Date.dt.to_period("M").diff().notna().to_numpy() &
                               (dates.Date.dt.month!=dates.Date.dt.month.shift()).to_numpy())
        months = months[(months>0) & (dates.Date.iloc[months].to_numpy()>=np.datetime64(START))]-1
        fin = monthly_values(db,dates,codes,raw,panel["liq"],actions,months)
        db.register("finance",fin)
        fid = db.execute("""
            SELECT f.*, v.PBR vendor_pbr, v.FwdPER vendor_per, v.ROE vendor_roe,
                try_cast(p.MktCap AS DOUBLE) vendor_total_cap
            FROM finance f LEFT JOIN valuation v ON v.Date=f.decision AND v.Code=f.code
            LEFT JOIN prices p ON p.Date=f.decision AND p.Code=f.code
        """).df()
        assert stamp==[(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs]
    print(f"monthly filings: {len(fin)} stock-months",flush=True)
    fin["year"]=fin.decision.dt.year
    diagnostics = []
    for year,g in fid.groupby(fid.decision.dt.year):
        for f in ("pbr","per","cap","roe","dy"):
            vendor = {"cap":"vendor_total_cap","roe":"vendor_roe","pbr":"vendor_pbr","per":"vendor_per"}.get(f)
            d = g[g[f].notna()]
            compare = d[d[vendor].notna()] if vendor else d.iloc[:0]
            basis = compare[vendor] if vendor else pd.Series(dtype=float)
            denom = np.maximum(np.abs(basis),.01 if f=="roe" else 1e-8)
            gap = (compare[f]-basis).abs()/denom
            diagnostics.append(dict(year=year,field=f,universe=len(g),available=len(d),
                nonpositive=int(g.forecast_bad.sum()) if f=="per" else int(g.equity_bad.sum()) if f=="roe" else 0,
                dividend_split_exclusions=int(g.div_exclusion.eq("split").sum()) if f=="dy" else 0,
                dividend_component_conflicts=int(g.div_exclusion.eq("components_conflict").sum()) if f=="dy" else 0,
                vendor_paired=len(gap),vendor_median_relative_gap=gap.median(),vendor_within_2pct=(gap<=.02).mean()))
    csv(pd.DataFrame(diagnostics),"financial-coverage.csv")
    fin_date = {int(t):g for t,g in fin.groupby("t")}
    month_ends = {int(t):int(months[i+1]+1) if i+1<len(months) else len(dates)-1 for i,t in enumerate(months)}
    dts = dates.Date.to_numpy()
    topo, topc = dates.O.to_numpy(), dates.C.to_numpy()
    first = int(dates.Date.searchsorted(START))
    size_names = len(codes)
    snapshots, cohorts, daily, attrib = {}, [], [], []
    for study,name,field,days,side in STUDIES:
        test_days = months if days==0 else range(first-1,len(dates)-2)
        portfolio = {}
        for t in test_days:
            a = t+1
            b = min(a+days,len(dates)-1) if days else month_ends[t]
            if b<=a:
                continue
            eligible = panel["liq"][t]>=1e8
            extras = {}
            if field in ("pbr","per","cap","roe","dy"):
                gg = fin_date[t]
                j = gg.j.to_numpy()
                score = np.full(size_names,np.nan)
                score[j] = gg[field]
                for k in ("forecast_bad","equity_bad"):
                    extras[k] = np.zeros(size_names,dtype=bool)
                    extras[k][j] = gg[k]
            else:
                score = panel[field][t]
            arms = method(field,t,score,eligible,sectors,panel,topc,extras)
            if field=="rsi":
                snapshots["prior_5d_losers",t] = rank_split(np.where(eligible,panel["r5"][t],np.nan))["low"]
            for arm, variants in arms.items():
                for group,picks in variants.items():
                    if arm=="main" and group==side:
                        snapshots[study,t] = picks
                    if not len(picks):
                        continue
                    if (arm,group) not in portfolio:
                        portfolio[arm,group] = np.zeros((2,len(dates)))
                    ret, benchmark, done, marked, pnl, final, idx_ret = trades(op,bad,topo,a,b,picks,days or 1)
                    portfolio[arm,group][:,a+1:b+1] += (ret,benchmark)
                    codes_done = picks[done]
                    close_to_close = dates.Date.iloc[b]
                    if days:
                        incomplete = b-a<days
                    else:
                        incomplete = (dates.Date.iloc[b].month==dates.Date.iloc[a].month)
                    cohorts.append(dict(study=study,arm=arm,group=group,
                        decision=dates.Date.iloc[t],entry=dates.Date.iloc[a],exit=close_to_close,
                        picks=len(picks),fills=len(codes_done),missing_at_exit=int((done&~marked).sum()),
                        incomplete=incomplete,absolute=final,topix=idx_ret))
                    attrib.append((study,arm,group,dates.Date.iloc[a].year,codes_done,sectors[t,codes_done],pnl))
        for (arm, group), values in portfolio.items():
            daily.append(pd.DataFrame(dict(study=study,arm=arm,group=group,date=dts[first:],
               absolute=values[0,first:],topix=values[1,first:])))
        print(f"{study} {name}: {len(portfolio)} baskets",flush=True)
    co = pd.DataFrame(cohorts)
    dr = pd.concat(daily,ignore_index=True)
    csv(co,"cohorts.csv.gz")
    csv(dr,"daily-results.csv.gz")
    all_stats(co,dr,attrib,codes,dates)
    overlaps(snapshots, dates)
    manifest = {"freeze_sha256":digest(OUT/"protocol.md"),"shared_rsi_sha256":guide,
                "files":[dict(file=p.relative_to(CLEAN).as_posix(),size=s[0],mtime_ns=s[1])
                         for p,s in zip(inputs,stamp)],
                "code_sha256":{p.name:digest(p) for p in (OUT/"run.py",OUT/"inputs.py")},
                "duckdb":duckdb.__version__,"pandas":pd.__version__,"numpy":np.__version__,
                "latest":str(dates.Date.iloc[-1].date()),"first_price":str(dates.Date.iloc[0].date()),
                "sessions":len(dates),"codes":len(codes),"seconds":round(perf_counter()-start,2)}
    (OUT/"inputs.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")


def overlaps(snapshots, dates):
    pairs = [("BS01","BS04"),("BS02","BS05"),("BS03","BS08"),("BS06","prior_5d_losers")]
    rows = []
    for left,right in pairs:
        for t,date in enumerate(dates.Date):
            if (left,t) in snapshots and (right,t) in snapshots:
                a,b = (snapshots[k,t] for k in (left,right))
                shared = len(np.intersect1d(a,b))
                union = len(a)+len(b)-shared
                rows.append(dict(left=left,right=right,decision=date,left_count=len(a),right_count=len(b),
                                 shared=shared,jaccard=shared/union if union else np.nan))
    csv(pd.DataFrame(rows),"overlap.csv")


def wealth(x):
    curve = np.r_[1.,np.cumprod(1+x)]
    return curve[-1]-1, (curve/np.maximum.accumulate(curve)-1).min()


def all_stats(co, dr, attrib, codes, dates):
    ranges = {"all":(2017,2026),"2017-2021":(2017,2021),"2022-2023":(2022,2023),
              "2024-2025":(2024,2025),"2026":(2026,2026)}
    annual = {str(y):(y,y) for y in range(2017,2027)}
    baselines = {a:(b,c,d) for a,b,_,c,d in STUDIES}
    bucket = {}
    for s,a,g,y,cc,ss,p in attrib:
        bucket.setdefault((s,a,g,y),[]).append((cc,ss,p))
    rows = []
    for (s, arm, group), grp in dr.groupby(["study","arm","group"],sort=False):
        name, horizon, target = baselines[s]
        outcome = co[(co.study==s)&(co.arm==arm)&(co.group==group)]
        for kind, windows in (("period",ranges),("year",annual)):
            for window,(lo,hi) in windows.items():
                dd = grp[grp.date.dt.year.between(lo,hi)]
                oo = outcome[outcome.entry.dt.year.between(lo,hi)]
                parts = [x for y in range(lo,hi+1) for x in bucket.get((s,arm,group,y),[])]
                n_by_name,s_by_sector,p_by_name = Counter(),Counter(),Counter()
                for cc,ss,p in parts:
                    for c,sector,profit in zip(cc,ss,p):
                        n_by_name[c] += 1
                        s_by_sector[int(sector)] += 1
                        p_by_name[c] += profit
                total = sum(n_by_name.values())
                ret, draw = wealth(dd.absolute)
                bench, _ = wealth(dd.topix)
                if not total and not (dd.absolute!=0).any():
                    ret = draw = bench = np.nan
                sector, ns = s_by_sector.most_common(1)[0] if total else ("",0)
                by_abs = sum(abs(v) for v in p_by_name.values())
                pnl5 = sum(sorted((abs(v) for v in p_by_name.values()), reverse=True)[:5])
                rows.append(dict(study=s,strategy=name,arm=arm,group=group,target=target==group,
                  kind=kind,period=window,hold_days=horizon or "monthly",fee_bp=0,
                  first_mark=dd.date.min(),last_mark=dd.date.max(),
                  absolute_return=ret,topix_matched=bench,topix_excess=ret-bench,max_drawdown=draw,
                  unique_stocks=len(n_by_name),signal_days=oo.entry.nunique(),filled_days=oo.loc[oo.fills>0,"entry"].nunique(),
                  selections=oo.picks.sum(),fills=total,entry_missing=oo.picks.sum()-oo.fills.sum(),
                  exit_mark_missing=oo.missing_at_exit.sum(),incomplete_cohorts=oo.incomplete.sum(),
                  top5_stock_fill_share=sum(x[1] for x in n_by_name.most_common(5))/total if total else np.nan,
                  most_used_sector=sector,top_sector_fill_share=ns/total if total else np.nan,
                  top5_stock_absolute_pnl_share=pnl5/by_abs if by_abs else np.nan,
                  most_used_stocks="|".join(str(codes[j]) for j,_ in n_by_name.most_common(5))))
    allrows = pd.DataFrame(rows)
    wide = allrows.pivot(index=["study","arm","kind","period"],columns="group",values="absolute_return")
    for col, measure in (("high_minus_low",wide.high-wide.low),("low_return",wide.low),("middle_return",wide.middle),("high_return",wide.high)):
        allrows=allrows.merge(measure.rename(col),on=["study","arm","kind","period"],how="left")
    for keys, gg in co.groupby(["study","arm"]):
        common = gg.pivot(index="entry",columns="group",values="absolute")
        if "high" not in common or "low" not in common:
            continue
        spread = (common.high-common.low).dropna()
        for kind,win in (("period",ranges),("year",annual)):
            for window,(lo,hi) in win.items():
                selection = spread[spread.index.year>=lo]
                selection = selection[selection.index.year<=hi]
                mask = ((allrows.study==keys[0])&(allrows.arm==keys[1])&
                        (allrows.kind==kind)&(allrows.period==window))
                allrows.loc[mask,"common_entry_days"] = len(selection)
                allrows.loc[mask,"mean_high_minus_low_per_cohort"] = selection.mean()
    tip = pd.Series(dates.O.pct_change().to_numpy(),index=dates.Date)
    for kind,win in (("period",ranges),("year",annual)):
        for window,(lo,hi) in win.items():
            years=tip.index.year
            allrows.loc[(allrows.kind==kind)&(allrows.period==window),"topix_full_calendar"] = wealth(tip[(years>=lo)&(years<=hi)].fillna(0))[0]
    csv(allrows[allrows.kind=="period"].drop(columns="kind"),"results.csv")
    csv(allrows[allrows.kind=="year"].drop(columns="kind"),"annual-results.csv")


if __name__=="__main__":
    run()
