"""Run and aggregate the remaining basic strategies with the first study's engine."""
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import json
import sys

import duckdb
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
LEGACY = OUT.parent/"basic-strategy-backtest-20261123"
sys.path.insert(0,str(LEGACY))
import inputs as previous_inputs
from run import rank_split, strata, trades, wealth

from indicators import technical
from sources import finance, schedule, buybacks, edinet_coverage

CUTOFF = pd.Timestamp("2026-11-20")
START = pd.Timestamp("2017-01-01")
GROUPS = ("low","middle","high")
PERIODS = {"all":(2017,2026),"2017-2021":(2017,2021),"2022-2023":(2022,2023),
           "2024-2025":(2024,2025),"2026":(2026,2026),"2022-2026":(2022,2026)}
YEARS = {str(y):(y,y) for y in range(2017,2027)}
SPECS = [
    ("B04","ボリンジャーバンド","boll",5,"low"),("C02","売買代金倍率","cash_ratio",5,"high"),
    ("B05","25日移動平均乖離","ma25",5,"low"),("H03","3日連騰・連落","streak3",5,"low"),
    ("A08","20日安値割れ","break20",5,"low"),("A09","MACDクロス","macd",5,"high"),
    ("D02","ATR14／終値","atr",0,"low"),("D05","個別ボラティリティ変化","vol_ratio",5,"low"),
    ("D04","日中値幅拡大","range_ratio",5,"high"),("H04","寄り付きギャップ","gap",5,"low"),
    ("B06","60日ピークからの下落","peak",5,"low"),("A10","ADX14","adx",5,"high"),
    ("E06","売上成長率","sales",0,"high"),("E08","営業利益率改善","margin",0,"high"),
    ("E11","自己資本比率","equity",0,"high"),("E09","営業CF利回り","cfo",0,"high"),
    ("E10","フリーCF利回り","fcf",0,"high"),("E04","ROIC","roic",0,"high"),
    ("G01","TOPIX市場局面","regime",5,"high"),("F06","決算発表前","earnings",5,"high"),
    ("F04","自社株買い公表","buyback",5,"high"),
]
STATUS = {"E10":"入力不足","E04":"入力不足","F04":"部分検証"}
EVENTS = ("earnings","buyback")


def save(frame,name):
    frame.to_csv(OUT/name,index=False,encoding="utf-8-sig",float_format="%.12g")


def fixed_groups(metric,score):
    valid = np.isfinite(score)
    if metric=="boll":
        low,high = score<=-2,score>=2
        mid = valid & ~(low|high)
    elif metric=="gap":
        low,high,mid = score<=-.01,score>=.01,abs(score)<=.0025
    else:
        low,high,mid = score<0,score>0,score==0
    return {k:np.flatnonzero(v) for k,v in zip(GROUPS,(low,mid,high))}


def balanced(groups,block):
    result = {k:[] for k in GROUPS}
    for b in np.unique(block[np.concatenate(list(groups.values()))]):
        if b<0:
            continue
        partial = [g[block[g]==b] for g in groups.values()]
        n = min(map(len,partial))
        if n:
            for key, a in zip(GROUPS,partial):
                result[key].extend(a[((np.arange(n)+.5)*len(a)/n).astype(int)])
    return {k:np.asarray(v,dtype=int) for k,v in result.items()}


def match_streaks(groups,returns,valid):
    """Contrast each streak direction separately with non-streaks in its return bin."""
    bucket=strata(np.where(valid,returns,np.nan),10)
    ans={}
    for side, sign in (("low",-1),("high",1)):
        hits, peers = [], []
        for label in range(10):
            selected=groups[side][bucket[groups[side]]==label]
            others=groups["middle"][(bucket[groups["middle"]]==label)&
                                   (np.sign(returns[groups["middle"]])==sign)]
            n=min(len(selected),len(others))
            if n:
                hits.extend(selected[((np.arange(n)+.5)*len(selected)/n).astype(int)])
                peers.extend(others[((np.arange(n)+.5)*len(others)/n).astype(int)])
        opposite = "high" if side=="low" else "low"
        ans["cum3_down" if side=="low" else "cum3_up"]={
            side:np.asarray(hits,dtype=int),opposite:np.asarray(peers,dtype=int)}
    return ans


def recent_size(caps,t,months):
    k = months.searchsorted(t,side="right")-1
    return caps[int(months[k])]["cap"] if k>=0 else None


def event_peers(picks,eligible,sector,cap,liquidity,exclude):
    selected = []
    allowed = eligible.copy()
    allowed[np.union1d(picks,exclude)] = False
    for c in picks:
        if sector[c]<0:
            continue
        others = np.flatnonzero(allowed & (sector==sector[c]))
        score = cap
        if cap is None or not np.isfinite(cap[c]) or not np.isfinite(cap[others]).any():
            score = liquidity
        others = others[(score[others]>0)&np.isfinite(score[others])]
        distance = abs(np.log(score[others]/score[c]))
        selected.extend(others[np.argsort(distance,kind="stable")][:3])
    return np.asarray(selected,dtype=int)


def arms_for(field,score,t,valid,sector,cap,tech,fin,old):
    score = np.where(valid,score,np.nan)
    categorical = field in ("boll","gap","break20","macd","streak3")
    main = fixed_groups(field,score) if categorical else rank_split(score)
    ans = {"main":main}
    if categorical:
        ans["sector"]=balanced(main,sector)
        if cap is not None:
            ans["size"]=balanced(main,strata(cap,3))
    else:
        ans["sector"]=rank_split(score,sector,10)
        if cap is not None:
            ans["size"]=rank_split(score,strata(cap,3))
    if field=="streak3":
        ans.update(match_streaks(main,tech["cum3"][t],valid))
    if field=="peak":
        ans["r60_matched"]=rank_split(score,strata(np.where(valid,old["r60"][t],np.nan),5))
    if field=="atr":
        ans["vol_matched"]=rank_split(score,strata(np.where(valid,tech["vol252"][t],np.nan),5))
    if field=="adx":
        direction=tech["adx_direction"][t]
        ans["di_up"]=rank_split(np.where(direction>0,score,np.nan))
        ans["di_down"]=rank_split(np.where(direction<0,score,np.nan))
    if field=="range_ratio":
        high=main["high"]
        for contracted in (True,False):
            q=tech["contract"][t,high]
            subset=high[np.isfinite(q)&((q<=.75)==contracted)]
            candle=tech["candle"][t,subset]
            ans["contracted" if contracted else "not_contracted"]={"low":subset[candle<0],
                    "high":subset[candle>0],"middle":main["middle"]}
    if field=="sales":
        ans["profit_matched"]=rank_split(score,strata(np.where(valid,fin["profit_growth"],np.nan),5))
    if field=="cfo":
        ans["net_loss"]=rank_split(np.where(fin["loss_flag"]==1,score,np.nan))
        ans["net_nonloss"]=rank_split(np.where(fin["loss_flag"]==0,score,np.nan))
    if field=="cash_ratio":
        ans["share_volume"]=rank_split(np.where(valid,tech["share_ratio"][t],np.nan))
    return ans


class Basket:
    def __init__(self,n,length):
        self.daily = np.zeros((3,n))
        self.exposure = []
        self.last_exit = np.full(length,-1,dtype=int)
        self.cohorts = []
        self.attribution = {}

    def enter(self,op,hard,index,dates,sectors,t,a,b,picks,units,incomplete):
        ret,bm,done,marked,pnl,absolute,bench = trades(op,hard,index,a,b,picks,units)
        self.daily[:2,a+1:b+1] += (ret,bm)
        self.daily[2,a+1:b+1] += done.mean()/units
        names=picks[done]
        year=dates[a].year
        if year not in self.attribution:
            self.attribution[year]=(np.zeros(len(self.last_exit),dtype=np.int64),
                                    Counter(),np.zeros(len(self.last_exit)))
        fills,sector,pay=self.attribution[year]
        np.add.at(fills,names,1)
        keys, counts=np.unique(sectors[t,names],return_counts=True)
        sector.update(dict(zip(keys,counts)))
        np.add.at(pay,names,pnl)
        repeat=int((self.last_exit[names]>=a).sum())
        self.last_exit[names]=b
        self.cohorts.append((dates[t],dates[a],dates[b],len(picks),len(names),
                             int((done&~marked).sum()),repeat,int(incomplete),absolute,bench))


COHORT = ["decision","entry","exit","picks","fills","missing_exit","repeat_or_overlap","incomplete",
          "absolute","topix"]


def windows():
    return (("period",PERIODS),("year",YEARS))


def bootstrap_difference(z):
    if len(z)<5:
        return np.nan,np.nan
    weekly=z.groupby(z.index.to_period("W")).agg(["sum","count"]).to_numpy()
    if len(weekly)<4:
        return np.nan,np.nan
    rng=np.random.default_rng(211123)
    sample=weekly[rng.integers(0,len(weekly),size=(600,len(weekly)))].sum(axis=1)
    return np.quantile(sample[:,0]/sample[:,1],[.025,.975])


def calculate_stats(spec,books,dates,codes,first,index):
    id_,name,field,horizon,side=spec
    stats,tape,daily=[],[],[]
    first_year=np.asarray(dates.year)
    idx_ret=pd.Series(index).pct_change().fillna(0).to_numpy()
    for arm in sorted({a for a,g in books}):
        parts={g:b for (a,g),b in books.items() if a==arm}
        cohorts={}
        for g,b in parts.items():
            frame=pd.DataFrame(b.cohorts,columns=COHORT)
            cohorts[g]=frame
            tape.append(frame.assign(study=id_,arm=arm,group=g))
            daily.append(pd.DataFrame(dict(study=id_,arm=arm,group=g,date=dates[first:],
                   absolute=b.daily[0,first:],topix=b.daily[1,first:],exposure=b.daily[2,first:])))
        for kind,series in windows():
            for label,(lo,hi) in series.items():
                use=(first_year>=lo)&(first_year<=hi)
                use[:first]=False
                values={}
                for g,b in parts.items():
                    sub=cohorts[g][cohorts[g].entry.dt.year.between(lo,hi)]
                    count=[a for year,a in b.attribution.items() if lo<=year<=hi]
                    n=np.sum([a[0] for a in count],axis=0)
                    pay=np.sum([a[2] for a in count],axis=0)
                    sector=Counter()
                    for _, by_sector, _ in count:
                        sector.update(by_sector)
                    ret,dd=wealth(b.daily[0,use]);ix,_=wealth(b.daily[1,use])
                    exists=b.daily[2,use].sum()>0
                    total=int(np.sum(n))
                    values[g]=dict(absolute_return=ret if exists else np.nan,topix_matched=ix if exists else np.nan,
                        topix_excess=ret-ix if exists else np.nan,max_drawdown=dd if exists else np.nan,
                        average_exposure=float(b.daily[2,use].mean()),active_days=int((b.daily[2,use]>0).sum()),
                        unique_stocks=int(np.count_nonzero(n)),entry_days=sub.entry.nunique(),
                        entry_weeks=sub.entry.dt.to_period("W").nunique(),selections=int(sub.picks.sum()),fills=total,
                        overlap_fills=int(sub.repeat_or_overlap.sum()),exit_mark_missing=int(sub.missing_exit.sum()),
                        incomplete_cohorts=int(sub.incomplete.sum()),median_names_per_entry=sub.fills.median(),
                        top5_fill_share=np.sort(n)[-5:].sum()/total if total else np.nan,
                        top_sector=int(sector.most_common(1)[0][0]) if total else np.nan,
                        top_sector_share=sector.most_common(1)[0][1]/total if total else np.nan,
                        top5_absolute_pnl_share=np.sort(abs(pay))[-5:].sum()/abs(pay).sum() if total and abs(pay).sum() else np.nan,
                        mean_entry_return=sub.absolute.mean(),mean_entry_topix_excess=(sub.absolute-sub.topix).mean(),
                        first_entry=sub.entry.min(),last_entry=sub.entry.max())
                side_return={k:values.get(k,{}).get("absolute_return",np.nan) for k in GROUPS}
                comparison=("high","middle") if field in EVENTS else ("high","low")
                match=pd.Series(dtype=float)
                if field!="regime" and all(g in cohorts for g in comparison):
                    left,right=[cohorts[k].set_index("entry").absolute for k in comparison]
                    match=(left-right).dropna()
                    match=match[match.index.year.astype(int).isin(range(lo,hi+1))]
                ci=(bootstrap_difference(match) if label=="all" and arm=="main" else (np.nan,np.nan))
                for g,vals in values.items():
                    vals.update(study=id_,strategy=name,status=STATUS.get(id_,"検証済み"),arm=arm,group=g,
                      target=g==side,kind=kind,period=label,hold_days=horizon or "monthly",fee_bp=0,
                      low_return=side_return["low"],middle_return=side_return["middle"],high_return=side_return["high"],
                      high_minus_low=side_return["high"]-side_return["low"],same_entry_days=len(match),
                      same_entry_spread=match.mean(),spread_ci_low=ci[0],spread_ci_high=ci[1],
                      topix_full_calendar=wealth(idx_ret[use])[0],
                      theoretical_short_mean=-vals["mean_entry_return"] if id_=="A08" and g=="low" else np.nan)
                    stats.append(vals)
    return stats,tape,daily


def overlap_rows(eligible, tech, prev, fin, dates, first):
    specs=[
        ("BS06","B04","rsi","boll","rsi","boll",False),
        ("D02","D05","atr","vol_ratio","rank","rank",True),
        ("E06","E08","sales","margin","rank_high","rank_high",True),
        ("B05","B06","ma25","peak","rank","rank",False),
        ("C02","share_volume","cash_ratio","share_ratio","rank_high","rank_high",False)]
    rows=[]
    for a,b,f,g,fl,gl,month in specs:
        times=sorted(fin) if month else range(first-1,len(dates)-1)
        for t in times:
            sides=[]
            for k,bound in ((f,fl),(g,gl)):
                raw=fin[t][k] if k in ("sales","margin") else (prev[k][t] if k in prev else tech[k][t])
                z=np.where(eligible[t],raw,np.nan)
                if bound=="rsi": hits=np.flatnonzero(z<=30)
                elif bound=="boll": hits=np.flatnonzero(z<=-2)
                else: hits=rank_split(z)["high" if bound=="rank_high" else "low"]
                sides.append((z,hits))
            (u,p),(v,q)=sides
            keep=np.isfinite(u)&np.isfinite(v)
            n=int(keep.sum())
            corr=np.nan
            if n>=10:
                x,y=(pd.Series(k[keep]).rank().to_numpy() for k in (u,v))
                if np.ptp(x)>0 and np.ptp(y)>0:
                    corr=np.corrcoef(x,y)[0,1]
            union=len(np.union1d(p,q))
            rows.append((a,b,dates[t],n,corr,len(np.intersect1d(p,q))/union if union else np.nan))
    for a,b in (("E04","BS04"),("E09","E10")):
        rows.append((a,b,pd.NaT,0,np.nan,np.nan))
    return pd.DataFrame(rows,columns=["left","right","decision","common_scores","spearman","jaccard"])


def run():
    started=perf_counter()
    with duckdb.connect(config={"threads":4,"memory_limit":"1650MB","temp_directory":str(ROOT/".tmp/basic-remaining-duck")}) as db:
        inputs=previous_inputs.load_views(db)
        original=db.execute("SELECT max(Date) FROM prices").fetchone()[0]
        if pd.Timestamp(original)>CUTOFF:
            raise ValueError("Use the saved 2026-11-20 snapshot used by the first study")
        old_stamps={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in inputs}
        idx,codes,op,raw,hard,sectors,prev,actions = previous_inputs.price_panel(db)
        dates = pd.DatetimeIndex(idx.Date)
        assert dates[-1]==CUTOFF
        prev={k:prev[k] for k in ("liq","rsi","r60")}
        eligible=prev["liq"]>=1e8
        tech=technical(db,codes,len(dates))
        months=np.flatnonzero((dates.month[1:]!=dates.month[:-1]) & (dates[1:]>=START))
        first=dates.searchsorted(START)
        base=previous_inputs.monthly_values(db,idx,codes,raw,prev["liq"],actions,months)
        fin_frame,fin=finance(db,base,dates,codes)
        coverage=[]
        for yr,frame in fin_frame.groupby(fin_frame.decision.dt.year):
            for metric in ("sales","margin","equity","cfo"):
                coverage.append((yr,metric,len(frame),int(frame[metric].notna().sum())))
        save(pd.DataFrame(coverage,columns=["decision_year","metric","universe","available"]),"financial-coverage.csv")
        earnings,blocked,announcements,plans,sch=schedule(db,previous_inputs.CLEAN,dates,codes,eligible)
        buy,docs,issuer_inputs=buybacks(ROOT,dates,codes,eligible)
        save(pd.DataFrame(announcements+docs),"event-audit.csv.gz")
        edinet=edinet_coverage(db,ROOT)
        assert all((p.stat().st_size,p.stat().st_mtime_ns)==old_stamps[str(p)] for p in inputs)
    print("Market, financial and event inputs built",flush=True)
    index, topclose = idx.O.to_numpy(),idx.C.to_numpy()
    month_expiry={int(t): (int(months[i+1]+1) if i+1<len(months) else len(dates)-1)
                  for i,t in enumerate(months)}
    all_stats,tapes,day_paths=[],[],[]
    empty=np.array([],dtype=int)
    for spec in SPECS:
        id_,name,field,horizon,side=spec
        books={}
        if STATUS.get(id_)=="入力不足":
            for kind,series in windows():
                for label in series:
                    for g in GROUPS:
                        all_stats.append(dict(study=id_,strategy=name,status=STATUS[id_],kind=kind,
                            arm="main",group=g,period=label,target=g==side,fee_bp=0,hold_days="monthly"))
            continue
        if field in EVENTS: times=sorted(earnings if field=="earnings" else buy)
        else: times=range(first-1,len(dates)-2) if horizon else months
        for t in times:
            a=t+1
            b=min(a+horizon,len(dates)-1) if horizon else month_expiry[t]
            if a>=b:
                continue
            incomplete=(b-a<horizon if horizon else dates[a].month==dates[b].month)
            cap=recent_size(fin,t,months)
            if field in EVENTS:
                picks=(earnings if field=="earnings" else buy)[t]
                control=event_peers(picks,eligible[t],sectors[t],cap,prev["liq"][t],blocked.get(t,empty) if field=="earnings" else empty)
                groups={"main":{"high":picks,"middle":control}}
            elif field=="regime":
                if t<20:
                    continue
                month=t if t in month_expiry else int(months[months.searchsorted(t,side="right")-1])
                fixed=np.flatnonzero(eligible[month])
                state="high" if topclose[t]>topclose[t-20] else "low"
                groups={"main":{state:fixed,"middle":fixed}}
            else:
                score=fin[t][field] if field in ("sales","margin","equity","cfo") else tech[field][t]
                groups=arms_for(field,score,t,eligible[t],sectors[t],cap,tech,fin.get(t),prev)
            for arm, gs in groups.items():
                for g,picks in gs.items():
                    if not len(picks):
                        continue
                    key=(arm,g)
                    if key not in books:
                        books[key]=Basket(len(dates),len(codes))
                    books[key].enter(op,hard,index,dates,sectors,t,a,b,picks,horizon or 1,incomplete)
        stat,tape,path=calculate_stats(spec,books,dates,codes,first,index)
        all_stats.extend(stat)
        tapes.extend(tape)
        day_paths.extend(path)
        print(f"{id_} {name}: {sum(len(b.cohorts) for b in books.values()):,} basket cohorts",flush=True)
    all_rows=pd.DataFrame(all_stats)
    cols=["study","strategy","status","arm","period","group","target","hold_days","fee_bp"]
    all_rows=all_rows[cols+[c for c in all_rows.columns if c not in cols]]
    save(all_rows[all_rows.kind=="period"].drop(columns="kind"),"results.csv")
    save(all_rows[all_rows.kind=="year"].drop(columns="kind"),"annual-results.csv")
    save(pd.concat(tapes,ignore_index=True),"cohorts.csv.gz")
    save(pd.concat(day_paths,ignore_index=True),"daily-results.csv.gz")
    save(overlap_rows(eligible,tech,prev,fin,dates,first),"overlap.csv")
    manifest={"period_end":str(dates[-1].date()),"codes":len(codes),"days":len(dates),
              "duration_seconds":round(perf_counter()-started,2),"schedule":sch,"edinet":edinet,
              "files":[dict(path=p.relative_to(ROOT.parent).as_posix(),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
                       for p in (inputs+plans+issuer_inputs)],
              "sha256":{p.relative_to(ROOT).as_posix():previous_inputs.digest(p) for p in
                        [OUT/"protocol.md",OUT/"study.py",OUT/"sources.py",OUT/"indicators.py",LEGACY/"run.py",
                         LEGACY/"inputs.py",LEGACY/"results.csv",LEGACY/"annual-results.csv"]}}
    (OUT/"inputs.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
