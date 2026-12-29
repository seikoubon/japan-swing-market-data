"""低PBR株の還元開示イベント研究。リポジトリの .venv からこのファイルを実行する。"""
from bisect import bisect_left, bisect_right
import argparse
from datetime import date, datetime, time, timedelta
from itertools import groupby
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from market import MARKETS, TSE_FULL_DAY_HALT
from research_workspace import temporary_duckdb

CLEAN = ROOT.parent / "japan-swing-trading/data/clean"
DELIST = OUT.parent / "doublers-20261212/delist_sources.csv"
CUTOFF = date(2026, 12, 10)
REFORM = pd.Timestamp("2023-03-31")
YEAR = relativedelta(years=1)
OPEN = time(9)


def disclosures(c, before=date(2026, 1, 1)):
    """Replay releases. A simultaneous revision compares to the pre-batch forecast."""
    rows = c.execute("""
        select Code,DiscDate,cast(DiscTime as time),DiscNo,DocType,CurPerType,
               CurFYSt,CurFYEn,NxtFYSt,NxtFYEn,DivAnn,PayoutRatioAnn,
               FDivAnn,FPayoutRatioAnn,NxFDivAnn,NxFPayoutRatioAnn
        from financials where DiscDate < ? and
        (contains(DocType,'FinancialStatements') or DocType in ('EarnForecastRevision','DividendForecastRevision'))
        and not contains(DocType,'REIT') order by 1,2,3,4
    """, [before]).fetchall()
    signals = []
    for code, issuer in groupby(rows, key=lambda r: r[0]):
        actual, forecasts = {}, {}
        for (day, at), batch in groupby(issuer, key=lambda r: (r[1], r[2])):
            assert at is not None
            batch = list(batch)
            for _, _, _, _, doc, typ, _, end, _, _, div, pay, *_ in batch:
                if "FinancialStatements" in doc and typ == "FY" and end:
                    actual[end] = (div, pay)
            revision = growth = payout = False
            updates = {}
            for row in batch:
                _, _, _, _, doc, typ, start, end, nstart, nend, _, _, fd, fp, nd, npay = row
                statement = "FinancialStatements" in doc
                for st, en, forecast, ratio in [(start, end, fd, fp), (nstart, nend, nd, npay)]:
                    if not en:
                        continue
                    prev = forecasts.get(en)
                    if doc == "DividendForecastRevision" and prev is not None and forecast is not None:
                        revision |= forecast > prev
                    if statement and st:
                        div, pay = actual.get(st - timedelta(days=1), (None, None))
                        if div is not None and div > 0 and forecast is not None:
                            growth |= forecast >= 1.1 * div - 1e-9
                        if pay is not None and ratio is not None:
                            payout |= ratio - pay >= 0.10 - 1e-10
                    # A missing dividend on a dedicated revision or active-period
                    # statement interrupts the chain. Earnings-only revisions may omit it.
                    active = (en == nend if typ == "FY" and statement else en == end)
                    if forecast is not None or (active and (statement or doc == "DividendForecastRevision")):
                        updates[en] = forecast
            forecasts.update(updates)
            if revision or growth or payout:
                signals.append((code, datetime.combine(day, at), revision, growth, payout))
    return pd.DataFrame(signals, columns=["code", "stamp", "revision", "growth", "payout"])


def market_panel(c, cutoff, before):
    for name in ["calendar", "prices", "indices", "master", "financials", "valuation"]:
        c.read_parquet(str(CLEAN / name / "*.parquet"), union_by_name=True).create_view(name)
    first = c.execute("select min(DiscDate) from financials").fetchone()[0]
    days = [r[0] for r in c.execute("""
        select Date from calendar where HolDiv in ('1','2') and Date != ?
        and Date between (select min(Date) from prices) and ? order by Date
    """, [TSE_FULL_DAY_HALT, cutoff]).fetchall()]
    assert days == sorted(set(days))
    calendar = pd.DataFrame({"dt": days, "s": np.arange(len(days), dtype="int32")})
    c.register("sessions", calendar)
    events = disclosures(c, before)
    events["pre"] = [bisect_left(days, t.date()) - 1 for t in events.stamp]
    events["buy"] = [bisect_left(days, t.date()) if t.time() < OPEN else bisect_right(days, t.date())
                     for t in events.stamp]
    c.register("raw_events", events)
    c.execute("""create table bars as
        select p.Code code,s,dt,O,C,
          exp(sum(ln(case when ExRT='3' then 1 else coalesce(AdjFactor,1) end)) over w) factor,
          case when count(*) over w20=20 then median(coalesce(Va,0)) over w20 end liq
        from prices p join sessions on p.Date=dt
        window w as (partition by Code order by s rows unbounded preceding),
        w20 as (partition by Code order by s range between 19 preceding and current row)""")
    c.execute("""create table universe as select m.Code code,s pre,m.S17 industry,v.PBR pbr,v.MktCap cap
        from master m join bars b on m.Date=b.dt and m.Code=b.code
        join valuation v on m.Date=v.Date and m.Code=v.Code
        where m.Mkt in (select unnest(?)) and m.ProdCat='011' and right(m.Code,1)='0'
        and v.PBR>0 and v.PBR<1 and v.MktCap>0 and b.liq>=20000000
        and m.Date<? and m.S17 is not null""", [list(MARKETS),before])
    return first, days, events


def prepare(c):
    first, days, events = market_panel(c, CUTOFF, date(2026,1,1))
    assert days[-1] == CUTOFF
    eligible = c.sql("""select * from raw_events join universe using(code,pre)
                        order by code,stamp""").df()
    chosen = []
    for _, group in eligible.groupby("code", sort=False):
        until = date.min
        for r in group.itertuples(index=False):
            if r.stamp.date() <= until:
                continue
            until = r.stamp.date() + YEAR
            if r.stamp.date() >= first + YEAR:
                chosen.append(r)
    picks = pd.DataFrame(chosen, columns=eligible.columns).sort_values(["stamp", "code"]).reset_index(drop=True)
    picks["id"] = picks.index
    picks["pre_date"] = [days[k] for k in picks.pre]
    picks["entry_date"] = [days[k] for k in picks.buy]
    assert not picks.duplicated(["code", "stamp"]).any()
    assert all(pre < t.date() and datetime.combine(buy,OPEN)>t
               for pre,t,buy in zip(picks.pre_date,picks.stamp,picks.entry_date))
    for _,group in picks.groupby("code"):
        dates = group.stamp.dt.date.tolist()
        assert all(later>earlier+YEAR for earlier,later in zip(dates,dates[1:]))
    c.register("picks", picks)
    print("raw/eligible/retained", len(events), len(eligible), len(picks), flush=True)
    print(picks.groupby(picks.stamp.dt.year).agg(events=("id","size"), codes=("code","nunique"),
          days=("stamp", lambda s:s.dt.date.nunique())).to_string(), flush=True)
    match_peers(c)
    return first, picks


def match_peers(c):
    # The lookback is run on every raw event, including signals that failed the
    # universe filter or fell in the issuer's twelve-month cooldown.
    c.execute("""create table peers as with candidates as (
        select p.id,p.stamp,u.code,abs(ln(u.cap/p.cap)) dist
        from picks p join universe u on u.pre=p.pre and u.industry=p.industry and u.code!=p.code
        and u.cap between p.cap/2 and p.cap*2)
        select k.id,k.code,k.dist from candidates k asof left join raw_events r
        on k.code=r.code and k.stamp>=r.stamp
        where r.stamp is null or r.stamp<cast(k.stamp as date)-interval '1 year'
        qualify row_number() over(partition by k.id order by k.dist,k.code)<=3""")


def evaluate(c, picks, *, paper=False):
    c.register("signals", picks)
    ds = pd.read_csv(DELIST, dtype={"code":str}, parse_dates=["delist","price_date"])
    assert not ds.duplicated(["code","delist"]).any()
    c.register("delists", ds)
    exit_index = "p.exit_index" if paper else "least(p.buy+h.horizon,(select max(s) from sessions))"
    horizons = "(250)" if paper else "(250),(500)"
    c.execute(f"""create table positions as
        with legs as (select id,code,true own from signals union all select id,code,false from peers)
        select l.*,p.buy,e.dt ed,e.O/e.factor entry,h.horizon,x.s-p.buy elapsed,x.dt xd,
               idx.C/io.O-1 bench,d.delist,d.cash,d.price_date,
               case when d.delist<=x.dt then cast(d.delist as date)-1 else x.dt end mark
        from legs l join signals p using(id) join sessions t on t.s=p.buy
        cross join (values {horizons}) h(horizon)
        join sessions x on x.s={exit_index}
        left join bars e on e.code=l.code and e.s=p.buy
        left join indices io on io.Code='0000' and io.Date=t.dt
        left join indices idx on idx.Code='0000' and idx.Date=x.dt
        asof left join delists d on l.code=d.code and t.dt<d.delist
        where h.horizon=250 or year(p.stamp)<=2024""")
    legs = c.sql("""with marked as (
        select p.*,b.dt final,b.C,b.factor,
        case when not coalesce(entry>0,false) then 'no_open'
             when b.dt is null or b.dt<ed then 'missing'
             when delist<=xd and cash>0 and price_date<=xd then 'cash'
             when delist<=xd then 'delist_last'
             when b.dt=xd then 'close' when m.Code is null then 'unlisted_last' else 'missing' end method
        from positions p asof left join (select * from bars where C>0) b on p.code=b.code and p.mark>=b.dt
        left join master m on m.Code=p.code and m.Date=p.xd)
        select id,code,own,horizon,elapsed,xd,bench,method,
          case when method='cash' then cash/factor/entry-1
               when method in ('delist_last','unlisted_last','close') then C/factor/entry-1
               when method='no_open' and not own then 0 end ret
        from marked""").df()
    assert not legs.duplicated(["id","code","horizon"]).any() and legs.bench.notna().all()
    assert (legs.ret.dropna()>=-1).all() and np.isfinite(legs.ret.dropna()).all()
    own = legs[legs.own].merge(picks, on=["id","code"], validate="many_to_one")
    controls = legs[~legs.own].sort_values("code").groupby(["id","horizon"]).agg(
        peer_codes=("code",",".join), matched=("ret","size"), known=("ret","count"), control=("ret","mean"))
    controls.loc[controls.known != controls.matched, "control"] = np.nan
    own = own.join(controls, on=["id","horizon"])
    own["excess"] = own.ret - own.control
    own["topix_diff"] = own.ret - own.bench
    own["day"] = own.stamp.dt.normalize()
    own["year"] = own.stamp.dt.year
    own["era"] = np.where(own.day < REFORM, "要請前", "要請後")
    own["band"] = np.where(own.pbr < .5, "0.5未満", "0.5以上1未満")
    own["period"] = np.select([(own.horizon==250)&(own.year==2025),
                               (own.horizon==500)&(own.year==2024)], ["確認","参考"], default="開発")
    return own, legs


def describe(g):
    observed = g.ret.dropna()
    paired = g.dropna(subset=["excess"])
    daily = paired.groupby("day").excess
    positive = daily.sum().clip(lower=0)
    return dict(events=len(g), stocks=g.code.nunique(), dates=g.day.nunique(), priced=len(observed),
                paired=len(paired), partial=int((g.elapsed<g.horizon).sum()),
                mean=observed.mean(), median=observed.median(), control=paired.control.mean(),
                excess=paired.excess.mean(), median_excess=paired.excess.median(),
                topix_diff=g.topix_diff.mean(), double=(observed>=1-1e-12).mean(),
                half=(observed<=-.5+1e-12).mean(), daily_excess=daily.mean().mean(),
                top_positive_date_share=positive.max()/positive.sum() if positive.sum() else np.nan,
                max_day_count=int(g.groupby("day").size().max()))


def summarize(own):
    rows = []
    for kind, mask in [("B",own.revision | own.growth), ("A′",own.payout),
                       ("B・配当予想修正",own.revision), ("B・決算短信",own.growth)]:
        for (horizon, period), g in own[mask].groupby(["horizon","period"]):
            for split in ["all","era","band","year"]:
                groups = [("全体",g)] if split=="all" else g.groupby(split)
                for value, sub in groups:
                    rows.append(dict(event=kind,horizon=horizon,period=period,split=split,
                                     value=value,**describe(sub)))
    return pd.DataFrame(rows)


def paper_evaluation(c, as_of):
    book = ROOT/"output/paper-pbr-action"
    closes = sorted(p for p in book.glob("20??-??-??/closing.json") if p.parent.name<=str(as_of))
    if not closes:
        raise ValueError("評価日までのペーパー日次記録がありません")
    _,days,_ = market_panel(c,as_of,as_of+timedelta(days=1))
    if closes[-1].parent.name!=str(days[-1]):
        raise ValueError("評価日までの締め記録が揃っていません")
    fills = []
    matured = 0
    for path in closes:
        for f in json.loads(path.read_bytes())["fills"]:
            buy = days.index(date.fromisoformat(f["entry_day"]))
            if len(days)-1-buy<250:
                continue
            if f["side"]=="buy":
                matured += 1
            else:
                stamp = pd.Timestamp(f["stamp"])
                fills.append(dict(id=len(fills),code=f["code"],stamp=stamp,buy=buy,
                                  pre=bisect_left(days,stamp.date())-1,exit_index=days.index(date.fromisoformat(path.parent.name)),
                                  actual=f["price"]*f["qty"]/f["cost"]-1))
    print(f"満期到達 {matured} 件、決済済み {len(fills)} 件、未決済 {matured-len(fills)} 件")
    if not fills:
        return
    c.register("bought",pd.DataFrame(fills))
    picks = c.sql("""select b.*,u.industry,u.cap,u.pbr from bought b
                     left join universe u using(code,pre)""").df()
    c.register("picks",picks)
    match_peers(c)
    measured,_ = evaluate(c,picks,paper=True)
    paired = measured.dropna(subset=["control"])
    print(f"評価可能な対照 {len(paired)} 件。決済済み平均 {measured.actual.mean():+.2%}、"
          f"同一組の平均対照差 {(paired.actual-paired.control).mean():+.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-as-of",type=date.fromisoformat,help="2027年12月以降のペーパー評価日")
    args = parser.parse_args()
    if args.paper_as_of and not date(2027,12,1)<=args.paper_as_of<=pd.Timestamp.now(tz="Asia/Tokyo").date():
        parser.error("ペーパー評価日は2027年12月1日以降、実行日の当日までです")
    with TemporaryDirectory(prefix="pbr-action-") as work, temporary_duckdb(
            Path(work)/"study.db", threads="4",memory_limit="2GB",preserve_insertion_order="false") as c:
        if args.paper_as_of:
            return paper_evaluation(c,args.paper_as_of)
        first, picks = prepare(c)
        print("financial start / first event", first, picks.stamp.min(), flush=True)
        own, legs = evaluate(c,picks)
        stats = summarize(own)
        stats.to_csv(OUT/"results.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
        detail = ["code","stamp","pre_date","entry_date","horizon","xd","elapsed","revision","growth",
                  "payout","industry","pbr","cap","method","peer_codes","ret","control","excess","bench"]
        own.sort_values(["horizon","stamp","code"])[detail].to_csv(
            OUT/"events.csv",index=False,encoding="utf-8-sig",float_format="%.10g")
        print(stats[stats.split=="all"].to_string(index=False))
        print(legs.groupby(["horizon","own","method"]).size().to_string())
        print(own.groupby(["horizon","period"]).agg(n=("id","size"), earliest=("day","min"),
              min_elapsed=("elapsed","min"),
              max_elapsed=("elapsed","max"),matched=("matched","mean"),unmatched=("matched",lambda s:s.isna().sum())))


if __name__ == "__main__":
    main()
