"""前夜に確定する低PBR増配Bの独立ペーパー口座。"""
from bisect import bisect_left
from datetime import date, datetime, time, timedelta
from hashlib import sha256
import json
from math import floor
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import pandas as pd
from dateutil.relativedelta import relativedelta

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "paper_runtime/pbr-action-20261212"
sys.path[:0] = [str(STUDY), str(ROOT), str(ROOT/"scripts")]
from pbr_action import disclosures
from market import MARKETS, TSE_FULL_DAY_HALT
from research_workspace import temporary_duckdb
from r2_cache import FileLock, publish

NAME = "低PBR増配B（0.5倍未満）"
FIRST = "2026-12-14"
REGISTER = "2026-12-11"
JST = ZoneInfo("Asia/Tokyo")
FIRST_WINDOW = datetime(2026,12,10,20)
CAPITAL = 15_000_000
BOOK = ROOT / "output/paper-pbr-action"
ARCHIVE = ROOT.parent / "japan-swing-trading/data"
YEAR = relativedelta(years=1)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, data)


def views(c, archive):
    for name in ("prices","calendar","financials","valuation","master"):
        c.read_parquet(str(archive/"clean"/name/"*.parquet"), union_by_name=True).create_view("source_"+name)


def eligible(c, cutoff, prior, processed):
    # On subsequent nights only replay the issuer histories for new disclosure batches.
    local = cutoff.astimezone(JST).replace(tzinfo=None)
    c.execute("""create temp table known as select *, DiscDate + cast(DiscTime as time) stamp
        from source_financials where DiscDate + cast(DiscTime as time)<=?
        and try_cast(_observed_at as timestamptz)<=?""",[local,cutoff])
    candidates = c.execute("""select Code,stamp,string_agg(distinct cast(DiscNo as varchar),',' order by cast(DiscNo as varchar))
        from known where stamp>=?
        and (contains(DocType,'FinancialStatements') or DocType='DividendForecastRevision')
        group by Code,stamp order by stamp,Code""",[FIRST_WINDOW]).fetchall()
    new = [(code,t,ids) for code,t,ids in candidates if (code,t.isoformat(),ids) not in processed]
    if prior is not None and not new:
        return [], [], {}
    if prior is None:
        c.execute("create view financials as select * from known")
    else:
        c.execute("create temp table active_codes as select unnest(?) code", [sorted({r[0] for r in new})])
        c.execute("create view financials as select k.* from known k semi join active_codes a on k.Code=a.code")
    signals = disclosures(c, before=local.date()+timedelta(days=1))
    signals = signals[signals.revision | signals.growth].copy()
    fresh = {(code,t):ids for code,t,ids in new}
    if prior is not None:
        signals = signals[[key in fresh for key in zip(signals.code,signals.stamp)]]
    docs = [(code,t.isoformat(),ids) for code,t,ids in new]
    if signals.empty:
        return [], docs, {}
    days = [r[0] for r in c.execute("""select Date from source_calendar where HolDiv in ('1','2')
                 and Date<>? order by Date""",[TSE_FULL_DAY_HALT]).fetchall()]
    signals["idx"] = [bisect_left(days,t.date())-1 for t in signals.stamp]
    signals = signals[signals.idx>=19].copy()
    signals["pre"] = [days[i] for i in signals.idx]
    signals["start20"] = [days[i-19] for i in signals.idx]
    c.register("signals",signals)
    rows = c.execute("""with screened as (
        select s.*,v.PBR,m.CoName company from signals s
        join source_valuation v on v.Code=s.code and v.Date=s.pre
        join source_master m on m.Code=s.code and m.Date=s.pre
        where v.PBR>0 and v.PBR<0.5 and m.Mkt in (select unnest(?))
        and m.ProdCat='011' and right(m.Code,1)='0')
        select s.code,s.stamp,s.pre,s.PBR,s.company,s.revision,s.growth,
            median(coalesce(p.Va,0)) liq from screened s join source_prices p on p.Code=s.code
            and p.Date between s.start20 and s.pre and p.Date<>? group by all
        having count(*)=20 and median(coalesce(p.Va,0))>=20000000 order by s.stamp,s.code""",
        [list(MARKETS),TSE_FULL_DAY_HALT]).fetchall()
    last = dict(prior or {})
    accepted = []
    for code,stamp,pre,pbr,company,revision,growth,liq in rows:
        if code in last and stamp.date() <= date.fromisoformat(last[code])+YEAR:
            continue
        last[code] = stamp.date().isoformat()
        if (code,stamp) in fresh:
            accepted.append(dict(code=code, stamp=stamp.isoformat(), pre=pre.isoformat(),pbr=pbr,
                                 disc_nos=fresh[code,stamp],company=company,revision=revision,growth=growth,liquidity=liq))
    return accepted, docs, last


def size_orders(events, quotes, cash, invested=0):
    orders, skips = [], []
    available = min(cash,max(0,CAPITAL-invested))
    for event in events:
        price = quotes.get(event["code"])
        if not price or price<=0:
            skips.append(dict(**event,reason="基準終値なし",cash=cash,available=available))
            continue
        qty = max(1,floor(150000/(100*price)))*100
        row = dict(**event,qty=qty,reference=price)
        if price*qty > available:
            skips.append(dict(**row,reason="資金不足（前夜予約）",cash=cash,available=available))
        else:
            orders.append(row)
            available -= price*qty
    return orders, skips


def mature(entry, day, calendar):
    return bisect_left(calendar,day)-bisect_left(calendar,entry)>=250


def plan(c, book, target, decision, calendar, cutoff, manifest, state):
    old = sorted(p for p in book.glob("20??-??-??/plan.json") if p.parent.name<target)
    processed = set()
    last = None
    for path in old:
        saved = read(path)
        processed.update(tuple(x) for x in saved["processed"])
        last = saved["last_event"]
    events, docs, updated = eligible(c, cutoff, last, processed)
    quotes = dict(c.execute("select Code,C from source_prices where Date=? and Code in (select unnest(?))",
                  [decision,[e["code"] for e in events]]).fetchall()) if events else {}
    orders, skipped = size_orders(events,quotes,state["cash"],sum(p["cost"] for p in state["positions"]))
    return dict(day=target,decision=decision,cutoff=cutoff.isoformat(),manifest=manifest,processed=docs,
                last_event=updated or last or {},orders=orders,skipped=skipped,cash=state["cash"],
                sells=[p for p in state["positions"] if mature(p["entry_day"],target,calendar)])


def settle(day, calendar, state, plan_data, bars, listed):
    cash = state["cash"]
    available = min(cash,max(0,CAPITAL-sum(p["cost"] for p in state["positions"])))
    fills, skipped, positions = [], list(plan_data.get("skipped",[])), []
    for row in plan_data.get("orders",[]):
        code, qty = row["code"],row["qty"]
        price = bars.get(code,(None,))[0]
        if code in bars and (bars[code][2]!=1 or (len(bars[code])>3 and bars[code][3])):
            skipped.append(dict(row,cash=cash,available=available,reason="権利処理確認待ち"))
            continue
        if not price or price<=0 or price*qty>available:
            reason = "資金不足（寄り）" if price and price>0 else "寄り値なし"
            skipped.append(dict(**row,cash=cash,available=available,reason=reason))
            continue
        cash -= price*qty
        available -= price*qty
        pos = dict(code=code,stamp=row["stamp"],entry_day=day,entry_price=price,qty=qty,
                   cost=price*qty,mark=bars[code][1] or price)
        fills.append(dict(**pos,side="buy",price=price))
        positions.append(pos)
    for original in state["positions"]:
        pos = dict(original)
        code = pos["code"]
        from paper_actions import adapt_qty
        _, close, factor, *rights = bars.get(code,(None,None,1))
        pos = adapt_qty(pos,day,dict(factor=factor,exrt=rights[0] if rights else None))
        if factor==1:
            pos["qty"] /= factor
            pos["mark"] *= factor
        if close and close>0:
            pos["mark"] = close
        if mature(pos["entry_day"],day,calendar) and close and close>0:
            cash += pos["qty"]*close
            fills.append(dict(**pos,side="sell",price=close,pnl=pos["qty"]*close-pos["cost"]))
        else:
            pos["status"] = ("権利確認中" if code not in listed else
                             "満期終値待ち" if mature(pos["entry_day"],day,calendar) else "保有")
            positions.append(pos)
    assert cash>=0
    return dict(day=day,cash=cash,positions=positions,nav=cash+sum(p["mark"]*p["qty"] for p in positions),
                previous_nav=state["nav"],fills=fills,skipped=skipped,planned="cutoff" in plan_data)


def update(evening, calendar, now, *, book=BOOK, archive=ARCHIVE):
    target = (date.fromisoformat(evening)+timedelta(days=1)).isoformat()
    can_plan = target in calendar and target>=FIRST
    if evening<FIRST and not can_plan:
        return False
    if now.date().isoformat()!=evening or now.hour<20:
        raise ValueError("前夜の処理時間外")
    book.mkdir(parents=True,exist_ok=True)
    with FileLock(str(book/".lock")), temporary_duckdb(threads="3") as c:
        closes = sorted(book.glob("20??-??-??/closing.json"))
        state = read(closes[-1]) if closes else dict(day="",nav=CAPITAL,cash=CAPITAL,positions=[])
        pending = [d for d in calendar if FIRST<=d<=evening and d>state["day"]]
        plan_path = book/target/"plan.json"
        can_plan = can_plan and not plan_path.exists()
        if not pending and not can_plan:
            return False
        through = max(d for d in calendar if d<=evening)
        checkpoint = read(archive/"state.json")["incremental_update"]
        if checkpoint["end"]<through:
            raise ValueError(f"{through} の市場データ待ち")
        views(c,archive)
        for d in pending:
            if not c.execute("select count(C) from source_prices where Date=?",[d]).fetchone()[0]:
                raise ValueError(f"{d} の日足待ち")
            path = book/d/"plan.json"
            sealed = read(path) if path.exists() else {}
            codes = sorted({p["code"] for p in [*state["positions"],*sealed.get("orders",[])]})
            bars = {code:(o,cl,f,k) for code,o,cl,f,k in c.execute("""select Code,O,C,
                  AdjFactor,ExRT from source_prices
                  where Date=? and Code in (select unnest(?))""",[d,codes]).fetchall()} if codes else {}
            listed = {r[0] for r in c.execute("select Code from source_master where Date=?",[d]).fetchall()}
            if not listed:
                raise ValueError(f"{d} の銘柄マスター待ち")
            state = settle(d,calendar,state,sealed,bars,listed)
            save(book/d/"closing.json",state)
        if can_plan:
            receipt = read(ROOT/"paper_runtime/earnings-max-paper-20261123/live/r2/overnight"/(target+".json"))
            cutoff = datetime.fromisoformat(receipt["retrieved_at"]).astimezone(JST)
            if cutoff.date().isoformat()!=evening or cutoff.hour<20 or cutoff>now:
                raise ValueError("前夜の共通受信証跡待ち")
            pin = Path(os.environ["PAPER_CLOUD_MARKET_MANIFEST"])
            if sha256(pin.read_bytes()).hexdigest()!=receipt["manifest_sha256"]:
                raise ValueError("共通市場版と前夜受信版の不一致")
            for table,col in [("valuation","PBR"),("master","Mkt"),("prices","C")]:
                if not c.execute(f"select count({col}) from source_{table} where Date=?",[through]).fetchone()[0]:
                    raise ValueError(f"{through} の {table} 待ち")
            from paper_earnings.source import closed_financials_verified
            for closed in pd.date_range(date.fromisoformat(through)+timedelta(days=1),evening):
                if not closed_financials_verified(checkpoint,closed.date().isoformat(),cutoff,
                                                  evening=closed.date()==cutoff.date()):
                    raise ValueError("休場日の財務取得確認待ち")
            data = plan(c,book,target,through,calendar,cutoff,receipt["manifest_sha256"],state)
            if datetime.now(JST).date().isoformat()!=evening:
                raise ValueError("注文確定期限超過")
            data["sealed_at"] = datetime.now(JST).isoformat()
            save(plan_path,data)
        return True


def evening_step(day, calendar, now):
    try:
        changed = update(day,calendar,now)
        return dict(step="低PBR増配B",status="complete",failed=False,journal_revision=changed)
    except Exception as exc:
        return dict(step="低PBR増配B",status="pending",failed=True,error_type=type(exc).__name__)
