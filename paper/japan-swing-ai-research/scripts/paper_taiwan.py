"""台湾月次売上。既存の共通ペーパー台帳に注文確定と日々の時価を記録する。"""
import csv
import json
import os
import re
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "paper_runtime/taiwan-monthly-sales-20261212"
FILE = "output/paper-no-rss/taiwan.json"
PREFIX = "paper-inputs/tw-revenue-v1"
NAME = "台湾月次売上の加速"
REFERENCE = "事後補算（参考値）"
JST = timezone(timedelta(hours=9))
CAPITAL = 5_000_000


def mapping():
    groups = {}
    for line in (STUDY/"PROPOSAL.md").read_text(encoding="utf-8-sig").splitlines():
        row = re.fullmatch(r"\| ([^|]+) \| ([0-9 ]+) \| ([0-9 ]+) \|", line)
        if row:
            groups[row[1]] = (row[2].split(), [c+"0" for c in row[3].split()])
    return groups


GROUPS = mapping()
TW = {c for codes, _ in GROUPS.values() for c in codes}
JP = {c for _, codes in GROUPS.values() for c in codes}
if len(GROUPS) != 14 or len(TW) != 35 or "2449" in TW or len(JP) != 43:
    raise ValueError("固定銘柄を確認できません")


def shift(month, offset):
    year, m = map(int, month.split("-"))
    y, m = divmod(year*12 + m-1 + offset, 12)
    return f"{y:04}-{m+1:02}"


def ranks(month, snapshots):
    months = [shift(month, -n) for n in range(16)]
    sales = {}
    with (STUDY/"taiwan_revenue.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            m, code = row["対象月"], row["台湾コード"]
            if m in months and m < "2026-12" and code in TW:
                sales[m, code] = int(row["売上_台湾ドル"])
    for m in months:
        if m >= "2026-12":
            snap = snapshots[m]
            if not snap["complete"] or set(snap["values"]) != TW or snap["month"] != m:
                raise ValueError("売上未確定")
            for code, obs in snap["values"].items():
                sales[m, code] = obs["value"]
    results = []
    for name, (tw, _) in GROUPS.items():
        fixed = [c for c in tw if all((m,c) in sales for m in months)]
        values = [sum(sales[m,c] for c in fixed) for m in months]
        if not fixed or min(values[12:]) <= 0:
            raise ValueError("売上履歴不足")
        yoy = [values[i]/values[i+12]-1 for i in range(4)]
        results.append(dict(sector=name, companies=fixed, acceleration=100*(yoy[0]-sum(yoy[1:])/3)))
    results.sort(key=lambda x: -x["acceleration"])
    if results[3]["acceleration"] == results[4]["acceleration"]:
        raise ValueError("4位同率のため要確認")
    return [dict(r, rank=i) for i,r in enumerate(results,1)]


def allocate(ranking, prices, cash):
    orders, skipped = [], []
    for sector in ranking[:4]:
        name = sector["sector"]
        left = min(1_250_000, cash/4)
        codes = sorted(GROUPS[name][1])
        lots = {c: prices[c]*100 for c in codes if c in prices}
        quantities = dict.fromkeys(lots, 0)
        while True:
            options = [(cost*(quantities[c]+1), c) for c,cost in lots.items() if cost <= left]
            if not options:
                break
            _, code = min(options)
            quantities[code] += 1
            left -= lots[code]
        for c in codes:
            item = dict(code=c, sector=name, rank=sector["rank"], qty=100*quantities.get(c,0),
                        close=prices.get(c))
            if item["qty"]:
                orders.append(item)
            else:
                skipped.append(dict(item, reason="単元未配分" if c in prices else "普通株・株価・流動性条件外"))
    return orders, skipped


def conditional_orders(prices, cash):
    # No signal while inputs are incomplete. Each possible sector has its own
    # fixed budget, so the evening can lock quantities before the 04:00 receipt.
    return {name: allocate([dict(sector=name,rank=None)],prices,cash) for name in GROUPS}


def initial():
    return dict(cash=CAPITAL, nav=CAPITAL, positions=[], realized=0, index_realized=0, benchmark=0)


def settle(day, previous, plan, bars, topix):
    cash, realized = previous["cash"], previous["realized"]
    index_realized = previous["index_realized"]
    fills, skipped, held = [], [], []
    positions = [dict(p) for p in previous["positions"]]
    # Adjust yesterday's shares only. Today's opening quote is already ex-split.
    for p in positions:
        from paper_actions import adapt_qty
        q = bars.get(p["code"], {})
        factor = q.get("factor", 1)
        p.update(adapt_qty(p, day, q))
        if factor != 1:
            p["adjustments"] = [*p.get("adjustments", []), [day, factor, p["qty"]]]
    for order in plan.get("orders", []):
        bar = bars.get(order["code"], {})
        price = bar.get("op")
        cost = (price or 0)*order["qty"]
        reason = ("権利処理確認待ち" if bar.get("factor",1)!=1 or bar.get("exrt") else "寄り値なし" if not price or price <= 0 else "終日ストップ高" if bar["locked"]
                  else "現金不足" if cost > cash else None)
        if reason:
            skipped.append(dict(order, reason=reason, cash=cash, price=price))
            continue
        cash -= cost
        lot = dict(code=order["code"], qty=order["qty"], cost=cost, entry=day,
                   due=plan["exit"], mark=price, index_open=topix[0], reference=plan["reference"])
        positions.append(lot)
        fills.append(dict(lot, side="buy", price=price))
    # Sales take place only after all opening orders, even for overdue lots.
    for p in positions:
        close = bars.get(p["code"],{}).get("cl")
        if close and close > 0:
            p["mark"] = close
        p["index_pnl"] = p["cost"]*(topix[1]/p["index_open"]-1)
        if day >= p["due"] and close and close > 0:
            proceeds = p["qty"]*close
            cash += proceeds
            realized += proceeds-p["cost"]
            index_realized += p["index_pnl"]
            fills.append(dict(p, side="sell", price=close, pnl=proceeds-p["cost"]))
        else:
            p["waiting"] = day >= p["due"]
            held.append(p)
    nav = cash + sum(p["mark"]*p["qty"] for p in held)
    return dict(day=day, cash=cash, positions=held, nav=nav, daily=nav-previous["nav"],
                realized=realized, index_realized=index_realized,
                benchmark=index_realized+sum(p["index_pnl"] for p in held),
                fills=fills, skipped=skipped, reference=plan.get("reference",False) or
                any(p["reference"] for p in positions))


def screening(db, calendar, decision):
    from market import MARKETS
    start = calendar[calendar.index(decision)-19]
    rows = db.execute("""
        with liquid as (select Code, median(Va) med from prices
            where Date between ? and ? and Code in (select unnest(?))
            group by Code having count(Va)=20 and median(Va)>=50000000)
        select m.Code,p.C from master m join prices p using(Date,Code) join liquid using(Code)
        where m.Date=? and m.Mkt in (select unnest(?)) and m.ProdCat='011' and p.C>=100
        """, [start,decision,sorted(JP),decision,list(MARKETS)]).fetchall()
    if not db.execute("select 1 from prices p join master m using(Date,Code) where p.Date=? limit 1",
                      [decision]).fetchone():
        raise ValueError("判定日の市場データ待ち")
    return dict(rows)


def bars_for_day(db, day, codes):
    topix = db.execute("select O,C from indices where Code='0000' and Date=?", [day]).fetchone()
    if not topix or not all(topix) or not db.execute(
            "select 1 from prices where Date=? and C>0 limit 1", [day]).fetchone():
        raise ValueError("東証日足待ち")
    bars = db.execute("""select Code,O,C,AdjFactor,ExRT,UL='1' and H=L from prices
                         where Date=? and Code in (select unnest(?))""", [day,sorted(codes)]).fetchall()
    return {c:dict(op=o,cl=cl,factor=f,exrt=k,locked=lock) for c,o,cl,f,k,lock in bars}, topix


def read_snapshot(client, month):
    from botocore.exceptions import ClientError
    try:
        response = client.get_object(Bucket="japan-swing-data", Key=f"{PREFIX}/{month}/observations.json")
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("NoSuchKey","404"):
            return None
        raise
    with response["Body"] as stream:
        snap = json.load(stream)
    if snap["month"] != month or snap["due"][:7] != shift(month,1) or not set(snap["values"]) <= TW:
        raise ValueError("売上対象月・銘柄の不一致")
    return snap


def empty_book():
    return dict(name=NAME, capital=CAPITAL, snapshots={}, plans={}, days={}, pending={})


def advance(book, now, calendar, db, get_snapshot):
    today = now.astimezone(JST).date().isoformat()
    through = max(d for d in calendar if d < today or (d == today and now.hour >= 19))
    snapshots, plans, days = book["snapshots"], book["plans"], book["days"]
    previous = days[max(days)] if days else initial()

    def close_until(limit):
        nonlocal previous
        for d in calendar:
            if d > limit or d <= previous.get("day","") or not plans or d < min(plans):
                continue
            plan = plans.get(d,{})
            codes = {p["code"] for p in previous["positions"]+plan.get("orders",[])}
            if codes:
                bars, topix = bars_for_day(db, d, codes)
            else:
                bars, topix = {}, (1,1)
            days[d] = previous = settle(d, previous, plan, bars, topix)

    month = shift("2026-12", len(plans))
    while shift(month,1)+"-10" <= today:
        snap = get_snapshot(month)
        if not snap:
            # Never book a zero-return entry day before its inputs have arrived.
            close_until(min(through, shift(month,1)+"-10"))
            return "台湾取引日・入力待ち"
        due = snap["due"]
        if due > today:
            break
        close_until(min(due, through))
        i = bisect_right(calendar,due)
        if i+9 >= len(calendar):
            raise ValueError("東証カレンダー待ち")
        decision, entry, exit_day = calendar[i-1], calendar[i], calendar[i+9]
        if decision > through:
            break
        pending = book["pending"]
        if month not in pending:
            prices = screening(db,calendar,decision)
            pending[month] = dict(prices=prices, cash=previous["cash"], frozen_at=now.isoformat(),
                                  conditional=conditional_orders(prices,previous["cash"]),
                                  decision=decision, entry=entry, exit=exit_day, due=due)
        frozen = pending[month]
        snapshots[month] = snap
        if not snap["complete"]:
            return "売上不足・順位未作成"
        if (frozen["decision"], frozen["entry"], frozen["exit"], frozen["due"]) != (decision,entry,exit_day,due):
            raise ValueError("取引日変更・要確認")
        ranking = ranks(month, snapshots)
        orders, skipped = [], []
        for row in ranking[:4]:
            buys, rejected = frozen["conditional"][row["sector"]]
            orders.extend(dict(o, rank=row["rank"]) for o in buys)
            skipped.extend(dict(o, rank=row["rank"]) for o in rejected)
        # Both inputs are immutable at the later of the two recorded times.
        stamp = max(frozen["frozen_at"],snap["completed"])
        reference = snap["slot"] == "late" or stamp >= entry+"T09:00:00"
        plans[entry] = dict(**frozen, month=month, ranking=ranking, orders=orders, skipped=skipped,
                            sealed_at=stamp, recorded_at=now.isoformat(), reference=reference)
        del pending[month]
        month = shift(month,1)
    close_until(through)
    return "complete"


def step(job, calendar, now, root=ROOT):
    from research_workspace import temporary_duckdb
    from r2_cache import FileLock, publish
    import boto3
    from botocore.config import Config
    path = root/FILE
    result = dict(step=NAME, failed=False, status="complete")
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(path)+".lock", timeout=4):
            before = path.read_bytes() if path.exists() else None
            book = json.loads(before) if before else empty_book()
            # Morning refresh is only needed while waiting for the monthly file.
            day = now.date().isoformat()
            if day >= "2027-01-10" and (job != "prepare" or
                    shift("2026-12",len(book["plans"])+1)+"-10" <= day):
                archive = root.parent/"japan-swing-trading/data/clean"
                client = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"],
                                      config=Config(connect_timeout=3,read_timeout=6,retries={"total_max_attempts":2}))
                with temporary_duckdb(threads=2) as db:
                    for name in ("prices","master","indices"):
                        parts = sorted(str(p) for p in (archive/name).glob("*.parquet") if p.stem >= "2026-11")
                        db.read_parquet(parts,union_by_name=True).create_view(name)
                    result["status"] = advance(book,now,calendar,db,lambda m: read_snapshot(client,m))
                    result["attention"] = result["status"] != "complete"
            if before is None or book != json.loads(before):
                publish(path,book)
                result.update(ledger_changed=True, journal_revision=True)
    except Exception as exc:
        result.update(attention=True, status="要確認", detail=type(exc).__name__)
    return result
