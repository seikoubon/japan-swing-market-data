"""日次の終了開示・1306ヘッジの独立ペーパー台帳。"""
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_DOWN
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
from zoneinfo import ZoneInfo

from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
BOOK = ROOT / "output/paper-buyback-end"
NAME = "自社株買い終了・1306ヘッジ"
JST = ZoneInfo("Asia/Tokyo")
FIRST = "2026-12-12"
NET_CAP_FROM = "2026-12-28"
LIMIT = 1_000_000
SLOTS = 25
ETF = "13060"
PREFIX = "paper-inputs/disclosure-index/v1"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    from r2_cache import publish
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, data)


def classify(title):
    t = "".join(unicodedata.normalize("NFKC", title).split())
    if not ("自己株式" in t or "自己の株式" in t) or "取得" not in t:
        return None
    if re.search("訂正|差替|取り消し|取消し|英文|English", t) or re.search(
            "ToSTNeT|立会外|公開買付|信託|消却|処分|子会社|譲渡制限|取締役会決議|取得枠の設定", t, re.I):
        return None
    if "終了" in t or "完了" in t:
        return "end"
    return "progress" if "取得状況" in t else None


def notices(rows, day):
    cutoff = str(date.fromisoformat(day)-timedelta(days=90))
    history = {}
    ends = {}
    for doc in sorted(rows, key=lambda r: (r["publication"], r["id"])):
        d, code = doc["publication"][:10], doc["code"]
        if not cutoff <= d <= day or not re.fullmatch("[0-9][0-9A-Z]{3}0", code):
            continue
        kind = classify(doc["title"])
        history.setdefault((code, d), set()).add(kind)
        if d == day and kind == "end":
            ends.setdefault(code, doc)
    prior = {}
    for (code, d), kinds in history.items():
        if d < day and "progress" in kinds and "end" not in kinds:
            prior[code] = max(prior.get(code, ""), d)
    return [dict(doc, previous=prior[code]) for code, doc in ends.items()
            if code in prior and "progress" not in history[code, day]]


def screen(c, rows, day, calendar):
    from market import MARKETS
    if not rows:
        return []
    start = calendar[calendar.index(day)-19]
    # Both sources report millions of yen. Keep the original positive-cap rule.
    source = "valuation" if day >= NET_CAP_FROM else "prices"
    matches = c.execute(f"""with liquid as (
        select Code, median(Va) liquidity from prices where Date between ? and ?
        and Code in (select unnest(?)) group by Code having count(Va)=20 and median(Va)>=100000000)
        select m.Code from master m join liquid using(Code)
        join prices p on p.Code=m.Code and p.Date=m.Date where m.Date=?
        and exists (select 1 from {source} v where v.Date=m.Date and v.Code=m.Code
                    and isfinite(try_cast(v.MktCap as double)) and try_cast(v.MktCap as double)>0)
        and m.ProdCat='011' and m.Mrgn='2' and m.Mkt in (select unnest(?))""",
        [start, day, [r["code"] for r in rows], day, list(MARKETS)]).fetchall()
    codes = {row[0] for row in matches}
    return sorted((row for row in rows if row["code"] in codes), key=lambda r: (r["publication"], r["code"]))


def snapshot(s3, day, phase):
    try:
        obj = s3.get_object(Bucket="japan-swing-data", Key=f"{PREFIX}/{day}/{phase}.json")
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None
        raise
    with obj["Body"] as stream:
        data = json.load(stream)
    if data["day"] != day or data["phase"] != phase:
        raise ValueError("索引の日付・取得枠が不一致")
    data["stored"] = obj["LastModified"].astimezone(JST).isoformat()
    data["etag"] = obj["ETag"]
    return data


def plan(c, snap, day, target, calendar, positions):
    cutoff = datetime.combine(date.fromisoformat(day), time(20), JST)
    result = dict(day=day, target=target, status="取得失敗", orders=[], skipped=[], seen=[])
    if not snap or snap["status"] != "ok":
        return result
    result.update(etag=snap["etag"], stored=snap["stored"], received=snap["received"])
    if datetime.fromisoformat(snap["stored"]) >= cutoff or datetime.fromisoformat(snap["received"]) > cutoff:
        result["status"] = "締切後の保存"
        return result
    result["seen"] = [r["id"] for r in snap["rows"] if r["publication"][:10] == day and classify(r["title"]) == "end"]
    for table in ("master", "prices"):
        if not c.execute(f"select exists(select 1 from {table} where Date=?)", [day]).fetchall()[0][0]:
            result["status"] = "当日市場データ欠落"
            return result
    candidates = notices(snap["rows"], day)
    result["market_cap_source"] = "valuation_net" if day >= NET_CAP_FROM else "prices_listed"
    if candidates and day >= NET_CAP_FROM:
        available, unique = c.execute("""select
            countif(isfinite(try_cast(MktCap as double)) and try_cast(MktCap as double)>0),
            count(*)=count(distinct Code) from valuation where Date=?""", [day]).fetchall()[0]
        if not available or not unique:
            result["status"] = "当日時価総額欠落" if not available else "当日時価総額重複"
            return result
    docs = screen(c, candidates, day, calendar)
    result["status"] = "確定"
    flags = snap.get("flags", {})
    free = max(0, SLOTS-len(positions))
    for doc in docs:
        code = doc["code"]
        jsf, jpx = flags.get("jsf"), flags.get("jpx")
        row = dict(doc, pair=day+"/"+code, broker="未確認",
                   jpx_next=None if jpx is None else code in jpx,
                   jsf=None if jsf is None else [f for f in jsf if f["code"] == code and f["effective"] <= target])
        if len(result["orders"]) < free:
            result["orders"].append(row)
        else:
            result["skipped"].append(dict(row, reason="同時25組の上限"))
    return result


def quotes(c, day, codes):
    if not codes:
        return {}
    rows = c.execute("""select Code,O,Vo,(O=L and LL='1'),(O=H and UL='1'),AdjFactor
                        from prices where Date=? and Code in (select unnest(?))""", [day, sorted(codes)]).fetchall()
    return {code: dict(price=op, ready=bool(op and op>0 and vol and vol>0), lower=low, upper=high,
                       factor=factor) for code, op, vol, low, high, factor in rows}


def settle(day, calendar, positions, orders, bars):
    opened, closed, skipped, held, deferred = [], [], [], [], []
    hedge = bars.get(ETF, {})
    for old in positions:
        p = old.copy()
        stock = bars.get(p["code"], {})
        for bar, qty, entry in ((stock, "qty", "entry"), (hedge, "etf_qty", "etf_entry")):
            factor = bar.get("factor") or 1
            p[qty] /= factor
            p[entry] *= factor
        if calendar.index(day)-calendar.index(p["entry_day"]) >= 5:
            if stock.get("ready") and hedge.get("ready") and not stock["upper"]:
                pnl = (p["entry"]-stock["price"])*p["qty"] + (hedge["price"]-p["etf_entry"])*p["etf_qty"]
                closed.append(dict(p, exit=stock["price"], etf_exit=hedge["price"], exit_day=day,
                                   price_pnl=round(pnl, 4)))
                continue
            deferred.append(dict(pair=p["pair"], reason="買戻し上限または片脚の寄りなし"))
        held.append(p)
    for order in orders:
        stock = bars.get(order["code"], {})
        reason = None
        if not stock.get("ready") or not hedge.get("ready"):
            reason = "片脚の寄りなし"
        elif stock["lower"]:
            reason = "売り下限寄り"
        else:
            op, etf = Decimal(str(stock["price"])), Decimal(str(hedge["price"]))
            qty = int(Decimal(LIMIT) // (op*100))*100
            units = int((op*qty/(etf*10)).quantize(Decimal(1), rounding=ROUND_HALF_DOWN))*10
            if not qty or not units:
                reason = "売買単位未満"
        if reason:
            skipped.append(dict(order, reason=reason))
            continue
        pos = dict(order, qty=qty, entry=float(op), etf_qty=units, etf_entry=float(etf), entry_day=day,
                   reverse_fee=None, reverse_fee_status="未記録")
        held.append(pos)
        opened.append(pos)
    return dict(day=day, opened=opened, closed=closed, skipped=skipped, positions=held, deferred=deferred)


def audit(book, samples, today, calendar):
    """Keep first late sighting per disclosure even if a later snapshot drops it."""
    path = book/"late.json"
    late = read(path)["disclosures"] if path.exists() else {}
    original = len(late)
    known = {}
    for snap in samples:
        if not snap or snap["status"] != "ok":
            continue
        for doc in snap["rows"]:
            day = doc["publication"][:10]
            if day < FIRST or day > today or day not in calendar or classify(doc["title"]) != "end":
                continue
            if datetime.fromisoformat(snap["received"]) <= datetime.combine(date.fromisoformat(day), time(20), JST):
                # A timely fetch can still have missed the durable-storage cutoff.
                if datetime.fromisoformat(snap["stored"]) < datetime.combine(date.fromisoformat(day), time(20), JST):
                    continue
            if day not in known:
                receipt = book/day/"decision.json"
                if not receipt.exists():
                    continue
                known[day] = set(read(receipt)["seen"])
            if doc["id"] not in known[day] and doc["id"] not in late:
                late[doc["id"]] = dict(doc, first_late_snapshot=snap["stored"], status="遅着・売買なし")
    if len(late) != original:
        by_day = {}
        for doc in late.values():
            row = by_day.setdefault(doc["publication"][:10], {"count": 0, "codes": []})
            row["count"] += 1
            if doc["code"] not in row["codes"]:
                row["codes"].append(doc["code"])
        save(path, dict(count=len(late), days=by_day, disclosures=late))


def post_fees(book, samples):
    path = book/"fees.json"
    charged = read(path) if path.exists() else {}
    dirty = False
    for snap in samples:
        for day, rates in (snap or {}).get("reverse_fees", {}).items():
            closing = book/day/"closing.json"
            if not closing.exists():
                continue
            for p in read(closing)["positions"]:
                rate = rates.get(p["code"])
                if rate is None:
                    continue
                row = dict(rate=rate, qty=p["qty"], yen=round(rate*p["qty"], 4))
                record = charged.setdefault(p["pair"], {})
                if record.get(day) != row:
                    record[day] = row
                    dirty = True
    if dirty:
        save(path, charged)


def update(day, calendar, s3, archive, book=BOOK):
    from research_workspace import temporary_duckdb
    from r2_cache import FileLock
    from bisect import bisect_right
    book.mkdir(parents=True, exist_ok=True)
    with FileLock(str(book/".lock")), temporary_duckdb(threads=2) as c:
        for name in ("prices", "master"):
            c.read_parquet(str(archive/"clean"/name/"*.parquet"), union_by_name=True).create_view(name)
        through = max(d for d in calendar if d <= day)
        if read(archive/"state.json")["incremental_update"]["end"] < through:
            raise ValueError("市場データの対象営業日待ち")
        previous = sorted(book.glob("20??-??-??/closing.json"))
        state = read(previous[-1]) if previous else {"positions": [], "day": ""}
        for session in (s for s in calendar if FIRST <= s <= through and s > state["day"]):
            source = calendar[calendar.index(session)-1]
            decision_path = book/source/"decision.json"
            orders = read(decision_path)["orders"] if decision_path.exists() else []
            codes = {p["code"] for p in [*orders, *state["positions"]]}
            bars = quotes(c, session, codes | {ETF}) if codes else {}
            # Drain even a single aggregate row before read_parquet reuses this connection.
            if codes and not c.execute("select count(*) from prices where Date=?", [session]).fetchall()[0][0]:
                raise ValueError("約定日の価格未収録")
            state = settle(session, calendar, state["positions"], orders, bars)
            save(book/session/"closing.json", state)
        def retrieve(phase):
            try:
                return snapshot(s3, day, phase)
            except Exception as exc:
                return dict(status="failed", error=type(exc).__name__)
        evening = retrieve("evening")
        receipt = book/day/"decision.json"
        if day in calendar and not receipt.exists():
            target = calendar[bisect_right(calendar, day)]
            if day >= NET_CAP_FROM:
                folder = archive/"clean"/"valuation"
                if any(folder.glob("*.parquet")):
                    c.read_parquet(str(folder/"*.parquet"), union_by_name=True).create_view("valuation")
                else:
                    c.execute("create view valuation as select Date,Code,NULL::double MktCap from prices where false")
            # An unavailable index permanently closes this session to new entries.
            decision = plan(c, evening, day, target, calendar, state["positions"])
            if evening and evening.get("error"):
                decision["error"] = evening["error"]
            save(receipt, decision)
        samples = [retrieve("morning"), evening]
        audit(book, samples, day, calendar)
        post_fees(book, samples)
        return read(receipt)["status"] if receipt.exists() else "休場日"


def evening_step(day, calendar):
    import boto3
    from botocore.config import Config
    step = dict(step="自社株買い終了", status="complete", failed=False)
    try:
        s3 = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"],
                          config=Config(connect_timeout=4, read_timeout=12, retries={"total_max_attempts": 2}))
        status = update(day, calendar, s3, ROOT.parent/"japan-swing-trading/data")
        step.update(status=status, attention=status not in ("確定", "休場日"))
    except Exception as exc:
        step.update(status="要確認", attention=True, detail=type(exc).__name__)
    return step
