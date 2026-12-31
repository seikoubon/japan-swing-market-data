"""Read the local paper ledgers and export the records used by the private journal."""
import argparse
import csv
import gzip
import json
import math
import re
import sqlite3
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unicodedata import normalize

JST = timezone(timedelta(hours=9))
DATE = re.compile(r"20\d\d-\d\d-\d\d")
HOLDOUT = ("JG04", "NY003", "NZ003", "QH002")
PAIRS = ("A09+H04", "A08+SW-020", "D04+SW-015", "BS07+D05", "A08", "A09", "H04", "SW-020")
EARNINGS = {"earnings_max": "決算前買い", "momentum": "通常モメンタム"}
GROUPS = {
    "寄り引け": HOLDOUT,
    "基本戦略": PAIRS,
    "決算前買い比較": tuple(EARNINGS.values()),
    "その他スイング": ("IDR26", "NZ001", "S2-D", "H206+R076"),
}
RETIRED = {"NY003": "2026-11-25", "NZ003": "2026-11-25", "QH002": "2026-11-25", "NZ001": "2026-11-25"}


def number(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result):
        return None
    return int(result) if result.is_integer() else round(result, 4)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else None


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def folders(book):
    return (p for p in sorted(book.iterdir()) if p.is_dir() and DATE.fullmatch(p.name))


def make_record(day, account, status, orders, fills=None, *, nav=None, realized=None, base=None, holdings=None,
                benchmark=None, refreshed="", notice="", trades=(), positions=None):
    row = dict(day=day, account=account, status=status, orders=orders, fills=fills, nav=number(nav),
                realized=number(realized), base=number(base), holdings=holdings, benchmark=number(benchmark),
                refreshed=refreshed, notice=notice, trades=list(trades))
    if positions is not None or holdings == 0:
        row["closing_positions"] = positions if positions is not None else []
    return row


def holding(code, shares, cost, entry, restricted=False):
    return dict(code=code, shares=float(shares) if number(shares) is not None else None,
                cost=float(cost) if number(cost) is not None else None, entry_date=entry,
                restricted=bool(restricted))


def swing_positions(checkpoint):
    return [holding(p["code"], p["shares"], p["cost"], p["entry_date"], p.get("restricted"))
            for p in checkpoint["positions"]]


def pair_positions(checkpoint):
    return [holding(p["code"], p["shares"] / p["factor"], p["cost"], p["entry_day"], p.get("frozen"))
            for p in checkpoint["positions"]]


def earnings_positions(state, side):
    result = []
    for pair in state["open"]:
        p = pair["legs"][side]
        if not p["closed"]:
            result.append(holding(p["code"], p["units"], pair["principal"], p["entry"], p.get("blocked")))
    return result


def trade(code, side, status, shares=None, entry=None, exit_price=None, pnl=None, reason="", strategy="", company="",
          topix=None, peer=None, costs=None):
    return dict(code=code, side=side, status=status, shares=number(shares), entry=number(entry), exit=number(exit_price),
                pnl=number(pnl), reason=reason, strategy=strategy, company=company, topix=number(topix),
                peer=number(peer), costs=number(costs))


def total(rows, key):
    return sum(x[key] for x in rows if x[key] is not None)


def holdout_records(book):
    for account in HOLDOUT:
        for path in folders(book / account):
            seal, close = (read(path / filename) for filename in ("confirmation.json", "closing.json"))
            reference = (close or {}).get("reconstruction")
            if reference:
                seal = reference
            if seal is None:
                pending = read(path / "data-status.json")
                if pending:
                    yield make_record(path.name, account, "朝の記録待ち", None, notice=pending.get("reason", ""))
                continue
            confirmed = {r["code"]: r for r in csv_rows(path / ("reference-orders.csv" if reference else "confirmed.csv")) if r.get("plan_status") == "submit"}
            if close is None:
                orders = [trade(c, r["side"], "判定待ち", r["shares"], company=r.get("company_name", ""))
                          for c, r in confirmed.items()]
                yield make_record(path.name, account, "締め待ち", seal["orders"], refreshed=seal.get("saved_jst", ""),
                                  trades=orders)
                continue
            fills = csv_rows(path / "fills.csv")
            if close["fills"] and not fills:
                raise ValueError(f"{account} {path.name}: missing fills.csv")
            orders = [trade(r["code"], r["side"], "理論約定" if float(r["filled"]) > 0 else "未約定",
                            r["filled"] if float(r["filled"]) > 0 else r.get("shares"),
                            r.get("open_yen") if float(r["filled"]) > 0 else None,
                            r.get("close_yen") if r["pnl"] != "" else None,
                            r.get("pnl") if float(r["filled"]) > 0 else None,
                            r.get("execution_note") or r.get("status", ""),
                            company=confirmed.get(r["code"], {}).get("company_name", ""))
                      for r in fills if r.get("plan_status") == "submit" or float(r["filled"]) > 0]
            yield make_record(path.name, account, ("要確認・" if close["requires_review"] else "") + "事後補算（参考値）" if reference else "要確認" if close["requires_review"] else "締め済み",
                              seal["orders"], close["fills"], nav=close["end_nav"], base=close["start_nav"],
                              realized=close["reference_pnl_0bp"], holdings=0, refreshed=close["saved_jst"],
                              notice=reference["note"] if reference else "往復0bpの参照損益", trades=orders)


def swing_order(order):
    filled = order.get("state") == "filled"
    return trade(order["code"], order.get("side", "buy"),
                 "理論約定" if filled else "未約定" if order.get("state") == "unfilled" else "判定待ち",
                 order.get("shares"), order.get("price") if filled else None,
                 reason=order.get("reason", ""), company=order.get("company_name", ""))


def swing_trade(row):
    return trade(row["code"], "sell", "決済", row.get("shares"), row.get("entry_price"),
                 row.get("exit_price", row.get("price")), row.get("pnl"), row.get("reason", ""),
                 company=row.get("company_name", ""), topix=row.get("topix_pnl_yen"), peer=row.get("peer_pnl_yen"),
                 costs=row.get("reference_cost_yen"))


def swing_records(book, account):
    for path in folders(book):
        name = "morning.json" if account == "IDR26" else "buy-confirmation.json"
        morning, close = read(path / name), read(path / "closing.json")
        if not morning and not close:
            continue
        if not close:
            orders = [swing_order(r) for r in morning["orders"]]
            yield make_record(path.name, account, "締め待ち", len(orders), trades=orders,
                              refreshed=morning.get("confirmed_jst", ""))
            continue
        buys = [swing_order(r) for r in close["opening_orders" if account == "IDR26" else "buys"]]
        exits = [swing_trade(r) for r in close["settled_trades" if account == "IDR26" else "sales"]
                 if r.get("state", "filled") == "filled"]
        orders = len(morning["orders"]) if morning else None
        status = "締め済み" if morning else "朝の記録なし"
        if account == "IDR26" and not morning and close.get("morning", {}).get("reason") == "前夜の注文確定記録がありません":
            status = "前夜の確定なし"
        notice = "テスト停止により終値で決済" if close.get("test_stop") else ""
        if reference := close.get("reconstruction"):
            status, notice, orders = "事後補算（参考値）", reference["note"], len(reference["orders"])
        yield make_record(path.name, account, status, orders, sum(r["status"] == "理論約定" for r in buys),
                          nav=close["equity"], realized=total(exits, "pnl"), base=2_000_000, notice=notice,
                          holdings=len(close["checkpoint"]["positions"]), refreshed=close.get("closed_jst", ""),
                          trades=[*buys, *exits], positions=swing_positions(close["checkpoint"]))


def s2d_records(book):
    if not book.is_dir():
        return
    for path in folders(book):
        seal = read(path / "buy-confirmation.json")
        close_path = path / "closing.json"
        close = read(close_path)
        if not (seal or close):
            waiting = read(path / "morning-status.json")
            if waiting:
                yield make_record(path.name, "S2-D", "朝の記録待ち", None, notice=waiting.get("reason", ""))
            continue
        reference = (close or {}).get("reconstruction")
        if reference:
            seal = reference["plan"]
        count = len(seal["orders"]) if seal else None
        signal = (seal or {}).get("signal") or {}
        note = "日経平均による寄り早期決済条件に該当" if signal.get("early") else ""
        if not close:
            yield make_record(path.name, "S2-D", "締め待ち", count,
                              refreshed=seal.get("confirmed_jst", ""), notice=note,
                              trades=[swing_order(row) for row in seal["orders"]])
            continue
        buys = [swing_order(row) for row in close["orders"] if row.get("side") == "buy"]
        exits = []
        for row in close["trades"]:
            sold = swing_trade(row)
            if row.get("exit_reason") == "option_early_open":
                sold["reason"] = "日経平均で早期決済・寄り"
            elif row.get("exit_reason") == "scheduled_close":
                sold["reason"] = "保有10営業日目以降・引け"
            exits.append(sold)
        closed = close.get("closed_jst") or datetime.fromtimestamp(close_path.stat().st_mtime, JST).isoformat(timespec="seconds")
        if reference:
            note = reference["note"] + " " + note
        yield make_record(path.name, "S2-D", "事後補算（参考値）" if reference else "締め済み" if seal else "朝の記録なし",
                          count, close["filled"], nav=close["equity"], realized=total(exits, "pnl"),
                          base=2_000_000, holdings=len(close["checkpoint"]["positions"]),
                          refreshed=closed, notice=note, trades=[*buys, *exits],
                          positions=swing_positions(close["checkpoint"]))


def pair_records(book):
    for path in folders(book):
        morning, close = (read(path / filename) for filename in ("morning.json", "closing.json"))
        if not morning and not close:
            continue
        for account in (close["metrics"] if close else morning["accounts"]):
            planned = (morning or {}).get("accounts", {}).get(account, {}).get("orders")
            if not close:
                orders = [trade(r["code"], "buy", "判定待ち", r["shares"], strategy=r["strategy"]) for r in planned]
                yield make_record(path.name, account, "締め待ち", len(orders), trades=orders,
                                  refreshed=morning.get("recorded_jst", ""))
                continue
            metrics = close["metrics"][account]
            orders = [trade(r["code"], "buy", "理論約定" if r["reason"] == "filled" else "未約定",
                            r["shares"], r.get("paper_fill_yen"), reason=r["reason"], strategy=r["strategy"])
                      for r in close["executions"][account] if r["side"] == "buy"]
            missed_sales = [trade(r["code"], "sell", "決済未約定", r["shares"], reason=r["reason"],
                                  strategy=r["strategy"]) for r in close["executions"][account]
                            if r["side"] == "sell" and r["reason"] != "filled"]
            exits = [trade(r["code"], "sell", "決済", r["shares"], r["entry_price"], r["market_open_yen"],
                           r["pnl"], strategy=r["strategy"], topix=r.get("topix_pnl"))
                     for r in close["closed_trades"][account]]
            state = "締め済み" if close["record_state"] == "sealed" else "朝の記録なし"
            reference = close.get("reconstruction")
            yield make_record(path.name, account, "事後補算（参考値）" if reference else state, len(orders), metrics["fills"], nav=metrics["nav"],
                              base=5_000_000, realized=total(exits, "pnl"), holdings=metrics["positions"],
                              benchmark=metrics["topix_pnl"], refreshed=close["settled_jst"],
                              notice=(reference["note"] + " " if reference else "") + "純資産は台帳の寄り時点評価", trades=[*orders, *missed_sales, *exits],
                              positions=pair_positions(close["checkpoint"][account]))


def earnings_records(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        all_days = {}
        for day, kind, payload in connection.execute(
                "SELECT day, kind, payload FROM events WHERE kind IN ('morning','settlement') ORDER BY day,recorded"):
            data = gzip.decompress(payload) if isinstance(payload, bytes) and payload[:2] == b"\x1f\x8b" else payload
            all_days.setdefault(day, {})[kind] = json.loads(data)
    for day, entry in all_days.items():
        morning, close = entry.get("morning", {}), entry.get("settlement", {})
        reservations = morning.get("reservations", [])
        for i, (key, account) in enumerate(EARNINGS.items()):
            if not close:
                orders = [trade(r["legs"][i]["code"], "buy", "判定待ち", r["legs"][i]["shares"]) for r in reservations]
                yield make_record(day, account, "締め待ち", len(orders), trades=orders,
                                  refreshed=morning.get("recorded_at", ""))
                continue
            orders = []
            for r in close["opening"]:
                filled = all(why == "model_fill" for why in r["reasons"])
                price = r["opening"][i]
                qty = r["common_invested_yen"] / price if filled else r["reserved_shares"][i]
                reason = "片側のみ約定可能のため両方見送り" if r["one_sided"] else r["reasons"][i]
                orders.append(trade(r["codes"][i], "buy", "理論約定" if filled else "未約定",
                                    qty, price if filled else None, reason=reason, costs=0 if filled else None))
            exits = [trade(r["code"], "sell", "決済" if r["status"] == "model_fill" else "決済未約定",
                           exit_price=r.get("price"), pnl=r.get("gross_pnl_yen"), reason=r["status"],
                           costs=r.get("model_cost_yen")) for r in close["exits"] if r["arm"] == key]
            state = close["state"]
            holdings = sum(not p["legs"][i]["closed"] for p in state["open"])
            status = "朝の記録なし" if close.get("missing_morning") else "締め済み"
            reference = close.get("reconstruction")
            yield make_record(day, account, "事後補算（参考値）" if reference else status, len(orders), sum(r["status"] == "理論約定" for r in orders),
                              nav=state["nav"][i], base=5_000_000, realized=total(exits, "pnl"), holdings=holdings,
                              refreshed=close["recorded_at"], notice=(reference["note"] + " " if reference else "") + "同日・同額の理論比較", trades=[*orders, *exits],
                              positions=earnings_positions(state, i))


def legacy_records(book):
    for path in folders(book):
        if not (path / "confirmation.json").is_file():
            continue
        confirmed = [r for r in csv_rows(path / "confirmed.csv") if r["plan_status"] == "submit"]
        orders = [trade(r["code"], r["side"], "締め記録なし", r["shares"], strategy=r["strategy"]) for r in confirmed]
        yield make_record(path.name, "H206+R076", "注文記録のみ", len(orders),
                          notice="保存済みの運用締め記録なし", trades=orders)


def short_company(name):
    cleaned = " ".join(normalize("NFKC", name).split())
    cleaned = cleaned.removeprefix("株式会社").removesuffix("株式会社").strip()
    for full, short in (
        ("フィナンシャル・グループ", "FG"),
        ("フィナンシャルグループ", "FG"),
        ("ファイナンシャル・グループ", "FG"),
        ("ファイナンシャルグループ", "FG"),
        ("ホールディングス", "HD"),
    ):
        if cleaned.endswith(full):
            return cleaned[:-len(full)].rstrip(" ・") + " " + short
    return cleaned


def add_company_names(records, master, plans=()):
    rows = [(date.fromisoformat(record["day"]), row) for record in records
            for row in [*record["trades"], *record.get("closing_positions", [])]]
    rows.extend((date.fromisoformat(plan["as_of"]), row)
                for plan in plans for account in plan["accounts"]
                for row in (*account["rows"], *account.get("signals", ())))
    if not rows:
        return
    first = min(day for day, _ in rows) - timedelta(days=45)
    last = max(day for day, _ in rows)
    month_files = [str(path) for path in sorted(master.glob("20??-??.parquet"))
                   if first.isoformat()[:7] <= path.stem <= last.isoformat()[:7]]
    names = {}
    if month_files:
        from research_workspace import temporary_duckdb
        codes = sorted({row["code"] for _, row in rows})
        with temporary_duckdb(threads=2, memory_limit="256MB") as db:
            results = db.execute("""
                SELECT Code, Date, CoName
                FROM read_parquet(?, union_by_name=true)
                WHERE Code IN (SELECT unnest(?))
                  AND Date BETWEEN ? AND ?
                  AND NULLIF(TRIM(CoName), '') IS NOT NULL
                ORDER BY Code, Date
            """, [month_files, codes, first, last]).fetchall()
        for code, day, name in results:
            names.setdefault(code, []).append((day, name))

    for day, row in rows:
        history = names.get(row["code"], [])
        index = bisect_right(history, day, key=lambda item: item[0])
        full = history[index - 1][1] if index else row.get("company", "")
        if full:
            row["company"] = short_company(full)
            row["company_full"] = normalize("NFKC", full).strip()


def closing_quotes(records, prices):
    wanted = {(r["day"], p["code"]) for r in records for p in r.get("closing_positions", [])}
    paths = sorted(str(p) for month in {day[:7] for day, _ in wanted}
                   if (p := prices / f"{month}.parquet").is_file())
    if not paths:
        return {}
    from research_workspace import temporary_duckdb
    days, codes = map(list, zip(*sorted(wanted), strict=True))
    with temporary_duckdb(threads=2, memory_limit="256MB") as db:
        rows = db.execute("""
            WITH wanted AS (
                SELECT DISTINCT unnest(?::DATE[]) AS Date, unnest(?::VARCHAR[]) AS Code
            )
            SELECT w.Date::VARCHAR, w.Code, max(p.C)
            FROM read_parquet(?, union_by_name=true) p JOIN wanted w USING(Date,Code)
            GROUP BY w.Date, w.Code
            HAVING count(*)=1 AND bool_and(p.C>0 AND isfinite(p.C) AND p.Vo>0
                AND p.AdjFactor>0 AND isfinite(p.AdjFactor) AND coalesce(p.ExRT, '')<>'3')
            """, [days, codes, paths]).fetchall()
    return {(day, code): price for day, code, price in rows}


def close_values(records, quotes):
    for row in records:
        positions = row.get("closing_positions")
        if positions is None:
            continue
        valued = []
        for p in positions:
            quote = quotes.get((row["day"], p["code"]))
            if p.pop("restricted"):
                reason = "権利・売却制約のため評価保留"
            elif quote is None:
                reason = "当日の有効な終値なし"
            elif not (p["shares"] and p["shares"] > 0 and p["cost"] is not None):
                reason = "保有株数・取得額未確認"
            else:
                reason = ""
            pnl = None if reason else number(quote * p["shares"] - p["cost"])
            if pnl is not None:
                valued.append(pnl)
            p.update(close=number(quote) if not reason else None, pnl=pnl, note=reason,
                     shares=number(p["shares"]), cost=number(p["cost"]))
        row["close_valuation"] = {
            "marked": len(valued), "total": len(positions),
            "gains": number(sum(v for v in valued if v > 0)) if valued or not positions else None,
            "losses": number(sum(v for v in valued if v < 0)) if valued or not positions else None,
        }


def build(root):
    import sys
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    holdings = root / "paper_runtime/paper-holdout-20261120/desk"
    pairs = root / "output/paper-basic-pairs/paper"
    swing = root / "paper_runtime/paper-nz001-swing-20261124/desk"
    idr = root / "output/paper-idr26"
    s2d = root / "output/paper-s2-d"
    legacy = root / "paper_runtime/paper-2m-h206-r076-20261119/desk/refill-live"
    earnings = root / "paper_runtime/earnings-max-paper-20261123/live/journal.sqlite3"
    records = sorted([*holdout_records(holdings), *pair_records(pairs), *swing_records(swing, "NZ001"),
                      *swing_records(idr, "IDR26"), *s2d_records(s2d), *earnings_records(earnings),
                      *legacy_records(legacy)],
                     key=lambda x: (x["day"], x["account"]))
    previous = {}
    capital = {}
    for row in records:
        account, nav = row["account"], row["nav"]
        nav_before = previous.get(account, row["base"])
        row["daily"] = number(nav - nav_before) if nav is not None and nav_before is not None else None
        if nav is not None:
            row['base'] = capital.setdefault(account, row['base'])
            previous[account] = nav
    from scripts.paper_topix_friday_journal import append_records
    topix_friday = append_records(root, records, make_record, trade, holding)
    clean = root.parent / "japan-swing-trading/data/clean"
    from journal_plans import read_evening_plans
    plans = read_evening_plans(root, clean, HOLDOUT)
    from scripts.paper_practical_journal import extend
    practical = extend(root, records, plans, make_record, trade, holding)
    records.sort(key=lambda row: (row["day"], row["account"]))
    from paper_drafts import EARLY
    if EARLY:
        from journal_plans import add_sealed
        add_sealed(root,clean,plans,records)
    close_values(records, closing_quotes(records, clean / "prices"))
    add_company_names(records, clean / "master", plans)
    day = sorted({r["day"] for r in records})
    payload=dict(schema=1, generated=datetime.now(JST).isoformat(timespec="seconds"), dates=day, records=records, plans=plans,
                accounts=[dict(id=account, group=group, stopped=RETIRED.get(account))
                          for group, accounts in GROUPS.items() for account in accounts]
                          + ([topix_friday] if topix_friday else []) + practical)
    if (root/"output/paper-industry-comparison/current.json.gz").is_file():
        from sector_live import load
        from sector_journal import extend as add_industry
        try:
            from copy import deepcopy
            state=load(root)
            expanded=add_industry(deepcopy(payload),state,state["calendar"],state["registered"])
            json.dumps(expanded,allow_nan=False)
            return expanded
        except Exception as exc:
            print("Industry comparison unavailable ("+type(exc).__name__+")",file=sys.stderr)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    dump = json.dumps(build(args.root), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if args.out:
        args.out.write_bytes(dump)
    else:
        import sys
        sys.stdout.buffer.write(dump)
