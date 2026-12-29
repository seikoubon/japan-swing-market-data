"""Durable NZ001 paper checkpoints and independently reconciled RSS observations."""

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from execution_bridge import ARCHIVE, CAPITAL, FIXED, HERE, HOLD, LOT, SLOTS, original
from paper_inputs import START, WaitForData
import rakuten_rss as rss
from core import csv as save_csv
from paper import book_lock

JST = timezone(timedelta(hours=9))
DESK = HERE / "desk"
CONTRACT = {
    "strategy": "NZ001", "first_day": START, "mode": "paper", "capital": CAPITAL,
    "slots": SLOTS, "lot": LOT, "hold_sessions": HOLD, "roundtrip_bp": 0,
    "execution": "寄り買い・買付日を1日目とする10営業日目の引け売り",
    "buy_gap_ceiling": 0.03, "frozen_config": str(FIXED), "frozen_sha256": original.sha(FIXED),
    "starting_positions": [],
}
ORDER_FIELDS = ["order_id", "strategy", "execution_date", "side", "code", "company_name",
                "rank", "shares", "decision_date", "reference", "limit_price",
                "reserved_cash", "position_id", "entry_date", "scheduled_exit"]
OBS_FIELDS = ["order_id", "strategy", "day", "code", "side", "status", "observed_at_jst",
              "price_yen", "shares", "source", "workbook_sha256"]
DAILY_FIELDS = ["date", "cash", "equity", "remaining_slots", "official_realized_yen",
                "official_unrealized_yen", "official_total_pnl_yen",
                "official_paired_realized_yen", "observed_paired_realized_yen", "observed_realized_coverage",
                "observed_total_pnl_yen", "observed_equity_yen", "valuation_notes"]
TRADE_FIELDS = ["position_id", "code", "entry_date", "exit_date", "holding_sessions", "shares",
                "official_entry_price_yen", "official_exit_price_yen", "pnl",
                "paper_buy_status", "paper_sell_status", "paper_buy_at_jst", "paper_sell_at_jst",
                "paper_buy_yen", "paper_sell_yen", "buy_gap_bp", "sell_gap_bp", "roundtrip_bp",
                "roundtrip_gap_yen", "observed_pnl_yen"]


def now():
    return datetime.now(JST)


def clock(day, hhmm):
    return datetime.combine(date.fromisoformat(day), time.fromisoformat(hhmm), JST)


def records(path, rows, leading):
    cols = list(dict.fromkeys([*leading, *(key for row in rows for key in row)]))
    scratch = path.with_suffix(".tmp")
    save_csv(pd.DataFrame(rows, columns=cols), scratch)
    scratch.replace(path)


def initialize(book):
    path = book / "account.json"
    if path.exists():
        if original.load(path) != CONTRACT:
            raise ValueError("口座の固定条件が作成時と一致しません")
    else:
        original.save(path, CONTRACT)


def checkpoint(book, day, calendar):
    if any(p.parent.name > day for tag in ("buy-confirmation.json", "sell-confirmation.json", "closing.json")
           for p in book.glob(f"20??-??-??/{tag}")):
        raise ValueError("後の日に注文確定または締めがあるため、遡って処理できません")
    missing = {p.parent.name for tag in ("buy-confirmation.json", "sell-confirmation.json")
               for p in book.glob(f"20??-??-??/{tag}")
               if p.parent.name < day and not (p.parent / "closing.json").is_file()}
    if missing:
        raise WaitForData(f"{min(missing)} の公式価格で先に締めてください")
    previous = sorted(p for p in book.glob("20??-??-??/closing.json") if p.parent.name < day)
    if not previous:
        return {}
    last = original.load(previous[-1])
    carry = last["checkpoint"]
    if (carry["positions"] or carry["claims"]) and calendar[calendar.index(day)-1] != last["day"]:
        raise WaitForData(f"保有の引き継ぎには {calendar[calendar.index(day)-1]} の締めが必要です")
    return carry


def exit_due(position, calendar):
    i = calendar.index(position["entry_date"]) + HOLD - 1
    return calendar[i] if i < len(calendar) else None


def sell_orders(day, carry, calendar):
    i = calendar.index(day)
    orders = []
    for p in carry.get("positions", []):
        due = exit_due(p, calendar)
        if (i + 1 - calendar.index(p["entry_date"]) < HOLD or p.get("restricted")
                or p["shares"] < LOT):
            continue
        quantity = LOT * (int(p["shares"]) // LOT)
        orders.append({"side": "sell", "code": p["code"], "shares": quantity,
                       "position_id": p["id"], "entry_date": p["entry_date"],
                       "scheduled_exit": due, "decision_date": calendar[i-1],
                       "company_name": p.get("company_name", "")})
    return label(orders, day)


def label(orders, day):
    return [{**order, "strategy": "NZ001", "execution_date": day,
             "order_id": f"{day}-{order['side']}-{order['code']}"} for order in orders]


def read_confirmation(folder, side):
    path = folder / f"{side}-confirmation.json"
    if not path.is_file():
        return None
    result = original.load(path)
    stamped = datetime.fromisoformat(result["confirmed_jst"])
    day = folder.name
    if stamped.date().isoformat() != day or stamped >= clock(day, "09:00"):
        raise ValueError(f"注文確定時刻が取引日の寄り前ではありません {path}")
    return result


def combined(folder):
    return [order for side in ("buy", "sell")
            for order in (read_confirmation(folder, side) or {}).get("orders", ())]


def observations(folder):
    path = folder / "observations.json"
    return original.load(path) if path.is_file() else {}


def write_observations(folder):
    measured = observations(folder)
    records(folder / "paper-observations.csv", [
        {**{k: order[k] for k in ("order_id", "strategy", "code", "side", "shares")},
         "day": folder.name, "status": "未計測", **measured.get(order["order_id"], {})}
        for order in combined(folder)
    ], OBS_FIELDS)


def export_workbook(folder):
    orders = combined(folder)
    if not orders:
        raise ValueError("Excelに転記する確定注文がありません")
    destination = folder / "rakuten-rss.xlsx"
    if destination.exists():
        return destination
    source = folder / ".rss-template.xlsx"
    edited = folder / ".rss-output.tmp"
    keyed = {("NZ001", p["code"]): p for p in orders}
    if len(keyed) != len(orders):
        raise ValueError("注文の観測キーが重複しています")
    try:
        # Reuse the verified native-RSS template; only add labels to the quote view.
        rss.prepare(folder.name, False, keyed, source)
        values = {"A3": "NZ001の価格観測用。買いは寄り、決済は引け。損益はペーパー台帳を参照。",
                  "L4": "観測対象"}
        values.update({f"L{i}": "寄り買い" if p["side"] == "buy" else "引け決済"
                       for i, p in enumerate(orders, 5)})
        with ZipFile(source) as template, ZipFile(edited, "w") as output:
            for member in template.infolist():
                raw = template.read(member)
                if member.filename == "xl/worksheets/sheet3.xml":
                    raw = rss.write_values(raw, values)
                output.writestr(member, raw)
        edited.replace(destination)
    finally:
        source.unlink(missing_ok=True)
        edited.unlink(missing_ok=True)
    return destination


def import_workbook(folder, path, stamp):
    if stamp < clock(folder.name, "15:30"):
        raise ValueError("取引日の15:30以降に保存した観測ファイルを取り込んでください")
    orders = combined(folder)
    if not orders:
        raise ValueError("確定注文がありません")
    path = Path(path) if path else folder / "rakuten-rss.xlsx"
    keyed = {("NZ001", p["code"]): p for p in orders}
    digest = original.sha(path)
    quotes = rss.workbook_observations(path, folder.name, False, keyed, stamp)
    if original.sha(path) != digest:
        raise ValueError("取込中にブックが更新されました。Excelで保存を終えてから再実行してください")
    valid = observations(folder)
    imported = 0
    for order in orders:
        quote = quotes.get(("NZ001", order["code"], order["side"]))
        if quote is None:
            continue
        when, price, shares, source = quote
        valid[order["order_id"]] = {"status": "計測済", "price_yen": price, "shares": shares,
                                   "observed_at_jst": clock(folder.name, when.isoformat()).isoformat(),
                                   "source": source, "workbook_sha256": digest}
        imported += 1
    original.save(folder / "observations.json", valid)
    write_observations(folder)
    return imported, len(orders)


def leg_prices(official, quote, side, *, actual=True):
    observed = quote.get("price_yen")
    eligible = (actual and official.get("price") and observed
                and official["shares"] == quote.get("shares"))
    gap = None
    if eligible:
        direction = 1 if side == "buy" else -1
        gap = 10_000 * direction * (observed / official["price"] - 1.)
    return {"paper_status": "計測済" if eligible else "未計測",
            "paper_at_jst": quote.get("observed_at_jst"), "paper_price_yen": observed,
            "paper_shares": quote.get("shares"), "gap_bp": gap,
            "measurement_note": ("確定株数と公式決済株数の差" if actual and observed and not eligible
                                 else "公式約定なし" if not actual else "")}


def publish(book, calendar):
    # Daily close JSON is canonical. Read all saved measurements on each publication
    # so a late Excel import updates comparisons without applying the order again.
    paired = 0
    exits = 0
    measured_pnl = 0.
    paired_official = 0.
    entries = {}
    daily, all_trades = [], []
    for closing in sorted(book.glob("20??-??-??/closing.json")):
        folder = closing.parent
        row = original.load(closing)
        carry = row["checkpoint"]
        day = row["day"]
        obs = observations(folder)
        official = [*row["buys"], *row["sales"]]
        legs = []
        for order in official:
            quote = obs.get(order["order_id"], {})
            leg = leg_prices(order, quote, order["side"], actual=order["state"] == "filled")
            enriched = {**order, **leg}
            legs.append(enriched)
            if order["side"] == "buy" and order["state"] == "filled":
                entries[order["position_id"]] = enriched
        records(folder / "fills.csv", legs, ORDER_FIELDS + [
            "state", "price", "reason", "paper_status", "paper_at_jst", "paper_price_yen", "gap_bp"])
        trades = []
        for sell in (p for p in legs if p["side"] == "sell" and p["state"] == "filled"):
            buy = entries[sell["position_id"]]
            same_day_basis = sell["exit_reason"] == "scheduled_close"
            measured = same_day_basis and buy["gap_bp"] is not None and sell["gap_bp"] is not None
            official_buy = sell["cost"] / sell["shares"]
            observed_buy = official_buy * (1 + buy["gap_bp"] / 10_000) if measured else None
            observed_pnl = ((sell["paper_price_yen"] - observed_buy) * sell["shares"]
                            if measured else None)
            roundtrip = sell["pnl"] - observed_pnl if measured else None
            trades.append({**sell, "exit_date": day, "official_entry_price_yen": official_buy,
                           "official_exit_price_yen": sell["price"],
                           "paper_buy_status": buy["paper_status"], "paper_sell_status": sell["paper_status"],
                           "paper_buy_at_jst": buy["paper_at_jst"], "paper_sell_at_jst": sell["paper_at_jst"],
                           "paper_buy_yen": buy["paper_price_yen"], "paper_sell_yen": sell["paper_price_yen"],
                           "buy_gap_bp": buy["gap_bp"], "sell_gap_bp": sell["gap_bp"],
                           "roundtrip_gap_yen": roundtrip,
                           "roundtrip_bp": 10_000 * roundtrip / sell["cost"] if measured else None,
                           "observed_pnl_yen": observed_pnl})
            exits += 1
            if measured:
                paired += 1
                measured_pnl += observed_pnl
                paired_official += sell["pnl"]
        all_trades.extend(trades)
        records(folder / "trades.csv", trades, TRADE_FIELDS)
        positions = []
        for p in carry["positions"]:
            entry = entries[p["id"]]
            observed_unrealized = None
            if entry["gap_bp"] is not None:
                observed_unrealized = p["shares"] * p["mark"] - p["cost"] * (1 + entry["gap_bp"] / 10_000)
            positions.append({**p, "scheduled_exit": exit_due(p, calendar),
                              "official_unrealized_yen": p["shares"] * p["mark"] - p["cost"],
                              "observed_unrealized_yen_at_official_mark": observed_unrealized})
        records(folder / "positions.csv", positions,
                ["id", "code", "company_name", "shares", "entry_date", "scheduled_exit", "cost", "mark"])
        marks = [p["observed_unrealized_yen_at_official_mark"] for p in positions]
        full_pnl = None
        if paired == exits and all(mark is not None for mark in marks) and not row["valuation_notes"]:
            full_pnl = measured_pnl + sum(marks) + carry["dividend_income"]
        summary = {"date": day, "cash": carry["cash"], "equity": row["equity"],
                   "remaining_slots": row["remaining_slots"], "official_realized_yen": carry["realized"],
                   "official_unrealized_yen": sum(p["official_unrealized_yen"] for p in positions),
                   "official_total_pnl_yen": row["equity"] - CAPITAL,
                   "official_paired_realized_yen": paired_official if paired or not exits else None,
                   "observed_paired_realized_yen": measured_pnl if paired or not exits else None,
                   "observed_realized_coverage": f"{paired}/{exits}", "observed_total_pnl_yen": full_pnl,
                   "observed_equity_yen": CAPITAL + full_pnl if full_pnl is not None else None,
                   "valuation_notes": " / ".join(row["valuation_notes"])}
        daily.append(summary)
        records(folder / "daily.csv", [summary], DAILY_FIELDS)
    records(book / "daily.csv", daily, DAILY_FIELDS)
    records(book / "trades.csv", all_trades, TRADE_FIELDS)
