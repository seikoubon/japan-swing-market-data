"""Preflight, seal, observe, and reconcile an independent swing paper account."""

import argparse
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile

import duckdb
import numpy as np

from execution_bridge import CAPITAL, HERE, LOT, SLOTS, original, paper_simulator, run_session
import ledger
from paper_inputs import DATA, SOURCES, START, WaitForData, check_prices, final_market, final_signals, inspect, local_calendar, market_at, rank


RETIRED_FROM = "2026-11-25"


def fingerprint(value):
    return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()


def file_version(path):
    path = Path(path)
    try:
        s = path.stat()
    except FileNotFoundError:
        return [str(path),None]
    return [str(path),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def plan_inputs(day, context, carry, override):
    # A reusable draft needs a complete preflight. Cheap fingerprints bind it
    # to every market and BOJ history file used by the expensive ranking.
    if context.proof["missing"] or not context.snapshot:
        return None
    decision = context.proof["decision"]
    lake=DATA.parent
    manifest=lake/".remote.json"
    pinned=original.sha(manifest)
    relevant=[]
    for group in ("prices","master","calendar","indices"):
        relevant.extend(file_version(p) for p in sorted((DATA/group).glob("*.parquet"))
                        if final_market.WARMUP[:7]<=p.stem<=decision[:7])
    boj=[(d,fact,file_version(context.locate(d))) for d,fact in sorted(context.facts.items())]
    sources=[Path(__file__),Path(inspect.__code__.co_filename),Path(ledger.__file__),
             Path(final_market.__file__),Path(final_signals.__file__),Path(original.__file__)]
    sources.extend(sorted(SOURCES.glob("sectors-*.json")))
    sources.extend(sorted(SOURCES.glob("st_*.pdf")))
    if original.sha(manifest)!=pinned:
        raise WaitForData("市場データの同期中です。同期後にもう一度確認してください")
    return fingerprint(dict(day=day,carry=carry,market=relevant,boj=boj,
                            source_files=[file_version(p) for p in sources],
                            proof=context.proof,override=str(override or "")))


def draft_for(preview, key, now, day, *, overnight=False):
    if key is None:
        return None
    try:
        draft=original.load(preview/"preflight.json")
        seen=datetime.fromisoformat(draft["checked_jst"])
        earliest = ledger.clock(day, "00:00")
        if overnight:
            from datetime import timedelta
            earliest -= timedelta(hours=4)
        if (draft["day"]!=day or not draft["data_ready"] or draft.get("reuse_key")!=key
                or not earliest<=seen<=now
                or seen>=ledger.clock(day,"09:00")
                or draft.get("orders_sha256")!=fingerprint(draft["orders"])
                or draft.get("plan_sha256")!=original.sha(preview/"plan.csv")):
            return None
        for relative,digest in draft.get("evidence_files",{}).items():
            source=(preview/relative).resolve()
            if not source.is_relative_to(preview.resolve()) or original.sha(source)!=digest:
                return None
    except (OSError,KeyError,ValueError,TypeError):
        return None
    return draft


def evidence_files(folder):
    evidence = [
        folder/"market-evidence.json",folder/"ranking-evidence.json",folder/"source-check.json",
        *folder.glob("boj-*-publication.json"),*folder.glob("code-*.json"),
        *(p for p in (folder/"input-evidence").rglob("*") if p.is_file()),
    ]
    return {p.relative_to(folder).as_posix():original.sha(p) for p in sorted(set(evidence)) if p.is_file()}


def restore_evidence(preview, folder, draft):
    for name in draft.get("evidence_files",{}):
        target=folder/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(preview/name,target)


def previous_names(day):
    with duckdb.connect(config={"threads": 2}) as db:
        return dict(db.execute("SELECT Code,CoName FROM read_parquet(?) WHERE Date=?::DATE",
                               [str(DATA / "master" / f"{day[:7]}.parquet"), day]).fetchall())


def buy_plan(day, context, carry, evidence_dir):
    if context.proof["missing"]:
        return "データ待ち", [], False, 0
    if SLOTS <= len(carry.get("positions", [])) + sum(c.get("slot_reserved", False) for c in carry.get("claims", [])):
        return "空き枠なし", [], True, 0
    decision = context.proof["decision"]
    evidence_dir.mkdir(parents=True, exist_ok=True)
    try:
        market = market_at(decision, context.calendar, evidence_dir)
        t, queue = rank(market, day, evidence_dir, context.snapshot, context.facts, context.locate)
    except WaitForData as exc:
        context.proof["missing"].append(str(exc))
        return "データ待ち", [], False, 0
    if not queue.size:
        return "シグナルなし", [], True, 0
    raw = run_session(paper_simulator(), market, t, carry, ranks=queue, planning=True)
    names = previous_names(decision)
    orders = [{**p, "company_name": names.get(p["code"], "")} for p in raw["next_orders"]]
    assert all(p["shares"] % LOT == 0 for p in orders)
    return ("注文候補あり" if orders else "発注可能な銘柄なし",
            ledger.label(orders, day), True, int(queue.size))


def preflight(book, day, *, confirm=False, refresh=False, override=None, overnight=None):
    if confirm and (ledger.now().date().isoformat() != day or ledger.now() >= ledger.clock(day, "09:00")):
        raise ValueError("当日09:00 JSTより前に morning を実行してください。事前確認は preview です")
    retired = day >= RETIRED_FROM
    context = None if retired else inspect(day, ledger.clock(day, "09:00"), refresh=refresh, override=override)
    calendar = local_calendar() if retired else context.calendar
    if day not in calendar:
        raise ValueError(f"{day} は確認済みの東証営業日ではありません")
    carry = ledger.checkpoint(book, day, calendar)
    preview = overnight or HERE / "preview" / day
    folder = book / day if confirm else preview
    folder.mkdir(parents=True, exist_ok=True)
    prior_buy = ledger.read_confirmation(folder, "buy") if confirm else None
    prior_sell = ledger.read_confirmation(folder, "sell") if confirm else None
    sales = prior_sell["orders"] if prior_sell else ledger.sell_orders(day, carry, calendar)
    key = (plan_inputs(day,context,carry,override)
           if context is not None and not prior_buy and (not confirm or (preview/"preflight.json").is_file()) else None)
    cached = (draft_for(preview,key,ledger.now(),day,overnight=overnight is not None)
              if (confirm or overnight) and not prior_buy else None)
    if prior_buy:
        status, orders, tested, count, proof = (prior_buy[key] for key in
                                               ("status", "orders", "data_ready", "ranked", "source"))
    elif retired:
        status, orders, tested, count = "既存建玉の決済のみ", [], False, 0
        proof = {"day": day, "decision": calendar[calendar.index(day)-1], "missing": []}
    elif cached:
        status,orders,tested,count=(cached[k] for k in ("status","orders","data_ready","ranked"))
        if confirm:
            restore_evidence(preview,folder,cached)
        proof=context.proof
    else:
        status, orders, tested, count = buy_plan(day, context, carry, folder)
        proof = context.proof
    ledger.records(folder / "plan.csv", [*orders, *sales], ledger.ORDER_FIELDS)
    result = {"day": day, "status": status, "data_ready": tested, "ranked": count,
              "orders": orders, "source": proof, "sell_orders": sales,
              "cash_before_open": carry.get("cash", CAPITAL),
              "remaining_slots": SLOTS - len(carry.get("positions", []))
              - sum(c.get("slot_reserved", False) for c in carry.get("claims", [])),
              "checked_jst": ledger.now().isoformat(), "preview_reused":cached is not None}
    if not confirm and key is not None and tested and plan_inputs(day,context,carry,override)==key:
        result.update(reuse_key=key,orders_sha256=fingerprint(orders),plan_sha256=original.sha(folder/"plan.csv"),
                      evidence_files=evidence_files(folder))
    original.save(folder / "preflight.json", result)
    if confirm:
        commit = ledger.now()
        if commit >= ledger.clock(day, "09:00"):
            raise ValueError("09:00 JSTまでに処理が終わらなかったため、今回の新規注文は確定されませんでした")
        commit = commit.isoformat()
        if tested and prior_buy is None:
            if orders and (folder / "rakuten-rss.xlsx").is_file():
                existing = folder / "rakuten-rss.xlsx"
                preserve = folder / f"rakuten-rss-before-buy-{original.sha(existing)[:12]}.xlsx"
                existing.rename(preserve)
            original.save(folder / "buy-confirmation.json", {**result, "confirmed_jst": commit})
        if sales and prior_sell is None:
            original.save(folder / "sell-confirmation.json", {"day": day, "orders": sales, "confirmed_jst": commit})
        ledger.records(folder / "confirmed.csv", ledger.combined(folder), ledger.ORDER_FIELDS)
        ledger.write_observations(folder)
    print(f"{day} {status} 買い{len(orders)}件、当日決済予定{len(sales)}件、残り{result['remaining_slots']}枠")
    for reason in proof["missing"]:
        print(f"  {reason}")
    print(folder / "preflight.json")
    return result


def settle(book, day, calendar):
    if ledger.now() < ledger.clock(day, "15:30"):
        raise ValueError("取引日の15:30 JST以降に公式データ配信を待って締めてください")
    folder = book / day
    folder.mkdir(parents=True, exist_ok=True)
    closing = folder / "closing.json"
    if closing.exists():
        ledger.publish(book, calendar)
        return original.load(closing)
    carry = ledger.checkpoint(book, day, calendar)
    proof, missing = check_prices(day, calendar)
    if missing:
        raise WaitForData(" / ".join(missing))
    market = market_at(day, calendar, folder)
    t = len(market.dates) - 1
    market.sessions = [t]
    buy = ledger.read_confirmation(folder, "buy")
    sell = ledger.read_confirmation(folder, "sell")
    actual = run_session(paper_simulator(), market, t, carry, confirmed=buy["orders"] if buy else ())
    next_state = actual["checkpoint"]
    planned = sell["orders"] if sell else ledger.sell_orders(day, carry, calendar)
    sold = {p["position_id"]: p for p in actual["trades"]}
    sales = []
    by_id = {p["position_id"]: p for p in planned}
    for trade in actual["trades"]:
        plan = by_id.get(trade["position_id"], {})
        sales.append({**plan, **trade, "state": "filled", "side": "sell", "price": trade["exit_price"],
                      "planned_in_morning": sell is not None and bool(plan),
                      "planned_shares": plan.get("shares")})
    for p in planned:
        if p["position_id"] not in sold:
            sales.append({**p, "state": "unfilled", "planned_in_morning": sell is not None,
                          "reason": "約定条件に達せず。保有・値幅制限・終値を確認"})
    marked = set(p["code"] for p in next_state["positions"])
    notes = [f"{p['code']} {p['reason']}" for p in actual["session_events"]]
    names = previous_names(str(market.dates[t-1])) if marked else {}
    for p in next_state["positions"]:
        p["company_name"] = names.get(p["code"], "")
        r = market.b[t, market.code_index[p["code"]]]
        p["mark_basis"] = "公式終値" if (
            r["c"] > 0 and str(r["ep"]) == p["episode"] and not p.get("restricted")
        ) else "参考評価"
        if p["mark_basis"] != "公式終値":
            notes.append(f"{p['code']} の終値時価を確認できず参考評価")
    for order in [*actual["orders"], *sales]:
        r = market.b[t, market.code_index[order["code"]]]
        order["official_open_yen"] = float(r["o"]) if np.isfinite(r["o"]) and r["o"] > 0 else None
        order["official_close_yen"] = float(r["c"]) if np.isfinite(r["c"]) and r["c"] > 0 else None
    summary = {"day": day, "checkpoint": next_state, "buys": actual["orders"],
               "sales": ledger.label(sales, day), "equity": actual["curve"][0]["equity"],
               "remaining_slots": SLOTS - len(next_state["positions"])
               - sum(c.get("slot_reserved", False) for c in next_state["claims"]),
               "valuation_notes": list(dict.fromkeys(notes)), "source": proof,
               "buy_confirmed": buy is not None, "closed_jst": ledger.now().isoformat()}
    original.save(closing, summary)
    ledger.publish(book, calendar)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preview", "morning", "close", "rss-prepare", "rss-import", "decision-date"))
    parser.add_argument("--day", default=ledger.now().date().isoformat())
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--snapshot")
    parser.add_argument("--workbook")
    parser.add_argument("--buy-inputs", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    day = date.fromisoformat(args.day).isoformat()
    if day < START:
        parser.error(f"口座開始日は {START} です")
    if args.action == "decision-date":
        if args.buy_inputs and day >= RETIRED_FROM:
            return 0
        calendar = local_calendar()
        if day not in calendar:
            parser.error(f"{day} は確認済みの東証営業日ではありません")
        print(calendar[calendar.index(day)-1])
        return 0
    folder = ledger.DESK / day
    try:
        with ledger.book_lock(ledger.DESK):
            ledger.initialize(ledger.DESK)
            if args.action in ("preview", "morning"):
                preflight(ledger.DESK, day, confirm=args.action == "morning",
                          refresh=args.refresh, override=args.snapshot)
            elif args.action == "rss-prepare":
                print(ledger.export_workbook(folder))
            elif args.action == "rss-import":
                imported, expected = ledger.import_workbook(folder, args.workbook, ledger.now())
                if (folder / "closing.json").is_file():
                    ledger.publish(ledger.DESK, local_calendar())
                print(f"{imported}/{expected} 件を取込。日付・市場・時刻を確認できない値は未計測です。")
            else:
                calendar = local_calendar()
                if day not in calendar:
                    raise ValueError(f"{day} は確認済みの東証営業日ではありません")
                summary = settle(ledger.DESK, day, calendar)
                print(f"{day} 締め済み。時価評価額 {summary['equity']:,.0f}円、残り{summary['remaining_slots']}枠")
                print(folder / "closing.json")
    except WaitForData as exc:
        print(f"データ待ち {exc}")
        return 2
    except (ValueError, OSError, BadZipFile) as exc:
        print(f"処理を中断しました {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
