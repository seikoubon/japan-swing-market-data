"""Paper-only IDR26 orders, closing marks, and matched comparison trades."""

from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from execution_bridge import CAPITAL, HOLD, LOT, ROOT, SLOTS, original, paper_simulator, run_session
import ledger
import paper_inputs
from paper_drafts import REFERENCE_START, reconstruction, confirmation_window
from paper_idr26_sources import FEED, read_sync, Archive, KEY, TRADING, WaitForData, financial, rank_documents, snapshot

START = paper_inputs.START
DESK = ROOT / "output/paper-idr26"
CONTRACT = {
    "strategy": KEY, "capital": CAPITAL, "lot": LOT, "slots": SLOTS,
    "hold_sessions": HOLD, "roundtrip_bp": 0, "buy_gap_ceiling": .03,
    "liquidity_fraction": .01, "mode": "paper",
}


def initialize(book, mode):
    path = book / "account.json"
    protocol = {**CONTRACT, "mode": mode, "first_day": START if mode == "paper" else None}
    if path.exists():
        recorded = original.load(path)
        timing = recorded.pop("confirmation_policy", None)
        legacy_cutoff = recorded.pop("cutoff_jst", None)
        if recorded != protocol or (timing, legacy_cutoff) not in (("previous_evening", None), (None, "08:30")):
            raise ValueError("IDR26口座の条件または再生モードが異なります")
    else:
        book.mkdir(parents=True, exist_ok=True)
        original.save(path, {**protocol, "confirmation_policy": "previous_evening"})


def pending_dates(book, through, calendar):
    first = START
    if not through or through < first:
        return []
    closed = sorted(book.glob("20??-??-??/closing.json"))
    last = closed[-1].parent.name if closed else ""
    if last >= through:
        return []
    outstanding = [p.parent.name for name in ("morning.json", "morning-status.json")
                   for p in book.glob(f"20??-??-??/{name}") if last < p.parent.name <= through]
    start = min([*outstanding, through])
    if closed:
        carry = original.load(closed[-1])["checkpoint"]
        if carry["positions"] or carry["claims"]:
            start = calendar[calendar.index(last) + 1]
    if through >= REFERENCE_START:
        start = min(start, max(REFERENCE_START, last))
    return [day for day in calendar if first <= day <= through and start <= day and last < day]


def checkpoint(book, day, calendar):
    waiting = sorted(p.parent.name for p in book.glob("20??-??-??/morning.json")
                     if p.parent.name < day and not (p.parent / "closing.json").is_file())
    if waiting:
        raise WaitForData(f"先に {waiting[0]} の公式日足で締めてください")
    return ledger.checkpoint(book, day, calendar)


def order_status(book, day):
    folder = book / day
    path = folder / "morning.json"
    if path.is_file():
        morning = original.load(path)
        return {"status": "confirmed", "ranked": len(morning["rankings"]), "orders": len(morning["orders"]),
                "cutoff_jst": morning["cutoff_jst"]}
    failure = folder / "morning-status.json"
    return original.load(failure) if failure.is_file() else {
        "status": "missing", "reason": "前夜の注文確定記録がありません",
    }


def calculate(day, decision, calendar, archive, cutoff, previous_cutoff, seen, carry, directory):
    if archive.state["incremental_update"]["end"] < decision:
        raise WaitForData(f"前営業日 {decision} までのR2日足が必要です")
    directory.mkdir(parents=True, exist_ok=True)
    market = archive.market(decision, calendar, directory)
    rows, actions = financial(archive, day, cutoff, decision, market.codes)
    t, queue, ranks = rank_documents(market, day, cutoff, previous_cutoff, rows, actions, seen)
    orders = []
    if queue.size:
        raw = run_session(paper_simulator(), market, t, carry, ranks=queue, planning=True, strategy=KEY)
        evidence = {row["code"]: row for row in ranks}
        orders = [{**order, "execution_date": day, "order_id": f"{day}-IDR26-buy-{order['code']}",
                   "disclosure_id": evidence[order["code"]]["disclosure_id"],
                   "received_at_jst": evidence[order["code"]]["received_at_jst"]}
                  for order in raw["next_orders"]]
    window = rows.loc[rows.DiscDate.dt.strftime("%Y-%m-%d").ge(decision)]
    receipts = [{"code": str(r["Code"]), "disclosure_id": str(r["DiscNo"]),
                 "published_at_jst": r["stamp"].tz_localize(ledger.JST).isoformat() if pd.notna(r["stamp"]) else None,
                 "received_at_jst": str(r["_local_received_at"]),
                 "source": str(r["_source"]), "version_sha256": str(r["_row_hash"])}
                for r in window.to_dict("records")]
    return {
        "roundtrip_bp": 0, "rankings": ranks, "orders": orders,
        "eligible_financial_history_rows": len(rows),
        "recent_disclosures": receipts,
    }


def seen_disclosures(book, day):
    seen = set()
    for path in book.glob("20??-??-??"):
        if path.name >= day:
            continue
        if (path/"morning.json").is_file():
            memo = original.load(path/"morning.json")
        elif (path/"closing.json").is_file():
            memo = original.load(path/"closing.json").get("reconstruction", {})
        else:
            continue
        seen.update((str(row["code"]), str(row["disclosure_id"])) for row in memo.get("rankings", []))
    return seen


def prior_cutoff(book, decision):
    path = book / decision
    if (path/"morning.json").is_file():
        return datetime.fromisoformat(original.load(path/"morning.json")["cutoff_jst"])
    if (path/"closing.json").is_file():
        prior = original.load(path/"closing.json").get("reconstruction", {})
        if prior.get("cutoff_jst"):
            return datetime.fromisoformat(prior["cutoff_jst"])
    return ledger.clock((date.fromisoformat(decision)-timedelta(days=1)).isoformat(), "20:00")


def confirm_overnight(book, day, calendar, *, feed=None):
    with ledger.book_lock(book):
        initialize(book, "paper")
        folder = book / day
        memo = folder / "morning.json"
        if memo.is_file():
            return order_status(book, day)
        if not confirmation_window(day, ledger.now(), overnight=True):
            raise WaitForData("IDR26の注文は取引前夜20:00以降に確定します")
        if (folder / "closing.json").is_file() or any(
                p.parent.name > day for p in book.glob("20??-??-??/morning.json")):
            raise WaitForData("対象日の締めまたは後続日の注文を記録済みです")
        decision = calendar[calendar.index(day) - 1]
        carry = checkpoint(book, day, calendar)
        previous_cutoff = prior_cutoff(book, decision)
        seen = seen_disclosures(book, day)
        with snapshot(day, feed) as archive:
            source = archive.receipt
            cutoff = datetime.fromisoformat(source["retrieved_at"])
            result = calculate(day, decision, calendar, archive, cutoff, previous_cutoff, seen,
                               carry, folder / "open-inputs")
            recorded = ledger.now()
            if not confirmation_window(day, recorded, overnight=True):
                raise WaitForData("取引前夜にIDR26の注文確定が完了しませんでした")
            folder.mkdir(parents=True, exist_ok=True)
            original.save(memo, {
                **result, "day": day, "decision": decision, "cutoff_jst": cutoff.isoformat(),
                "previous_cutoff_jst": previous_cutoff.isoformat(),
                "confirmed_jst": recorded.isoformat(), "mode": "paper",
                "confirmation_policy": "previous_evening", "r2_version": source["manifest_sha256"],
                "r2_received_at_jst": source["retrieved_at"], "r2_published_at": source["remote_created_at"],
                "archive_through": source["checkpoint"]["end"],
            })
        return order_status(book, day)


@lru_cache(maxsize=1)
def peer_match():
    path = ROOT / "paper_runtime/k06-2017-2021-20261123/replay.py"
    return original.module("idr26_frozen_peer_match", path).peers_for


def matching_open(day, market, t, fills, index):
    if not fills:
        return {}
    paper_inputs.ensure_sectors(market, int(market.dates[t-1][:4]))
    filled_codes = {p["code"] for p in fills}
    result = {}
    for fill in fills:
        own = market.code_index[fill["code"]]
        peers = peer_match()(SimpleNamespace(code=fill["code"]), market, t, filled_codes)
        result[str(fill["position_id"])] = {
            "entry_date": day, "entry_amount": float(fill["shares"] * fill["price"]),
            "topix_open": index["open"], "entry_sector": str(market.sectors[int(market.dates[t-1][:4])][own]),
            "peers": [{"code": str(market.codes[j]), "opening": float(market.b[t, j]["o"]),
                       "episode": str(market.b[t, j]["ep"])} for j in peers],
        }
    return result


def compare(trade, anchor, market, finish, index):
    start = market.dates.tolist().index(anchor["entry_date"])
    cost = float(trade["cost"])
    price_return = index["close"] / anchor["topix_open"] - 1
    peers = anchor["peers"]
    peer_total = None
    reason = None
    if peers:
        ids = [market.code_index[p["code"]] for p in peers]
        path = market.b[start + 1:finish + 1, ids]
        close = market.b[finish, ids]["c"]
        factor = path["f"]
        episode = np.array([int(p["episode"]) for p in peers])
        if (np.isfinite(factor).all() and (factor > 0).all() and
                np.isfinite(close).all() and (close > 0).all() and
                (path["ep"] == episode).all() and (path["r"] == 0).all()):
            entry = np.array([p["opening"] for p in peers])
            peer_total = float(cost * np.mean(close / (entry * factor.prod(axis=0)) - 1))
        else:
            reason = "固定した同業対照の価格・上場区間・企業行動を確認できません"
    else:
        reason = "買付日の寄りで約定条件を満たす同業対照がありません"
    topix = float(cost * price_return)
    return {
        **trade, "roundtrip_bp": 0, "reference_cost_yen": 0.0,
        "topix_open": anchor["topix_open"], "topix_close": index["close"],
        "topix_pnl_yen": topix, "topix_excess_yen": float(trade["pnl"] - topix),
        "peer_codes": [p["code"] for p in peers], "peer_count": len(peers),
        "peer_pnl_yen": peer_total,
        "peer_excess_yen": None if peer_total is None else float(trade["pnl"] - peer_total),
        "peer_unavailable_reason": reason,
    }


def settle(book, day, calendar, *, archive=None, replay=False):
    folder = book / day
    path = folder / "closing.json"
    if path.exists():
        return original.load(path)
    if not replay and ledger.now() < ledger.clock(day, "15:30"):
        raise WaitForData("公式引け価格の配信を待っています")
    archive = archive or Archive(TRADING)
    if archive.state["incremental_update"]["end"] < day:
        raise WaitForData(f"R2に {day} の公式日足がまだ届いていません")
    carry = checkpoint(book, day, calendar)
    old_matches = carry.get("matching", {})
    memo = folder / "morning.json"
    confirmed = original.load(memo) if memo.is_file() else None
    orders = confirmed["orders"] if confirmed else []
    if confirmed and not replay:
        recorded = datetime.fromisoformat(confirmed["confirmed_jst"]).astimezone(ledger.JST)
        policy = confirmed.get("confirmation_policy")
        valid = (confirmation_window(day, recorded, overnight=True) if policy == "previous_evening"
                 else policy is None and ledger.clock(day, "08:30") <= recorded < ledger.clock(day, "09:00"))
        if confirmed["mode"] != "paper" or confirmed["day"] != day or not valid:
            raise ValueError("IDR26の確定注文が当日の寄り前の記録ではありません")
    reference = None
    if confirmed is None and not replay and day >= REFERENCE_START:
        decision = calendar[calendar.index(day)-1]
        eve = (date.fromisoformat(day)-timedelta(days=1)).isoformat()
        receipt = FEED / "r2/overnight" / f"{day}.json"
        cutoff = (datetime.fromisoformat(read_sync(day, FEED)["retrieved_at"])
                  if receipt.is_file() else ledger.clock(eve, "20:00"))
        result = calculate(day, decision, calendar, archive, cutoff, prior_cutoff(book, decision),
                           seen_disclosures(book, day), carry, folder/"reference-inputs")
        reference = dict(reconstruction(day, decision), **result, cutoff_jst=cutoff.isoformat())
        reference["note"] += f" 開示の情報期限は{cutoff.isoformat(timespec='minutes')}。"
        orders = result["orders"]
    fills, trades, notes = [], [], []
    folder.mkdir(parents=True, exist_ok=True)
    if orders or carry.get("positions") or carry.get("claims"):
        evidence = folder / "close-inputs"
        evidence.mkdir(exist_ok=True)
        market = archive.market(day, calendar, evidence)
        t = len(market.dates) - 1
        market.sessions = [t]
        raw = run_session(paper_simulator(), market, t, carry, confirmed=orders, strategy=KEY)
        from paper_actions import swing_check
        swing_check(raw, carry, day, TRADING/"clean")
        fills, next_state = raw["orders"], raw["checkpoint"]
        executed = [p for p in fills if p["state"] == "filled"]
        index = archive.index(day) if executed or raw["trades"] else None
        matches = {**old_matches, **matching_open(day, market, t, executed, index)}
        trades = [compare(trade, matches[str(trade["position_id"])], market, t, index) for trade in raw["trades"]]
        next_state["matching"] = {str(p["id"]): matches[str(p["id"])] for p in next_state["positions"]}
        equity = raw["curve"][0]["equity"]
        notes = raw["session_events"]
        for order in fills:
            official = market.b[t, market.code_index[order["code"]]]["o"]
            order["official_open_yen"] = float(official) if np.isfinite(official) and official > 0 else None
            order["model_roundtrip_bp"] = 0
    else:
        next_state = {"cash": CAPITAL, "positions": [], "claims": [], "realized": 0.0,
                      "events": [], "matching": {}, **carry}
        equity = next_state["cash"]
    result = {
        "day": day, "closed_jst": ledger.now().isoformat(), "mode": "replay" if replay else "paper",
        "roundtrip_bp": 0, "reference_only": True, "equity": equity, "checkpoint": next_state,
        "morning": order_status(book, day) if confirmed else {"status": "missing", "reason": order_status(book, day)["reason"]},
        "opening_orders": fills, "settled_trades": trades, "valuation_notes": notes,
        "market_version": archive.pins.get(f"clean/prices/{day[:7]}.parquet"),
    }
    if reference:
        result.update(reconstruction=reference, morning={"status":"reconstructed","reason":reference["note"]})
    original.save(path, result)
    return result
