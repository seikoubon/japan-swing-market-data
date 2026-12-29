"""Prospective C_original plans and settlement using the archived capital-efficiency replay."""

import copy
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from importlib.util import module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = "practical-trading-capital-efficiency-20261201"
sys.path.insert(0, str(ROOT / "paper_runtime/practical-trading-methods-followup-20261201"))
from practical_account import CAP, buy_plan, day_start, upper
from practical_replay import CLEAN, LOTS, Market
from prospective import ranks_asof
from research_workspace import temporary_duckdb

PORTFOLIOS = {"P10_C_original": "P10", "P05_P10_C_original": "P05+P10"}


@lru_cache
def research(root):
    spec = spec_from_file_location("replay", Path(root) / "paper_runtime" / STUDY / "replay.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def market(first, last):
    with TemporaryDirectory(prefix="rotation-practical-") as work, np.errstate(all="ignore"):
        m = Market(CLEAN, first, last, Path(work), LOTS)
        try:
            if m.days[-1] != last:
                raise ValueError(f"確定日足が不足 {last}")
            yield m
        finally:
            m.close()


def companies(day):
    with temporary_duckdb() as db:
        return dict(
            db.execute(
                "SELECT Code, CoName FROM read_parquet(?) WHERE Date = ?",
                [str(CLEAN / "master" / (day[:7] + ".parquet")), day],
            ).fetchall()
        )


def tickets(rows, held, cash, nav, excluded=(), reserved=0, slots_reserved=0):
    budget = min(CAP, nav)
    room = max(0, min(cash, budget - sum(v["cost"] for v in held.values())) - reserved)
    by_code = {r["security"]: r for r in rows}

    def lookup(c):
        r = by_code[c]
        return r["reference"], r["lot"], 1.0

    orders = buy_plan(
        by_code, set(held) | set(excluded), 10 - len(held) - slots_reserved, budget / 10, room, lookup
    )
    return [dict(by_code[c], shares=q, limit=limit, amount=reserve) for c, q, limit, reserve in orders]


def plan_from_market(root, m, p, day, previous, calendar, names):
    ranks = ranks_asof(m, p, day).get("A", [])[:10]
    if len(ranks) != 10:
        raise ValueError("P10の確定月末ランキング不足")

    def candidates(codes, leg, session):
        rows = []
        for rank, c in enumerate(codes, 1):
            ref = float(m.mark[p, m.j[c]])
            if not np.isfinite(ref):
                ref = 0
            rows.append(
                dict(
                    rank=rank,
                    code=c[:4],
                    security=c,
                    company=names.get(c, ""),
                    strategy=leg,
                    session=session,
                    reference=ref,
                    lot=m.lot(day, c),
                    limit=upper(ref) if ref > 0 else None,
                )
            )
        return rows

    ibs = candidates(m.ibs_names(p), "P05", "open")
    momentum = candidates(ranks, "P10", "close")
    data = {}
    for key, portfolio in PORTFOLIOS.items():
        state = copy.deepcopy(previous[key]["state"]) if key in previous else research(root).newstate()
        day_start(state, day)
        opening = ibs if "P05" in portfolio else []
        op = tickets(opening, state["held"], state["cash"], state["nav"])
        sells = []
        for c, pos in state["held"].items():
            due = (
                pos["leg"] == "P10"
                or pos.get("pending")
                or m.ibs[p, m.j[c]] > 0.9
                or calendar.index(day) - calendar.index(pos["entry"]) >= 10
            )
            if due:
                sells.append(
                    dict(
                        code=c[:4],
                        security=c,
                        company=names.get(c, ""),
                        shares=pos["q"],
                        strategy=pos["leg"],
                        session="open",
                    )
                )
        data[key] = dict(
            candidates=opening + momentum,
            open_orders=op,
            close_candidates=momentum,
            sell_orders=sells,
            note="P10は前夜の上位10銘柄から、朝の売買後の現金・空き枠と確認できた始値で引け注文を決定。日足による引け後再現。",
            decision=m.days[p],
            start_cash=state["cash"],
            start_nav=state["nav"],
            start_positions=len(state["held"]),
            measured_cost=None,
        )
    return data


def plan(root, decision, day, previous, calendar):
    if calendar[calendar.index(day) - 1] != decision:
        raise ValueError("計画は直前営業日の確定データが必要です")
    first = (pd.Timestamp(decision) - pd.DateOffset(months=15)).strftime("%Y-%m-01")
    with market(first, decision) as m:
        return plan_from_market(root, m, len(m.days) - 1, day, previous, calendar, companies(decision))


class Capture:
    def __init__(self, engine):
        self.rows = defaultdict(list)
        self.w = {}
        for key, fields in engine.FILES.items():

            def record(row, key=key, fields=fields.split()):
                self.rows[key].append(dict(zip(fields, row, strict=True)))

            self.w[key] = record


def confirmed_close_orders(frozen, held, cash, opening_prices):
    """Only sealed prior references, confirmed holdings/cash and observable opening prices."""
    valid = [r for r in frozen["close_candidates"] if opening_prices.get(r["security"], 0) > 0]
    return tickets(valid, held, cash, frozen["start_nav"])


def morning_resources(day, start, morning_orders, rights_events, corporate_factors):
    """Settle only the morning auction; unsold positions and unpaid claims generate no cash."""
    held = copy.deepcopy(start["held"])
    cash = start["cash"]
    for c, pos in held.items():
        pos["q"] /= corporate_factors[c]
    for event in rights_events:
        del held[event["code"]]
    for order in morning_orders:
        if order["phase"] != "open":
            raise ValueError("朝余力の更新には寄り付きの記録だけを使用します")
        c = order["code"]
        if order["status"] != "filled":
            if order["side"] == "sell":
                held[c]["pending"] = True
            continue
        amount = order["qty"] * order["price"]
        if order["side"] == "sell":
            del held[c]
            cash += amount
        else:
            held[c] = dict(
                code=c, leg=order["leg"], q=order["qty"], cost=amount, entry=day, initial_q=order["qty"]
            )
            cash -= amount
    return held, cash


def compare_tickets(expected, actual):
    a = [(r["security"], r["shares"], r["limit"], r["amount"]) for r in expected]
    b = [(r["code"], r["qty"], r["limit_yen"], r["reserve"]) for r in actual]
    if a != b:
        raise ValueError(f"研究注文と前夜固定・朝確定注文が不一致 {a} {b}")


def claim_entries(day, prior_claims, morning, closing, events, names):
    """Carry the stock basis into its entitlement and recognize P&L once on model payment."""
    entries = []
    prior_paid = {(c["day"], c["code"]) for c in prior_claims if c["paid"]}
    for claim in morning["rights"]:
        identity = claim["day"], claim["code"]
        if claim["paid"] and identity not in prior_paid:
            amount = claim["value"]
            entries.append(
                dict(
                    code=claim["code"][:4],
                    company=claim["company"],
                    strategy=claim["leg"],
                    session="payment",
                    side="claim",
                    status="claim_paid",
                    shares=claim["shares"],
                    entry=claim["day"],
                    payment=day,
                    amount=amount,
                    basis=claim["basis"],
                    cash_change=amount,
                    pnl=amount - claim["basis"],
                )
            )
    by_identity = {(c["day"], c["code"]): c for c in closing["rights"]}
    for event in events:
        c = event["code"]
        claim = by_identity[day, c]
        pos = morning["held"][c]
        claim.update(basis=event["basis"], shares=event["qty"], leg=pos["leg"], company=names.get(c, ""))
        entries.append(
            dict(
                code=c[:4],
                company=claim["company"],
                strategy=claim["leg"],
                session="rights",
                side="claim",
                status=claim["status"],
                shares=claim["shares"],
                entry=day,
                payment=claim["payment"],
                amount=claim["value"],
                basis=claim["basis"],
                cash_change=0,
                pnl=None,
                unrealized=claim["value"] - claim["basis"],
            )
        )
    return entries


def close_account(engine, m, i, key, portfolio, frozen, prev, calendar, name_map):
    day = m.days[i]
    if frozen["decision"] != m.days[i - 1]:
        raise ValueError("固定計画と約定日が連続していません")
    state = copy.deepcopy(prev["state"]) if prev else engine.newstate()
    start = copy.deepcopy(state)
    from paper_actions import verify_market
    verify_market(m, i, start)
    day_start(start, day)
    if (start["cash"], start["nav"], len(start["held"])) != (
        frozen["start_cash"],
        frozen["start_nav"],
        frozen["start_positions"],
    ):
        raise ValueError("確定済み開始残高が一致しません")
    cands = frozen["candidates"]
    rank = {"A": [v["security"] for v in frozen["close_candidates"]]}
    ibs = [v["security"] for v in cands if v["strategy"] == "P05"]
    capture = Capture(engine)
    engine.phase_run(
        m,
        i,
        (portfolio, "C_original", "paper"),
        state,
        rank,
        ibs,
        [],
        calendar,
        {d: n for n, d in enumerate(calendar)},
        capture,
    )
    orders = capture.rows["orders"]

    def selected(phase, side):
        return [r for r in orders if r["phase"] == phase and r["side"] == side]

    compare_tickets(frozen["open_orders"], selected("open", "buy"))
    morning_sales = selected("open", "sell")
    sells = {v["security"] for v in frozen["sell_orders"]}
    if {r["code"] for r in morning_sales} != {c for c in sells if m.listed[i, m.j[c]]}:
        raise ValueError("前夜確定売却予定が研究条件と不一致")
    after_open, cash_after_open = morning_resources(
        day,
        start,
        [r for r in orders if r["phase"] == "open"],
        capture.rows["rights-events"],
        {c: m.factor[i, m.j[c]] for c in start["held"]},
    )
    opens = {v["security"]: m.o[i, m.j[v["security"]]] for v in frozen["close_candidates"]}
    confirmed = confirmed_close_orders(frozen, after_open, cash_after_open, opens)
    compare_tickets(confirmed, selected("close", "buy"))
    fills = [r for r in orders if r["status"] == "filled"]
    close_buys = [r for r in fills if r["phase"] == "close" and r["side"] == "buy"]
    # Same starting holdings and pre-auction reservations as the A_cap control.
    baseline_orders = tickets(
        frozen["close_candidates"],
        start["held"],
        start["cash"],
        start["nav"],
        [v["security"] for v in frozen["open_orders"]],
        sum(v["amount"] for v in frozen["open_orders"]),
        len(frozen["open_orders"]),
    )
    baseline_codes = {v["security"] for v in baseline_orders}
    released_codes = [r["code"][:4] for r in close_buys if r["code"] not in baseline_codes]
    # Follow the study's A path from its own cash/holdings; for a combination the
    # published preplanned control has two fixed sleeves. This is analysis only.
    control_way = "A_equity" if portfolio == "P10" else "A_fixed"
    control = (
        copy.deepcopy(prev["comparison_state"]) if "comparison_state" in prev else engine.newstate()
    )
    control_log = Capture(engine)
    engine.phase_run(
        m,
        i,
        (portfolio, control_way, "paper"),
        control,
        rank,
        ibs,
        [],
        calendar,
        {d: n for n, d in enumerate(calendar)},
        control_log,
    )
    control_buys = {
        (r["leg"], r["code"])
        for r in control_log.rows["orders"]
        if r["side"] == "buy" and r["status"] == "filled"
    }
    added = [
        r["code"][:4] for r in fills if r["side"] == "buy" and (r["leg"], r["code"]) not in control_buys
    ]
    sale_amount = sum(r["qty"] * r["price"] for r in morning_sales if r["status"] == "filled")
    reuse = max(
        0, sum(r["qty"] * r["price"] for r in close_buys) - max(0, cash_after_open - sale_amount)
    )
    account = capture.rows["accounts"][0]
    trades = []
    logs = {r["code"]: r for r in capture.rows["trades"]}
    for r in orders:
        c = r["code"]
        trades.append(
            dict(
                code=c[:4],
                company=name_map.get(c, ""),
                strategy=r["leg"],
                side=r["side"],
                session=r["phase"],
                status=r["status"],
                shares=r["qty"],
                limit=r["limit_yen"],
                amount=r["reserve"],
                price=r["price"] if r["status"] == "filled" else None,
                pnl=logs.get(c, {}).get("pnl") if r["side"] == "sell" else None,
            )
        )
    trades.extend(
        claim_entries(
            day,
            prev.get("state", {}).get("rights", []),
            start,
            state,
            capture.rows["rights-events"],
            name_map,
        )
    )
    realized = prev.get("realized", 0) + sum(t["pnl"] for t in trades if t["pnl"] is not None)
    benchmark = dict(prev.get("benchmark_lots", {}))
    topix_realized = prev.get("topix_realized", 0.0)
    index = m.idx.iloc[i]

    def price(session):
        value = float(index["O" if session == "open" else "C"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"TOPIX約定時刻の指数値がありません {day} {session}")
        return value

    for r in fills:
        c = r["code"]
        if r["side"] == "sell":
            lot = benchmark.pop(c)
            topix_realized += lot["basis"] * (price(r["phase"]) / lot["index"] - 1)
        else:
            benchmark[c] = dict(index=price(r["phase"]), basis=r["qty"] * r["price"])
    for r in capture.rows["rights-events"]:
        # A delisting is not an auction. Keep the exact-match series unavailable from this point.
        benchmark.pop(r["code"], None)
    benchmark_complete = prev.get("benchmark_complete", True) and not capture.rows["rights-events"]
    topix_pnl = topix_realized + sum(
        v["basis"] * (price("close") / v["index"] - 1) for v in benchmark.values()
    )
    positions = []
    for c, pos in state["held"].items():
        px = m.mark[i, m.j[c]]
        positions.append(
            dict(
                code=c[:4],
                company=name_map.get(c, ""),
                strategy=pos["leg"],
                entry=pos["entry"],
                shares=pos["q"],
                cost=pos["cost"],
                price=px,
                market_value=pos["q"] * px,
                unrealized=pos["q"] * px - pos["cost"],
            )
        )
    skips = capture.rows["skips"]
    capital_days = prev.get("capital_days", 0.0) + (account["day_cost"] + account["night_cost"]) / 2
    nav = account["nav"]
    peak = max(prev.get("peak", CAP), nav)
    dd = min(prev.get("max_dd", 0), nav / peak - 1)
    metrics = dict(
        day_cost=account["day_cost"],
        night_cost=account["night_cost"],
        day_stock=account["day_stock"],
        night_stock=account["night_stock"],
        day_n=account["day_n"],
        night_n=account["night_n"],
        intraday_exposure=account["day_stock"],
        overnight_exposure=account["night_stock"],
        utilization=account["night_stock"] / nav,
        capital_days=(account["day_cost"] + account["night_cost"]) / 2,
        profit_per_million_capital_day=(nav - CAP) * 1e6 / capital_days if capital_days else None,
        matched_topix=topix_pnl if benchmark_complete else None,
        excess_pnl=(nav - CAP - topix_pnl) if benchmark_complete else None,
        slot_skips=sum(r["count"] for r in skips if r["reason"] == "slots"),
        cash_skips=sum(r["count"] for r in skips if r["reason"] == "buying_power"),
        reused_cash=reuse,
        added_trades=len(added),
        added_codes=added,
        added_vs=control_way,
        added_from_released_capacity=released_codes,
        unfilled=sum(r["status"] != "filled" for r in orders),
        measured_cost=None,
        max_drawdown=dd,
    )
    return dict(
        nav=nav,
        cash=state["cash"],
        realized=realized,
        unrealized=nav - CAP - realized,
        positions=positions,
        trades=trades,
        metrics=metrics,
        state=state,
        peak=peak,
        max_dd=dd,
        capital_days=capital_days,
        benchmark_lots=benchmark,
        benchmark_complete=bool(benchmark_complete),
        topix_realized=topix_realized,
        confirmed_close_orders=confirmed,
        comparison_state=control,
        cash_after_open=cash_after_open,
        free_slots_after_open=10 - len(after_open),
        skips=skips,
        day_pnl=account["pnl"],
        close_model="日足を用いた引け後再現",
    )


def close(root, day, frozen, previous, calendar):
    previous_day = calendar[calendar.index(day) - 1]
    first = (pd.Timestamp(previous_day) - pd.DateOffset(months=2)).strftime("%Y-%m-01")
    for key in PORTFOLIOS:
        account = previous.get(key, {})
        for field in ("state", "comparison_state"):
            for pos in account.get(field, {}).get("held", {}).values():
                first = min(first, pos["entry"])
    with market(first, day) as m:
        names = companies(day)
        return {
            k: close_account(
                research(root),
                m,
                len(m.days) - 1,
                k,
                portfolio,
                frozen[k],
                previous.get(k, {}),
                calendar,
                names,
            )
            for k, portfolio in PORTFOLIOS.items()
        }
