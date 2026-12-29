"""Legacy shared P10+JG04 paper comparison, using the study's shared account settlement."""

# 制約: 寄りの約定は当日の日足データから事後的に推定している。一部の引け買付戦略では、この推定結果が引け注文の資金余力・保有枠に影響する。実際の約定可能性および注文時点での再現性は未検証である。

from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

import paper_rotation_practical as practical
from practical_account import CAP, buy_plan, day_start, initial
from practical_replay import step
from prospective import ranks_asof


def security(value):
    return value + "0" if len(value) == 4 else value


def jg_reservations(jg, state):
    cash = state["cash"]
    occupied = set(state["held"])
    rows = []
    for row in sorted(jg, key=lambda r: (r["rank"], r["code"])):
        c = security(str(row["code"]))
        if c in occupied or len(occupied) >= 10:
            continue
        limit = float(row["max_open_yen"])
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("JG04最大寄付価格がありません")
        shares = min(int(row["shares"]), int(cash // (limit * 100)) * 100)
        if shares <= 0:
            continue
        cash -= shares * limit
        occupied.add(c)
        rows.append(
            dict(
                code=c[:4],
                security=c,
                company=row.get("company", ""),
                rank=row["rank"],
                strategy="JG04",
                session="open",
                shares=shares,
                limit=limit,
                amount=shares * limit,
                status="conditional",
                condition="JG04の既存朝確認・当日の寄り条件に従う",
            )
        )
    return rows


def p10_orders(rows, excluded, slots, nav, cash, factors):
    by_code = {r["security"]: r for r in rows}

    def lookup(c):
        r = by_code[c]
        return r["reference"] * factors[c], r["lot"], 0.1

    items = buy_plan(by_code, excluded, slots, nav, cash, lookup)
    return [dict(by_code[c], shares=q, limit=float(lim), amount=float(rv)) for c, q, lim, rv in items]


def prepare(m, p, day, previous, jg, names):
    state = deepcopy(previous.get("state", initial()))
    day_start(state, day)
    ranks = ranks_asof(m, p, day).get("A", [])[:10]
    if len(ranks) != 10:
        raise ValueError("P10月末確定10候補が不足")
    rows = []
    for idx, c in enumerate(ranks, 1):
        ref = m.mark[p, m.j[c]]
        rows.append(
            dict(
                code=c[:4],
                security=c,
                company=names.get(c, ""),
                strategy="P10",
                rank=idx,
                session="close",
                reference=float(ref) if np.isfinite(ref) else 0.0,
                lot=m.lot(day, c),
            )
        )
    op = jg_reservations(jg, state)
    sell = [
        dict(
            code=c[:4],
            security=c,
            shares=v["q"],
            company=names.get(c, ""),
            strategy="P10",
            session="open",
        )
        for c, v in state["held"].items()
    ]
    # An explicit, non-binding example: all scheduled overnight sales succeed and
    # every JG04 order fills at its maximum price. Neither sale proceeds can fund P10.
    occupied = {r["security"] for r in op}
    reference = p10_orders(
        rows,
        occupied,
        10 - len(occupied),
        state["nav"],
        state["cash"] - sum(r["amount"] for r in op),
        {c: 1 for c in ranks},
    )
    for r in reference:
        r.update(
            status="conditional", condition="前日保有を全売却・JG04全件指値で成立・当日調整係数1の場合"
        )
    return dict(
        day=day,
        decision=m.days[p],
        candidates=op + rows,
        open_orders=op,
        close_candidates=rows,
        close_orders=[],
        conditional_close_orders=reference,
        sell_orders=sell,
        start_cash=state["cash"],
        start_nav=state["nav"],
        start_positions=len(state["held"]),
        note="JG04は既存の朝確認後に寄り条件を判定。P10の前夜参考株数は条件付き。朝のP10売却成否、JG04発注枠・実際の取得額、当日の調整係数で引け注文を決める。売却金は受渡まで使わない。日足による引け後再現。",
    )


def plan(day, decision, previous, jg, calendar):
    if calendar[calendar.index(day) - 1] != decision:
        raise ValueError("旧共有計画の営業日不一致")
    first = (pd.Timestamp(decision) - pd.DateOffset(months=15)).strftime("%Y-%m-01")
    with practical.market(first, decision) as m:
        return prepare(m, len(m.days) - 1, day, previous, jg, practical.companies(decision))


def settle(m, i, previous, jg, plan, calendar, names):
    day = m.days[i]
    state = deepcopy(previous.get("state", initial()))
    morning = deepcopy(state)
    from paper_actions import verify_market
    verify_market(m, i, morning)
    day_start(morning, day)
    if m.days[i - 1] != plan["decision"] or day != plan["day"]:
        raise ValueError("確定計画の日付不一致")
    if (morning["cash"], morning["nav"], len(morning["held"])) != (
        plan["start_cash"],
        plan["start_nav"],
        plan["start_positions"],
    ):
        raise ValueError("確定計画と日初残高が不一致")
    ranks = {"A": [r["security"] for r in plan["close_candidates"]]}
    sells = [r["security"] for r in plan["sell_orders"]]
    jg_items = []
    jg_names = {}
    for r in sorted(jg, key=lambda v: (v["rank"], v["code"])):
        c = security(str(r["code"]))
        jg_names[c] = r.get("company", "")
        filled = r["filled"]
        if filled is None:
            raise ValueError("JG04の寄り確認未了")
        px = {k: float(r[k]) if r.get(k) is not None else 0.0 for k in ("opening", "closing", "volume")}
        if filled and not all(np.isfinite(v) and v > 0 for v in px.values()):
            raise ValueError("JG04の成立時刻価格・出来高が不足")
        if not filled:
            px = {k: v if np.isfinite(v) else 0.0 for k, v in px.items()}
        jg_items.append(
            SimpleNamespace(
                code=c,
                shares=int(r["shares"]),
                max_open_yen=float(r["max_open_yen"]),
                filled=bool(filled),
                **px,
            )
        )

    def replay(target, orders):
        logs = defaultdict(list)
        step(
            m,
            i,
            "shared",
            target,
            ranks,
            {},
            calendar,
            lambda k, n, *row: logs[k].append(row),
            jg_items,
            frozen=dict(sell_open=sells, buy=orders),
        )
        return logs

    # This path includes the JG04 round trip, but its sale enters only T+2 receivables.
    # The cash variable below uses exclusively the opening cost and the settled starting cash.
    probe = deepcopy(state)
    opening = replay(probe, [])
    submitted = {row[2] for row in opening["jg-orders"]}
    observations = {r.code: r for r in jg_items}
    debit = sum(row[4] * observations[row[2]].opening for row in opening["jg-orders"])
    capacity = morning["cash"] - debit
    after = set(probe["held"])
    confirmed = p10_orders(
        plan["close_candidates"],
        after | submitted,
        10 - len(after) - len(submitted),
        morning["nav"],
        capacity,
        {c: m.factor[i, m.j[c]] for c in ranks["A"]},
    )
    logs = replay(state, [(r["security"], r["shares"], r["limit"], r["amount"]) for r in confirmed])
    trades = []
    profits = {r[0]: r[6] for r in logs["trades"] if r[7] == "opening"}
    for _, _, c, side, session, q, lim, reserve, px, status in logs["orders"]:
        trades.append(
            dict(
                code=c[:4],
                company=names.get(c, ""),
                strategy="P10",
                side=side,
                session=session,
                shares=q,
                price=px or None,
                limit=lim,
                amount=reserve,
                status="filled" if status in ("opening", "model_fill") else status,
                pnl=profits.get(c) if side == "sell" else None,
            )
        )
    for _, _, c, q, fill, reserve, gain in logs["jg-orders"]:
        obs = observations[c]
        trades.append(
            dict(
                code=c[:4],
                company=jg_names[c],
                strategy="JG04",
                side="buy",
                session="open",
                shares=q,
                price=obs.opening if fill else None,
                amount=reserve,
                limit=obs.max_open_yen,
                status="filled" if fill else "unfilled",
                pnl=None,
            )
        )
        if fill:
            trades.append(
                dict(
                    code=c[:4],
                    company=jg_names[c],
                    strategy="JG04",
                    side="sell",
                    session="close",
                    shares=fill,
                    price=obs.closing,
                    amount=fill * obs.closing,
                    status="filled",
                    pnl=gain,
                )
            )
    events = [
        dict(code=r[1], qty=r[2], basis=r[3], valuation=r[4], payment=r[5], status=r[6])
        for r in logs["claims"]
    ]
    for pos in morning["held"].values():
        pos["leg"] = "P10"
    trades.extend(
        practical.claim_entries(
            day, previous.get("state", {}).get("rights", []), morning, state, events, names
        )
    )
    realized = previous.get("realized", 0) + sum(r["pnl"] for r in trades if r["pnl"] is not None)
    positions = [
        dict(
            code=c[:4],
            company=names.get(c, ""),
            strategy="P10",
            entry=v["entry"],
            shares=v["q"],
            cost=v["cost"],
            price=m.mark[i, m.j[c]],
            market_value=v["q"] * m.mark[i, m.j[c]],
            unrealized=v["q"] * m.mark[i, m.j[c]] - v["cost"],
        )
        for c, v in state["held"].items()
    ]
    lots = deepcopy(previous.get("benchmark_lots", {}))
    matched_realized = previous.get("matched_realized", 0.0)
    index = m.idx.iloc[i]
    for trade in trades:
        if trade["status"] != "filled":
            continue
        px = float(index["O" if trade["session"] == "open" else "C"])
        if not np.isfinite(px) or px <= 0:
            raise ValueError("旧共有の同時刻TOPIX価格が不足")
        c = trade["code"]
        if trade["side"] == "buy":
            lots[c] = dict(basis=trade["shares"] * trade["price"], index=px)
        elif trade["side"] == "sell":
            b = lots.pop(c)
            matched_realized += b["basis"] * (px / b["index"] - 1)
    for e in events:
        lots.pop(e["code"][:4], None)
    benchmark_complete = previous.get("benchmark_complete", True) and not events
    matched = (
        matched_realized + sum(b["basis"] * (index["C"] / b["index"] - 1) for b in lots.values())
        if benchmark_complete
        else None
    )
    nav = state["nav"]
    peak = max(previous.get("peak", CAP), nav)
    dd = min(previous.get("max_drawdown", 0), nav / peak - 1)
    count = previous.get("days", 0) + 1
    ret = nav / morning["nav"] - 1
    delta = ret - previous.get("mean_return", 0.0)
    mean = previous.get("mean_return", 0.0) + delta / count
    m2 = previous.get("return_m2", 0.0) + delta * (ret - mean)
    sharpe = mean * np.sqrt(252 * (count - 1) / m2) if count > 1 and m2 > 0 else None
    utilization = sum(v["market_value"] for v in positions) / nav
    return dict(
        nav=state["nav"],
        cash=state["cash"],
        state=state,
        realized=realized,
        unrealized=state["nav"] - CAP - realized,
        positions=positions,
        trades=trades,
        peak=peak,
        max_drawdown=dd,
        matched_topix=matched,
        utilization=utilization,
        sharpe=sharpe,
        benchmark_lots=lots,
        matched_realized=matched_realized,
        benchmark_complete=benchmark_complete,
        days=count,
        mean_return=mean,
        return_m2=m2,
        metrics=dict(matched_topix=matched, utilization=utilization, max_drawdown=dd, sharpe=sharpe),
        day_pnl=state["nav"] - morning["nav"],
        confirmed_close_orders=confirmed,
        cash_after_open=capacity,
        free_slots_after_open=10 - len(after) - len(submitted),
        unsettled=sum(state["settle"].values()),
        measured_cost=None,
        close_model="日足と既存JG04朝確定の引け後再現",
    )


def close(day, decision, previous, jg, plan, calendar):
    if decision != plan["decision"]:
        raise ValueError("固定した前夜の判断日が一致しません")
    first = (pd.Timestamp(decision) - pd.DateOffset(months=2)).strftime("%Y-%m-01")
    for pos in previous.get("state", {}).get("held", {}).values():
        first = min(first, pos["entry"])
    with practical.market(first, day) as m:
        return settle(m, len(m.days) - 1, previous, jg, plan, calendar, practical.companies(day))
