"""Independent 1306 paper sleeve for the shared no-RSS daily runner."""

from bisect import bisect_right
from datetime import date, datetime, timedelta
from html import unescape
from math import floor, isfinite
from pathlib import Path
import re
from urllib.error import URLError
from urllib.request import urlopen

import duckdb

import ledger
import paper_inputs
from paper_drafts import REFERENCE_START, reconstruction, confirmation_window, fingerprint
from r2_cache import publish
from research_workspace import temporary_duckdb


ROOT = Path(__file__).resolve().parents[1]
DESK = ROOT / "output/paper-topix-friday"
KEY = "TOPIX金曜・6ATR"
CODE = "1306"
START = "2026-12-01"
CAPITAL = 1_000_000
LOT = 10
GAP = 0.03
STOP = 0.0125
MULTIPLE = 6
ISSUER = "https://nextfunds.jp/lineup/1306/"
WaitForData = paper_inputs.WaitForData


def read(path):
    return ledger.original.load(path) if path.is_file() else None


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, record)


def initialize(calendar, book=None):
    book = book or DESK
    path = book / "account.json"
    with ledger.book_lock(book):
        opened = read(path)
        if opened:
            return opened
        now = ledger.now()
        if START not in calendar or now >= ledger.clock(START, "09:00"):
            raise ValueError("開始日の寄り前に東証営業日を確認して登録してください")
        result = dict(
            strategy=KEY, mode="paper", code=CODE, first_day=START, registered_jst=now.isoformat(),
            capital=CAPITAL, lot=LOT, lot_source=ISSUER, long_slots=1, weekday="Friday",
            momentum_bars=200, atr_bars=15, atr_multiple=MULTIPLE, stop=STOP,
            buy_gap_ceiling=GAP, starting_positions=[], execution_cost_status="未計測",
        )
        save(path, result)
        return result


def enabled(day, book=None):
    return day >= START and ((book or DESK) / "account.json").is_file()


def pending_dates(through, calendar, book=None):
    book = book or DESK
    if not enabled(through, book):
        return []
    last = max((p.parent.name for p in book.glob("20??-??-??/closing.json")), default="")
    return [day for day in calendar if START <= day <= through and day > last]


def carry(day, calendar, book):
    if day == START:
        return dict(cash=CAPITAL, position=None, benchmark=None, pending_sell=None)
    previous = calendar[calendar.index(day) - 1]
    row = read(book / previous / "closing.json")
    if row is None:
        raise WaitForData(f"{previous} のTOPIX金曜の締め待ち")
    return row["checkpoint"]


def bar_history(day, *, history=False):
    first = ledger.clock(day, "00:00").date().replace(day=1)
    if history:
        # A generous read window provides 201 valid bars despite suspended sessions.
        first = first.replace(year=first.year - 2)
    prices = paper_inputs.DATA / "prices"
    paths = [str(p) for p in sorted(prices.glob("*.parquet")) if str(first)[:7] <= p.stem <= day[:7]]
    if not paths or not (prices / f"{day[:7]}.parquet").is_file():
        raise WaitForData(f"{day} のJ-Quants株価待ち")
    try:
        with temporary_duckdb(threads=2) as db:
            rows = db.execute("""
                SELECT Date::VARCHAR, O, H, L, C, Vo, AdjFactor, ExRT
                FROM read_parquet(?, union_by_name=true)
                WHERE Code='13060' AND Date BETWEEN ?::DATE AND ?::DATE ORDER BY Date
            """, [paths, str(first) if history else day, day]).fetchall()
    except duckdb.Error as exc:
        raise WaitForData(f"{day} の1306日足の読み込み待ち") from exc
    bars = {}
    for session, opening, high, low, close, volume, factor, rights in rows:
        if session in bars:
            raise ValueError(f"{session} の1306日足が重複しています")
        valid = all(v is not None and isfinite(v) and v > 0 for v in (opening, high, low, close, volume))
        valid_factor = factor is not None and isfinite(factor) and factor > 0
        hard = rights == "3" or (valid and not valid_factor)
        hard |= factor not in (1, None) and rights not in ("1", "2")
        bars[session] = dict(open=opening if valid and not hard else None,
                             high=high if valid and not hard else None,
                             low=low if valid and not hard else None,
                             close=close if valid and not hard else None,
                             factor=factor if valid_factor and not hard else 1, frozen=hard, exrt=rights)
    return bars


def indicators(day, bars, calendar):
    """Restate only preceding bars onto the decision day's trading basis."""
    if not bars.get(day, {}).get("close"):
        return None
    scale = 1.0
    valid = []
    for session in reversed(calendar[:calendar.index(day) + 1]):
        bar = bars.get(session)
        if not bar:
            continue
        if bar["frozen"]:
            break
        if bar["close"] is not None:
            valid.append([bar[key] * scale for key in ("high", "low", "close")])
            if len(valid) == 201:
                break
        scale *= bar["factor"]
    if len(valid) < 16:
        raise WaitForData(f"{day} の有効なATR足が不足しています")
    ranges = [max(h - l, abs(h - prev[2]), abs(l - prev[2]))
              for (h, l, _), prev in zip(valid[:15], valid[1:16])]
    return dict(close=valid[0][2], lag_close=valid[200][2] if len(valid) == 201 else None,
                atr=sum(ranges) / 15)


def order_for(day, previous, state, decision):
    pending = state["pending_sell"]
    position = state["position"]
    if pending and position:
        return dict(order_id=f"{KEY}/{day}/sell", side="sell", code=CODE,
                    shares=position["shares"], reason=pending["reason"], signal_date=pending["date"])
    if position or not decision or decision["action"] != "buy":
        return None
    limit = decision["close"] * (1 + GAP)
    shares = floor(min(CAPITAL, state["cash"]) / (limit * LOT)) * LOT
    if shares < LOT:
        return None
    return dict(order_id=f"{KEY}/{day}/buy", side="buy", code=CODE, shares=shares,
                reason="金曜の200本順張り", signal_date=previous, reference=decision["close"],
                limit=limit, reserved_cash=shares * limit)


def prepare(day, calendar, *, confirm=False, book=None, overnight=False):
    book = book or DESK
    if not enabled(day, book) or day not in calendar:
        raise ValueError("登録後の東証営業日が必要です")
    with ledger.book_lock(book):
        folder = book / day
        sealed = folder / "morning.json"
        if (row := read(sealed)) is not None:
            return row
        previous = calendar[calendar.index(day) - 1]
        state = carry(day, calendar, book)
        previous_row = read(book / previous / "closing.json") if day > START else None
        decision = previous_row["decision"] if previous_row else None
        order = order_for(day, previous, state, decision)
        stamp = ledger.now()
        result = dict(day=day, as_of_jst=stamp.isoformat(), previous=previous, order=order,
                      checkpoint_sha256=fingerprint(state), signal=decision, cash=state["cash"],
                      holdings=int(state["position"] is not None))
        if confirm:
            if not confirmation_window(day, stamp, overnight=overnight, start="08:00"):
                raise WaitForData("ペーパー注文の確定は当日09:00 JSTより前")
            save(sealed, result)
        return result


def status(day, book=None):
    book = book or DESK
    row = read(book / day / "morning.json")
    if row:
        return {"status": "confirmed", "orders": int(row["order"] is not None), "holdings": row["holdings"]}
    return {"status": "pending", "reason": "朝の確定記録なし"}


def adjusted(position, factor, frozen):
    if position is None:
        return None
    return {**position, "shares": position["shares"] / factor, "entry": position["entry"] * factor,
            "mark": position["mark"] * factor, "frozen": position["frozen"] or frozen}


def position_at(day, shares, price):
    return dict(day=day, shares=shares, entry=price, mark=price, frozen=False)


def rights_date(day, calendar):
    record = day[:4] + "-07-10"
    # Last settlement date on or before the record date, then T+2.
    pos = bisect_right(calendar, record) - 2
    if 0 <= pos < len(calendar) and calendar[pos] == day and day[5:] >= "07-01":
        return record
    return None


def close_step(day, state, ticket, bars, calendar):
    bar = bars.get(day, dict(open=None, close=None, factor=1, frozen=False))
    opening, close, factor, frozen = (bar[k] for k in ["open", "close", "factor", "frozen"])
    cash, pending = state["cash"], state["pending_sell"]
    if state["position"] and not frozen:
        from paper_actions import verify_adjusted
        verify_adjusted("13060",day,state["position"]["shares"],bar,LOT)
    position = adjusted(state["position"], factor, frozen)
    benchmark = adjusted(state["benchmark"], factor, frozen)
    record = rights_date(day, calendar)
    claims = dict(record_date=record, strategy_units=position["shares"] if position else 0,
                  benchmark_units=benchmark["shares"] if benchmark else 0) if record else None
    order = ticket["order"] if ticket else None
    execution = None
    realized = 0
    closed_hold = None
    if order:
        side = order["side"]
        price = None
        quantity = position["shares"] if side == "sell" else order["shares"]
        reason = "未約定・有効な始値なし"
        if side == "sell" and position["frozen"]:
            reason = "未約定・権利処理確認待ち"
        elif side == "sell" and abs(quantity / LOT - round(quantity / LOT)) > 1e-8:
            reason = "未約定・売買単位確認待ち"
        elif side == "buy" and factor != 1:
            reason = "未約定・価格基準変更"
        elif opening is not None:
            if side == "buy" and (opening > order["limit"] or opening * quantity > cash + 1e-7):
                reason = "未約定・買い上限または余力"
            else:
                reason = "公式始値で仮想約定"
                price = opening
                if side == "buy":
                    position = position_at(day, quantity, price)
                    cash -= price * quantity
                else:
                    realized = (price - position["entry"]) * quantity
                    cash += price * quantity
                    closed_hold = calendar.index(day) - calendar.index(position["day"])
                    position = pending = None
        execution = dict(**{**order, "shares": quantity}, fill=price, status=reason,
                         realized_yen=realized if side == "sell" and price else None,
                         holding_sessions=closed_hold)

    if day == START and opening is not None:
        benchmark = position_at(day, CAPITAL / opening, opening)
    for item in (position, benchmark):
        if item and not item["frozen"] and close is not None:
            item["mark"] = close
    signal = {"action": "none", "reason": "シグナルなし"}
    if pending:
        signal = {"action": "sell", "reason": pending["reason"], "signal_date": pending["date"], "carried": True}
    elif position and position["frozen"]:
        signal["reason"] = "権利処理確認待ち"
    elif close is None:
        signal["reason"] = "有効な日足なし"
    elif position or date.fromisoformat(day).weekday() == 4:
        values = indicators(day, bars, calendar)
        signal.update(values)
        if position:
            move = close - position["entry"]
            exit_reason = ("6ATR利確" if move > values["atr"] * MULTIPLE else
                           "1.25%損切り" if close < position["entry"] * (1 - STOP) else None)
            if exit_reason:
                pending = {"date": day, "reason": exit_reason}
                signal.update(action="sell", reason=exit_reason)
        elif values["lag_close"] is None:
            signal["reason"] = "200本前の有効足が不足"
        elif values["close"] > values["lag_close"]:
            signal.update(action="buy", reason="金曜の200本順張り")

    mark = position["shares"] * position["mark"] if position else 0
    bm_mark = benchmark["shares"] * benchmark["mark"] if benchmark else None
    return dict(
        day=day, strategy=KEY, opening=opening, close=close, decision=signal, execution=execution,
        realized_price_yen=realized, order_count=int(order is not None), claims=claims,
        filed=ledger.now().isoformat(), position_value=mark, benchmark_value=bm_mark,
        equity=cash + mark, cash=cash,
        checkpoint=dict(cash=cash, position=position, benchmark=benchmark, pending_sell=pending),
    )


def settle(day, calendar, book=None):
    book = book or DESK
    if day not in calendar or not enabled(day, book):
        raise ValueError("登録後の東証営業日が必要です")
    if ledger.now() < ledger.clock(day, "15:30"):
        raise WaitForData(f"{day} の大引け待ち")
    with ledger.book_lock(book):
        folder = book / day
        path = folder / "closing.json"
        prior = read(path)
        if prior is not None:
            publish_performance(book, ledger.now().date().isoformat())
            return prior
        state = carry(day, calendar, book)
        ticket = read(folder / "morning.json")
        reference = None
        if ticket is None and day >= REFERENCE_START:
            previous = calendar[calendar.index(day)-1]
            previous_close = read(book / previous / "closing.json")
            decision = previous_close["decision"] if previous_close else None
            ticket = dict(order=order_for(day, previous, state, decision), checkpoint_sha256=fingerprint(state))
            reference = dict(reconstruction(day, previous), plan=ticket)
        if ticket and ticket["checkpoint_sha256"] != fingerprint(state):
            raise ValueError("朝確定後に前営業日の状態が変わりました")
        full_history = bool(state["position"] or (ticket and ticket["order"]) or date.fromisoformat(day).weekday() == 4)
        bars = bar_history(day, history=full_history)
        result = close_step(day, state, ticket, bars, calendar)
        if reference:
            result["reconstruction"] = reference
        result["capacity"] = capacity_evidence(day, result["position_value"], state["cash"])
        save(path, result)
        publish_performance(book, ledger.now().date().isoformat())
        return result


def capacity_evidence(day, marked_value, opening_cash):
    """Keep same-date observations separate because these ledgers have independent budgets."""
    result = []
    for path in (
        ROOT / "output/paper-s2-d" / day,
        ROOT / "output/paper-idr26" / day,
        ROOT / "output/paper-basic-pairs/paper" / day,
    ):
        sliced = read(path / "closing.json") or read(path / "close.json") or {}
        ticket = read(path / "morning.json") or read(path / "buy-confirmation.json") or {}
        for key, metrics in (sliced.get("metrics") or {path.parent.name: sliced}).items():
            plan = ticket.get("accounts", {}).get(key, ticket)
            account = metrics.get("checkpoint", {})
            positions = metrics.get("positions", account.get("positions"))
            cash = metrics.get("cash", account.get("cash"))
            orders = plan.get("orders")
            if cash is not None and positions is not None and isinstance(orders, list):
                reserves = [x.get("reserved_yen", x.get("reserved_cash")) for x in orders]
                result.append(dict(
                    account=key, cash=cash, holdings=positions if isinstance(positions, int) else len(positions),
                    orders=len(orders), order_reserved_yen=sum(reserves) if all(x is not None for x in reserves) else None,
                ))
    return dict(own_opening_cash=opening_cash, own_closing_position_value=marked_value,
                same_day=result, transferability="独立口座・共通余力は未確認")


def refresh_distributions(book, through):
    """Accrue confirmed issuer amounts to eligible positions, never to buying power."""
    years = {claim["record_date"] for path in book.glob("20??-??-??/closing.json")
             if (claim := read(path)["claims"]) and claim["record_date"] <= through
             and (claim["strategy_units"] or claim["benchmark_units"])}
    pending = [term for term in sorted(years) if not (book / "dividends" / f"{term}.json").is_file()]
    if not pending:
        return
    try:
        with urlopen(ISSUER, timeout=5) as response:
            source = response.read().decode("utf-8")
    except (OSError, URLError, UnicodeError):
        return
    words = unescape(re.sub(r"<[^>]+>", " ", source))
    section = re.search(r"分配金情報\s+決算日\s*金額\s*（100口あたり）(.*?)分配金支払い基準日", words, re.S)
    if not section:
        return
    for term in pending:
        year = term[:4]
        matches = re.findall(rf"{year}年07月10日\s*([\d,.]+)\s*円", section[1])
        if len(matches) == 1:
            amount = float(matches[0].replace(",", "")) / 100
            save(book / "dividends" / f"{term}.json",
                 dict(record_date=term, yen_per_unit=amount, source=ISSUER, observed_jst=ledger.now().isoformat()))


def cost_for(book, row):
    execution = row["execution"]
    if not execution or execution["fill"] is None:
        return None
    proof = read(book / row["day"] / "reviewed" / (execution["side"] + ".json"))
    if not proof or proof.get("order_id") != execution["order_id"] or not proof.get("source"):
        return None
    try:
        stamp = datetime.fromisoformat(proof.get("observed_at_jst", ""))
    except (ValueError, TypeError):
        return None
    value = proof.get("observed_execution_cost_yen")
    if (stamp.utcoffset() == timedelta(hours=9) and str(stamp.date()) == row["day"]
            and stamp >= ledger.clock(row["day"], "09:00")
            and type(value) in (float, int) and isfinite(value)):
        return value
    return None


def performance(book, closings=None):
    """Compute distribution-adjusted comparisons on a common, closed-day axis."""
    rows = []
    totals = [0.0, 0.0]
    peaks, dd, exposure, held, unknown = ([0, 0] for _ in range(5))
    completed = 0
    measured_cost = 0.0
    measured = filled = 0
    if closings is None:
        closings = [read(path) for path in sorted(book.glob("20??-??-??/closing.json"))]
    for r in closings:
        execution = r["execution"]
        if execution and execution["fill"] is not None:
            filled += 1
            completed += execution["side"] == "sell"
            cost = cost_for(book, r)
            if cost is not None:
                measured += 1
                measured_cost += cost
        if claim := r["claims"]:
            term = read(book / "dividends" / f"{claim['record_date']}.json")
            for i, units in enumerate((claim["strategy_units"], claim["benchmark_units"])):
                if units:
                    if term is None:
                        unknown[i] += 1
                    else:
                        totals[i] += units * term["yen_per_unit"]
        results = []
        for i, rmark in enumerate((r["position_value"], r["benchmark_value"])):
            pnl_price = r["equity"] - CAPITAL if i == 0 else rmark - CAPITAL if rmark is not None else None
            if rmark is not None:
                exposure[i] += rmark
                held[i] += rmark > 0
            pnl = pnl_price + totals[i] if pnl_price is not None and not unknown[i] else None
            if pnl is not None:
                peaks[i] = max(peaks[i], pnl)
                dd[i] = max(dd[i], peaks[i] - pnl)
            results.append(dict(
                price_pnl=pnl_price, total_pnl=pnl, max_drawdown=dd[i] if pnl is not None else None,
                position_value=rmark, held_days=held[i] if rmark is not None else None,
                flat_days=len(rows) + 1 - held[i] if rmark is not None else None,
                sum_position_values=exposure[i], distribution=totals[i], pending_distributions=unknown[i],
                pnl_per_million_exposure_day=pnl / exposure[i] * CAPITAL if pnl is not None and exposure[i] else None,
            ))
        rows.append(dict(
            day=r["day"], strategy=results[0], buy_hold=results[1], closed_trades=completed,
            filled_legs=filled, measured_legs=measured, measured_cost_yen=measured_cost if measured else None,
            cost_status="未計測" if not measured else "実測" if measured == filled else "一部実測",
        ))
    return rows


def publish_performance(book, through):
    refresh_distributions(book, through)
    points = []
    for row in performance(book):
        point = {key: val for key, val in row.items() if key not in ("strategy", "buy_hold")}
        for scope in ("strategy", "buy_hold"):
            point.update({f"{scope}_{key}": value for key, value in row[scope].items()})
        points.append(point)
    ledger.records(book / "daily.csv", points, ["day", "closed_trades", "cost_status"])
