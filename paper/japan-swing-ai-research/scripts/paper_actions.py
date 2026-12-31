"""Release-only safeguards for unadjusted, Japanese paper-ledger quantities.

No I/O at import. A day-end check is never an instruction to resize a
sealed morning order. Unsupported rights stop the affected settlement.
"""
from datetime import date
from fractions import Fraction
from math import isclose, isfinite


class Hold(ValueError):
    """Do not commit the new state until the action terms are reconciled."""


def _n(value):
    try:
        x = Fraction(str(value))
        if x <= 0 or not isfinite(float(x)):
            raise ValueError
        return x
    except (ZeroDivisionError, ValueError, OverflowError):
        raise Hold("価格・株数・係数・単元の欠損または不正") from None


def _lot(x):
    n = _n(x)
    if n.denominator != 1:
        raise Hold("単元は正の整数")
    return int(n)


def _day(value):
    if date.fromisoformat(str(value)).isoformat() != str(value):
        raise Hold("日付不整合")
    return str(value)


def _display(n):
    return int(n) if n.denominator == 1 else float(n)


def _terms(code, day, quote, previous_lot):
    """Only explicit split / consolidation / lot terms at their trading boundary."""
    day = _day(day)
    if quote.get("code", code) != code or not code:
        raise Hold("銘柄が不一致")
    if quote.get("hard") or quote.get("price_kind", "raw") != "raw":
        raise Hold("権利要確認または調整済み価格")
    factor = _n(quote.get("factor", 1))
    lot = _lot(quote.get("lot", previous_lot))
    kind = str(quote.get("exrt") or "")
    if kind not in ("", "1", "2") or quote.get("kind") not in (None, "split", "consolidation", "lot"):
        raise Hold("自動処理対象外の権利")
    if (factor == 1) != (kind == "") or (kind == "1" and factor >= 1) or (kind == "2" and factor <= 1):
        raise Hold("権利種類と調整係数が不整合")
    label = {"1": "split", "2": "consolidation", "": "lot"}[kind]
    if quote.get("kind", label) != label:
        raise Hold("企業行動種別の不一致")
    ratio = (1 / factor).limit_denominator(1_000_000)
    if abs(factor * ratio - 1) > Fraction(1, 10**9):
        raise Hold("価格係数と数量の不整合")
    if quote.get("ratio") is not None and ratio != _n(quote["ratio"]):
        raise Hold("独立した株数倍率と不一致")
    if kind == "1" and ratio.denominator != 1 and quote.get("verified_split") is not True:
        raise Hold("無償割当と非整数分割の区別を要確認")
    if factor == 1 and lot == previous_lot and not quote.get("lot_date"):
        return None
    for key in ("ex", "basis_date", "lot_date"):
        if quote.get(key) and _day(quote[key]) != day:
            raise Hold("取引基準または単元変更日が不一致")
    effective = quote.get("effective")
    if effective and _day(effective) < day and kind:
        raise Hold("効力発生日の逆転")
    return dict(id=f"{code}@{day}", code=code, date=day, kind=label, ratio=str(ratio),
                factor=str(1 / ratio), lot=lot, ex=day if kind else None,
                basis_date=day if kind else None, effective=effective,
                lot_date=quote.get("lot_date") or (day if lot != previous_lot else None))


def apply_position(p, day, q):
    """One incumbent lot, positive quantity and unsigned basis, even if short."""
    row = dict(p)
    code = p["code"]
    history = list(p.get("action_history", []))
    prior = next((x for x in history if x["date"] == day), None)
    lot = _lot(prior["old_lot"] if prior else p.get("lot", 100))
    event = _terms(code, day, q, lot)
    if prior is not None:
        if not event or any(prior.get(k) != v for k, v in event.items()):
            raise Hold("既処理の企業行動が訂正・削除。直前確定版から要確認")
        return row
    if not event:
        return row
    if history and history[-1]["date"] >= day:
        raise Hold("適用日の逆転")
    if p.get("entry_day") and _day(p["entry_day"]) >= day:
        raise Hold("権利落日以降の約定に適用不可")
    if p.get("factor", 1) != 1 or p.get("price_kind", "raw") != "raw":
        raise Hold("旧版の未移行係数または調整済み価格")
    if p.get("side", "buy") not in ("buy", "long", "short"):
        raise Hold("建玉の売買方向不明")
    ratio = Fraction(event["ratio"])
    before = _n(p["shares"])
    qty = before * ratio
    cost = _n(p["cost"])
    if p.get("entry_price") is not None and not isclose(float(_n(p["entry_price"]) * before),
                                                       float(cost), rel_tol=1e-9, abs_tol=1e-6):
        raise Hold("総原価と取得単価が不一致")
    sellable = int(qty // event["lot"]) * event["lot"]
    short = p.get("side") == "short"
    if short and (qty != sellable or (ratio.denominator != 1 and
                  not (event["kind"] == "consolidation" and q.get("credit_reorganization") is True))):
        raise Hold("信用の権利処理・返済条件が未確認")
    entry = float(cost / qty)
    mark = float(_n(p["mark"]) / ratio)
    event.update(before=_display(before), after=_display(qty), old_lot=lot)
    row.update(shares=_display(qty), lot=event["lot"], sellable=sellable,
               remainder=str(qty - sellable), entry_price=entry, mark=mark,
               action_history=history + [event])
    return row


def close_part(p, day, qty, price):
    """A confirmed partial sale or cover. No guessed cash flow for fractions."""
    n = _lot(qty)
    lot = _lot(p.get("lot", 100))
    size = _n(p["shares"])
    if (p.get("frozen") or n % lot or n > size or
            p.get("entry_day", day) > _day(day) or
            (p.get("action_history") and p["action_history"][-1]["date"] > day)):
        raise Hold("売却・返済数量、日付または権利処理が不正")
    value = n * _n(price)
    basis = _n(p["cost"]) * n / size
    short = p.get("side") == "short"
    trade = dict(code=p["code"], day=day, side="cover" if short else "sell", shares=n,
                 price=price, amount=float(value), cost=float(basis),
                 cash_delta=float(-value if short else value),
                 pnl=float(basis-value if short else value-basis),
                 action_history=list(p.get("action_history", [])))
    left = size-n
    if not left:
        return None, trade
    tradable = int(left // lot) * lot
    return dict(p, shares=_display(left), cost=float(_n(p["cost"])-basis),
                sellable=tradable, remainder=str(left-tradable)), trade


def order_after(order, day, q):
    """Retain reservations until a stale standing order is known cancelled."""
    row = dict(order)
    n = _lot(order["shares"])
    filled = _lot(order["filled"]) if order.get("filled") else 0
    if filled > n:
        raise Hold("約定数量が注文数量を超過")
    if n == filled:
        return row
    event = _terms(order["code"], day, q, _lot(order.get("lot", 100)))
    if event:
        row.update(status="pending_review", unfilled=n-filled, action=event)
    return row


def _active(q):
    return bool(q.get("hard") or q.get("exrt") or q.get("lot_date") or
                q.get("factor", 1) != 1 or "lot" in q or q.get("kind"))


def _update_pairs(original, day, state, ticket, quotes, topix):
    prior = {}
    pos = []
    adjusted = dict(quotes)
    for old in state["positions"]:
        code = old["code"]
        q = quotes.get(code, {})
        if old.get("factor", 1) != 1:
            raise Hold("旧版の適用済み株数を要確認")
        if _active(q) or old.get("action_history"):
            p = apply_position(old, day, q)
            adjusted[code] = dict(q, factor=1.)
            if p.get("action_history"):
                prior[code] = p
                if p["sellable"] != p["shares"]:
                    p = dict(p, frozen=True)
        else:
            p = old
        pos.append(p)
    stale = {}
    for o in ticket["orders"]:
        c = o["code"]
        q = quotes.get(c, {})
        if _active(q):
            try:
                stale[c] = order_after(o, day, q)
            except Hold:
                stale[c] = dict(o, status="pending_review", unfilled=o["shares"])
            if stale[c].get("status") == "pending_review":
                adjusted[c] = dict(q, open=None)
            else:
                stale.pop(c)
    result = original(day, dict(state, positions=pos), ticket, adjusted, topix)
    checkpoint, metrics, fills, trades = result
    for row in fills:
        c = row["code"]
        if row["side"] == "sell" and c in prior:
            row["action_history"] = prior[c]["action_history"]
        if row["side"] == "buy" and c in stale:
            row.update(reason="stale_pre_action_order", filled=0, unfilled=stale[c]["unfilled"])
    for row in trades:
        p = prior.get(row["code"])
        if p:
            left, trade = close_part(p, day, row["shares"], row["market_open_yen"])
            if left or not isclose(row["pnl"], trade["pnl"], rel_tol=1e-9, abs_tol=1e-6):
                raise Hold("決済株数・損益が不一致")
            row["action_history"] = trade["action_history"]
    return result


def install_pairs(module):
    """Use the immutable original ranking, validation and day-close functions."""
    if getattr(module, "_action_adapter", False):
        return
    original = module.close_account
    source = module.quote_day

    def quote_day(day, codes):
        quotes, index = source(day, codes)
        changed = list(quotes)  # ExRT=1/2 with an unchanged factor must not look ordinary.
        if changed:
            from research_workspace import temporary_duckdb
            path = module.DATA / "clean/prices" / (day[:7]+".parquet")
            with temporary_duckdb(threads=1) as db:
                rows = db.execute("select Code, ExRT, AdjFactor from read_parquet(?) "
                                  "where Date=? and Code in (select unnest(?))",
                                  [str(path), day, changed]).fetchall()
            if len(rows) != len(changed) or set(changed) != {c for c,k,f in rows}:
                raise Hold("権利確認行が不足・重複")
            for code, kind, factor in rows:
                quotes[code].update(exrt=kind, factor=factor)
        return quotes, index

    def close_account(day, state, ticket, quotes, topix):
        return _update_pairs(original, day, state, ticket, quotes, topix)

    if hasattr(module,"plan"):
        original_plan=module.plan
        def guarded(day,calendar,**kwargs):
            ticket=original_plan(day,calendar,**kwargs)
            if kwargs.get("overnight") and ticket["status"]=="sealed":
                from paper_conditions import guard
                for account in ticket["accounts"].values():
                    guard(account,ticket["decision"],day)
            return ticket
        module.plan=guarded
    module.quote_day = quote_day
    module.close_account = close_account
    module._action_adapter = True


def adapt_qty(p, day, q):
    """Alpha, low PBR and Taiwanese sales books carry qty/cost/mark."""
    if not _active(q) and not p.get("action_history"):
        return p
    source = dict(p, shares=p["qty"], entry_day=p.get("entry_day") or p.get("entry"))
    new = apply_position(source, day, q)
    if new.get("sellable", new["shares"]) != new["shares"]:
        raise Hold("単元未満分を含む全量決済は要確認")
    updates = {k: new[k] for k in ("mark", "lot", "action_history") if k in new}
    if "entry_price" in p:
        updates["entry_price"] = new["entry_price"]
    return dict(p, qty=new["shares"], **updates)


def verify_adjusted(code, day, quantity, q, lot=100, *, theoretical=False):
    """Guard an existing native transform. Do not apply it a second time."""
    if not _active(q):
        return quantity
    event = _terms(code, day, q, _lot(lot))
    if event is None:
        return quantity
    qty = _n(quantity) * Fraction(event["ratio"])
    if not theoretical and qty % event["lot"]:
        raise Hold("自動決済できない単元未満の残高")
    return _display(qty)


def verify_market(m, index, state):
    day = m.days[index]
    for code, pos in state["held"].items():
        j = m.j[code]
        if not m.listed[index, j]:
            continue  # existing delisting claims stay on their own path
        lot = m.lot(day, code)
        previous_lot = m.lot(m.days[index-1], code)
        q = dict(factor=m.factor[index, j], exrt=int(m.rights[index, j]) or None)
        if lot != previous_lot:
            q.update(lot=lot, lot_date=day)
        verify_adjusted(code, day, pos["q"], q, previous_lot)


def verify_clearings(raw, before, day, quotes):
    """Check adjustments already performed by the native swing engine before commit."""
    previous = {str(p["id"]):p for p in before.get("positions", ())}
    exits = raw["trades"]
    owners = raw["checkpoint"]["positions"]
    for order in raw.get("orders", ()):
        q = quotes.get(order["code"])
        if q and _active(q) and order.get("side") == "buy" and order.get("state") == "filled":
            raise Hold("権利落前の注文が当日成立")
    for uid, p in previous.items():
        code = p["code"]
        q = quotes.get(code)
        if not q or not _active(q):
            continue
        source = dict(p, entry_day=p["entry_date"])
        converted = apply_position(source, day, q)
        cols = ([r for r in exits if str(r["position_id"]) == uid] +
                [r for r in owners if str(r["id"]) == uid])
        if (not cols or any(r["code"] != code for r in cols) or
                not isclose(sum(r["shares"] for r in cols), converted["shares"], abs_tol=1e-7) or
                not isclose(sum(r["cost"] for r in cols), p["cost"], abs_tol=1e-6)):
            raise Hold("既存決済の変更後数量・原価が不一致")
        for r in cols:
            if not isclose(r["shares"]*converted["entry_price"], r["cost"], abs_tol=1e-5):
                raise Hold("部分決済原価が不一致")
            r.update(entry_price=converted["entry_price"], action_history=converted["action_history"])


def swing_check(raw, before, day, clean):
    codes = sorted({p["code"] for p in before.get("positions", ())} |
                   {p["code"] for p in raw.get("orders", ())})
    if not codes:
        return
    from research_workspace import temporary_duckdb
    with temporary_duckdb(threads=1) as db:
        file = clean/"prices"/(day[:7]+".parquet")
        rows = db.execute("select Code, ExRT, AdjFactor from read_parquet(?) "
                          "where Date=? and Code in (select unnest(?))",
                          [str(file), day, codes]).fetchall()
    quotes = {c:dict(factor=f, exrt=k) for c,k,f in rows}
    if len(quotes) != len(rows):
        raise Hold("価格行が重複")
    verify_clearings(raw, before, day, quotes)


def install_intraday(module):
    """JG04 has no overnight positions. Verify cancellation after a rights break."""
    if getattr(module, "_action_review", False):
        return
    native = module.settle_holdout

    def checked(market, t, orders):
        results = native(market, t, orders)
        for instruction, fill in zip(orders, results, strict=True):
            q = market.b[t, instruction["j"]]
            if (q["r"] or q["f"] != 1) and fill["filled"]:
                raise Hold("権利落前の日中注文が当日成立")
        return results
    module.settle_holdout = checked
    module._action_review = True
