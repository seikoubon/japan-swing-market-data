"""Read immutable paper-rotation plans and closes for both existing journal views."""
import json
from collections import defaultdict


GROUP = "同日入れ替え・現物500万円"
LEGACY_SHARED = ("旧P10＋JG04の共用比較は2018-04-02〜2026-11-26の保存検証で"
                 "利益758.1万円、最大DD −10.67%、Sharpe 1.26。同時期のペーパー台帳は未確認。")
CLOSE_NOTE = ("引け注文は朝の売却・寄り買付の成立、現金と保有枠を照合して決まります。"
              "現行の約定判定は引け後の日足による再現。板寄せ時刻、売却確認時刻、発注締切への到達は未確認。")


def read(path):
    return json.loads(path.read_bytes())


def amount(value, unit="円"):
    if value is None:
        return "未確認"
    return f"{value:,.4f}".rstrip("0").rstrip(".") + unit


def code4(row):
    code = str(row["code"])
    return code[:4] if len(code) == 5 and code.endswith("0") else code


def master_code(row):
    code = str(row["code"])
    return code + "0" if len(code) == 4 else code


def plan_order(row, side, kind):
    timing = [kind]
    if row.get("strategy"):
        timing.append(row["strategy"])
    if row.get("rank") is not None:
        timing.append(f'{row["rank"]}位')
    if row.get("limit") is not None:
        timing.append("指値 " + amount(row["limit"]))
    if row.get("amount") is not None:
        timing.append("予定額 " + amount(row["amount"]))
    return dict(code=master_code(row), company=row.get("company", ""), side=side,
                timing="・".join(timing), shares=row.get("shares"), strategy=row.get("strategy", ""))


def candidate_rows(plan):
    # Lists can contain hundreds of names. Keep every rank, compact enough for the shared Space.
    sessions = defaultdict(list)
    close_keys = {(row["strategy"], code4(row)) for row in plan["close_candidates"]}
    for row in plan["candidates"]:
        code = code4(row)
        portion = "引け事前候補" if (row["strategy"], code) in close_keys else "買付候補"
        rank = row["rank"]
        sessions[(row["strategy"], portion)].append((rank, row.get("member_rank", rank), code))
    for (strategy, label), ranks in sessions.items():
        for start in range(0, len(ranks), 18):
            chunk = ranks[start:start + 18]
            pairs = "　".join(f"{rank}位 {code}" if member_rank == rank
                             else f"{rank}位（戦略内{member_rank}位）{code}"
                             for rank, member_rank, code in chunk)
            yield dict(code="", company=strategy, side=label, timing=pairs,
                       shares=None, strategy="", rotation_candidates=True)


def group_plan(name, plan, filed):
    rows = [plan_order(row, "buy", "寄り買付予定") for row in plan["open_orders"]]
    rows += [plan_order(row, "sell", "引け売却予定" if row.get("session") == "close" else "寄り売却予定")
             for row in plan["sell_orders"]]
    rows.extend(candidate_rows(plan))
    total = sum(row["amount"] for row in plan["open_orders"])
    summary = (f'買付候補 {len(plan["candidates"])} 件、寄り買付予定 {len(plan["open_orders"])} 件・{amount(total)}、'
               f'引け事前候補 {len(plan["close_candidates"])} 件、売却予定 {len(plan["sell_orders"])} 件。')
    note = " ".join(filter(None, [summary, plan.get("note"), CLOSE_NOTE]))
    return dict(account=name, rows=rows, prepared_jst=filed, note=note)


def close_notice(state, metrics):
    pairs = [
        ("累積価格損益", metrics.get("cumulative_pnl"), "円"), ("現金", state.get("cash"), "円"),
        ("朝の約定後の現金", state.get("cash_after_open", state.get("opening_cash")), "円"),
        ("朝の約定後の空き枠", state.get("free_slots_after_open", state.get("opening_free_slots")), "枠"),
        ("累積実現損益", state.get("realized"), "円"),
        ("含み損益", state.get("unrealized"), "円"), ("建玉100万円・1日当たりの利益", metrics.get("profit_per_million_day"), "円"),
        ("日中建玉", metrics.get("intraday_exposure"), "円"), ("夜間建玉", metrics.get("overnight_exposure"), "円"),
        ("同額・同時刻のTOPIX損益", metrics.get("matched_topix"), "円"), ("TOPIX超過利益", metrics.get("topix_excess"), "円"),
        ("枠不足", metrics.get("slot_skips"), "件"), ("資金不足", metrics.get("cash_skips"), "件"),
        ("売却資金再利用", metrics.get("reused_cash"), "円"),
        (f"同日の対照{metrics.get('added_vs', 'A')}になかった買付", metrics.get("added_trades"), "件"),
        ("約定不能・未約定", metrics.get("unfilled"), "件"),
    ]
    text = [f"{label} {amount(value, unit)}" for label, value, unit in pairs]
    for label, key in (("最大ドローダウン", "max_drawdown"), ("資金稼働率", "utilization")):
        value = metrics.get(key)
        text.append(f"{label} " + (f"{100 * value:.2f}%" if value is not None else "未確認"))
    correlations = metrics.get("correlations", {})
    observed = [f"{other} {rho:.3f}" for other, rho in correlations.items() if rho is not None]
    text.append("日次収益相関 " + ("、".join(observed) if observed else "算出可能な観測なし"))
    cost = metrics.get("measured_cost")
    text.append("実測執行コスト " + ("未計測" if cost is None else amount(cost)))
    return "。".join(text) + "。"


def closing_record(day, name, state, previous_nav, previous_realized, capital, filed, make_record, trade, holding):
    positions = [holding(master_code(p), p["shares"] / p.get("basis", 1), p["cost"], p.get("entry") or p["entry_day"],
                         p.get("restricted") or p.get("frozen", False))
                 for p in state["positions"]]
    trades = []
    for order in state.get("confirmed_close_orders", state.get("close_orders", [])):
        trades.append(trade(master_code(order), "buy", "引け条件付注文・日足で再現", order.get("shares"),
                            reason=plan_order(order, "buy", "朝の約定後に確定")["timing"], strategy=order.get("strategy", ""),
                            company=order.get("company", "")))
    fills = 0
    auction_orders = 0
    for row in state["trades"]:
        if row["side"] == "claim":
            trades.append(trade(master_code(row), "権利処理", "台帳計上", shares=row.get("shares"), pnl=row.get("pnl"),
                                reason=row["status"], company=row.get("company", "")))
            continue
        auction_orders += 1
        filled = row["status"] == "filled"
        fills += int(filled)
        trades.append(trade(master_code(row), row["side"], "日足理論約定" if filled else "未成立",
                            shares=row.get("shares"), entry=row.get("price") if filled and row["side"] == "buy" else None,
                            exit_price=row.get("price") if filled and row["side"] == "sell" else None,
                            pnl=row.get("pnl") if filled else None, reason=row.get("reason") or row["status"],
                            strategy="・".join(filter(None, [row.get("strategy"), "引け" if row.get("session") == "close" else "寄り"])),
                            company=row.get("company", ""), topix=row.get("topix"), costs=row.get("measured_cost")))
    metrics = state["metrics"]
    record = make_record(day, name, "締め済み", auction_orders, fills,
                         nav=state["nav"], realized=state["realized"] - previous_realized, base=capital,
                         holdings=len(positions), positions=positions, trades=trades,
                         benchmark=metrics.get("matched_topix"), refreshed=filed,
                         notice=close_notice(state, metrics) + CLOSE_NOTE)
    record["daily"] = state["nav"] - previous_nav
    return record


def comparisons(rows, members, first_day):
    aliases = {"P05": "P05_ibs_market10", "P10": "P10_night_cash_overnight"}
    by_day = {(row["day"], row["account"]): row for row in rows if row.get("daily") is not None and row["day"] >= first_day}
    for (day, account), row in by_day.items():
        if account not in members:
            continue
        labels = []
        for reference in members[account]["comparisons"]:
            other = aliases.get(reference, reference)
            target = by_day.get((day, other))
            anchor = by_day.get((first_day, other))
            if target and anchor and target.get("nav") is not None and anchor.get("nav") is not None:
                change = target["nav"] - (anchor["nav"] - anchor["daily"])
                labels.append(f"{reference} 同期間損益 {amount(change)}、当日損益 {amount(target['daily'])}")
            elif "JG04" not in reference:
                labels.append(f"{reference} 同期間損益 未確認")
        if labels:
            row["notice"] += " 比較口座の記録　" + " ／ ".join(labels) + "。"


def append_rotation(root, records, plans, make_record, trade, holding):
    book = root / "output/paper-rotation"
    if not (book / "accounts.json").is_file():
        return []
    cfg = read(book / "accounts.json")
    members, capital, start = cfg["accounts"], cfg["capital_each"], cfg["first_day"]
    accounts = []
    guides = {}
    previous_realized = dict.fromkeys(members, 0)
    for name, spec in members.items():
        compare = "・".join(spec["comparisons"])
        info = f'{spec["name"]}。{spec["description"]} 運用開始 {start}、初期現金 {amount(capital)}、初期建玉0。比較先 {compare}。'
        if name == "P05_P10_C_original":
            info += LEGACY_SHARED
        guides[name] = info
        accounts.append(dict(id=name, group=GROUP, stopped=None, description=info, comparisons=spec["comparisons"]))
        registration = make_record(cfg["registered"][:10], name, "登録済み・運用開始前", 0, 0,
                                   nav=capital, realized=0, base=capital, holdings=0, refreshed=cfg["registered"],
                                   notice=info + " 実測執行コスト未計測。")
        registration["daily"] = None
        records.append(registration)
    dated = {entry["date"]: entry for entry in plans}
    for folder in sorted(book.glob("20??-??-??")):
        day = folder.name
        closed = read(folder / "closing.json") if (folder / "closing.json").is_file() else None
        if (folder / "plan.json").is_file():
            saved = read(folder / "plan.json")
            if day not in dated:
                dated[day] = dict(date=day, as_of=saved["decision"], accounts=[])
                plans.append(dated[day])
            for name, plan in saved["accounts"].items():
                group = group_plan(name, plan, saved["filed"])
                group["note"] = guides[name] + " " + group["note"]
                dated[day]["accounts"].append(group)
                if not closed:
                    pending = make_record(day, name, "前夜計画確定・当日締め待ち", None, None, base=capital,
                                          refreshed=saved["filed"], notice=group["note"])
                    pending["daily"] = None
                    records.append(pending)
        if closed:
            for name, state in closed["accounts"].items():
                row = closing_record(day, name, state, closed["previous"][name], previous_realized[name],
                                     capital, closed["filed"], make_record, trade, holding)
                row["notice"] = guides[name] + " " + row["notice"]
                if reconstruction := closed.get("reconstruction"):
                    row["status"] = "事後補算（参考値）"
                    row["notice"] = reconstruction["note"] + " " + row["notice"]
                previous_realized[name] = state["realized"]
                records.append(row)
    comparisons(records, members, start)
    plans.sort(key=lambda item: item["date"])
    return accounts
