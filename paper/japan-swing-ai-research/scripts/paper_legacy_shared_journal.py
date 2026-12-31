"""Add the legacy shared ledger without rewriting the other strategies' projections."""
from .paper_rotation_journal import amount, candidate_rows, master_code, plan_order, read


def append_shared(root, records, plans, make_record, trade, holding):
    book = root / "output/paper-legacy-shared"
    if not (book / "account.json").exists():
        return []
    cfg = read(book / "account.json")
    name, capital = cfg["id"], cfg["initial_cash"]
    guide = (f'{cfg["first_day"]}開始、独立した現金500万円・建玉0。' + cfg["description"]
             + " P05＋P10共用と同期間で比較。保存検証は2018-04-02〜2026-11-26、"
               "利益758.1万円、Sharpe 1.26、最大DD −10.67%。")
    registered = make_record(cfg["registered"][:10], name, "登録済み・運用開始前", 0, 0, nav=capital,
                             base=capital, realized=0, holdings=0, refreshed=cfg["registered"], notice=guide)
    registered["daily"] = None
    records.append(registered)
    prev_realized = 0
    for folder in sorted(book.glob("20??-??-??")):
        day = folder.name
        plan_path, close_path = folder / "plan.json", folder / "closing.json"
        if plan_path.is_file():
            saved = read(plan_path)
            acct = saved["account"]
            target = next((p for p in plans if p["date"] == day), None)
            if target is None:
                target = dict(date=day, as_of=saved["decision"], accounts=[])
                plans.append(target)
            rows = [plan_order(o, "buy", "JG04寄り・朝確認条件付き") for o in acct["open_orders"]]
            rows.extend(plan_order(o, "sell", "P10寄り決済予定") for o in acct["sell_orders"])
            rows.extend(candidate_rows(acct))
            rows.extend(plan_order(o, "buy", "P10引け・条件付き参考数量") for o in acct["conditional_close_orders"])
            reserve = sum(o["amount"] for o in acct["conditional_close_orders"])
            morning_count = (f'{len(acct["open_orders"])}件' if saved["jg"]["status"] == "fixed" else "未確定")
            note = (guide + " " + saved["jg"]["note"] + " " + acct["note"]
                    + f' 寄り買付予定{morning_count}。P10引け候補{len(acct["close_candidates"])}件、'
                      f'条件付き試算{len(acct["conditional_close_orders"])}件・{amount(reserve)}。'
                      "前夜に確定した引け注文は0件。実測執行コスト未計測。")
            if saved["decision"]>="2027-01-04" and (folder/"morning.json").is_file():
                seal=read(folder/"morning.json")
                if seal["jg"]["status"]=="confirmed" and seal["filed"][:10]==saved["decision"] and saved["jg"]["status"]=="fixed":
                    for row in rows[:len(acct["open_orders"])]:
                        row.update(timing="JG04寄り・前夜確定",status="確定")
                    note=note.replace("既存の朝確認後","前夜の確認後")
                    note+=" JG04照合済み "+seal["filed"]
            audit_path = folder / "auction-price-audit.json"
            if audit_path.is_file():
                audit = read(audit_path)
                off_tick = sum(s["off_tick_open"] for s in audit["summary"].values())
                total = sum(s["open_orders"] for s in audit["summary"].values())
                note += (f" {day}の呼値照合は7口座の寄り予定{total}件中{off_tick}件で研究上限が呼値外。"
                         "台帳は研究値を保持し、参考株数は実株の単元で表示します。")
            target["accounts"].append(dict(account=name, rows=rows, prepared_jst=saved["filed"], note=note))
        elif not close_path.is_file():
            continue
        if not close_path.is_file():
            pending = make_record(day, name, "事前計画保存・締め待ち", None, None, base=capital,
                                  refreshed=saved["filed"], notice=note)
            pending["daily"] = None
            records.append(pending)
            continue
        close = read(close_path)
        state = close["account"]
        comparison = next((r for r in records if r["day"] == day and r["account"] == "P05_P10_C_original"
                           and r.get("daily") is not None), {})
        other = comparison.get("nav")
        notice = (guide + " 締め済み価格損益 " + amount(state["nav"] - capital)
                  + "、累積実現 " + amount(state["realized"]) + "、含み " + amount(state["unrealized"])
                  + "、現金 " + amount(state["cash"]) + "、受渡待ち " + amount(state["unsettled"])
                  + "、P05＋P10共用との同期間損益差 " + amount(state["nav"] - other if other is not None else None)
                  + "。日足による再現。執行コスト未計測。")
        if reconstruction := close.get("reconstruction"):
            notice = reconstruction["note"] + " " + notice
        for key, title, scale, unit in (("max_drawdown","最大DD",100,"%"), ("sharpe","Sharpe",1,""),
                                       ("matched_topix","同額・同時刻TOPIX損益",1,"円"), ("utilization","資金稼働率",100,"%")):
            value = state.get(key)
            notice += f" {title} " + amount(None if value is None else value * scale, unit) + "。"
        trades = [trade(master_code(o), "buy", "引け・朝の成立後に確定（日足再現）", shares=o["shares"],
                        reason="指値 "+amount(o["limit"]), strategy="P10", company=o.get("company",""))
                  for o in state["confirmed_close_orders"]]
        for o in state["trades"]:
            filled = o["status"] == "filled"
            trades.append(trade(master_code(o), o["side"], "日足理論約定" if filled else o["status"],
                                shares=o.get("shares"), entry=o.get("price") if o["side"]=="buy" else None,
                                exit_price=o.get("price") if o["side"]=="sell" else None, pnl=o.get("pnl"),
                                reason=o["status"], strategy=o.get("strategy",""), company=o.get("company","")))
        positions = [holding(master_code(o), o["shares"], o["cost"], o["entry"], False) for o in state["positions"]]
        orders = [o for o in state["trades"] if o["side"] in ("buy","sell")]
        row = make_record(day, name, "事後補算（参考値）" if reconstruction else "締め済み", len(orders), sum(o["status"]=="filled" for o in orders),
                          nav=state["nav"], base=capital, realized=state["realized"]-prev_realized,
                          holdings=len(positions), positions=positions, trades=trades, refreshed=close["filed"],
                          benchmark=state.get("matched_topix"), notice=notice)
        row["daily"] = state["nav"] - close["previous"]
        records.append(row)
        prev_realized = state["realized"]
    plans.sort(key=lambda p: p["date"])
    return [dict(id=name, group="共用口座比較", stopped=None, description=guide)]
