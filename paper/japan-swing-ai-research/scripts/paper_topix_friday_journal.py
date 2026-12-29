"""Adapt the 1306 ledger to the existing journal snapshot and trade detail."""

from pathlib import Path
import sys


def show_yen(amount):
    return "未確定" if amount is None else f"{amount:,.0f}円"


def append_records(root, records, make_record, trade, holding):
    book = root / "output/paper-topix-friday"
    if not (book / "account.json").is_file():
        return None
    scripts = str(Path(__file__).resolve().parent)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    # The common runner initializes the established paper and market dependencies.
    from paper_no_rss import topix_friday as paper

    account = paper.read(book / "account.json")
    days = [(path.name, paper.read(path / "morning.json"), paper.read(path / "closing.json"))
            for path in sorted(book.glob("20??-??-??")) if path.name >= account["first_day"]]
    days = [(day, morning, close) for day, morning, close in days if morning or close]
    metrics = {row["day"]: row for row in paper.performance(book, [c for _, _, c in days if c])}
    if not days:
        records.append(make_record(
            account["registered_jst"][:10], paper.KEY, "登録済み・開始前", 0, 0, holdings=0,
            notice=f"運用開始 {account['first_day']}。初回シグナルなし、建玉なし。"
                   "買い持ちは開始日寄りの公式始値待ち。執行コスト 未計測。",
        ))
    previous_total = 0
    for day, morning, close in days:
        order = (morning or {}).get("order")
        trades = []
        if execution := (close or {}).get("execution"):
            buy = execution["side"] == "buy"
            cost = paper.cost_for(book, close)
            trades.append(trade(
                paper.CODE, execution["side"], execution["status"], execution["shares"],
                entry=execution["fill"] if buy else None, exit_price=execution["fill"] if not buy else None,
                pnl=execution["realized_yen"], reason=f"{execution['signal_date']} {execution['reason']}。"
                + ("執行コスト 未計測" if cost is None else f"実測費用 {show_yen(cost)}"), costs=cost,
            ))
        elif order:
            trades.append(trade(paper.CODE, order["side"], "寄り約定判定待ち", order["shares"],
                                reason=f"{order['signal_date']} {order['reason']}"))
        if close is None:
            records.append(make_record(
                day, paper.KEY, "朝確定済み", len(trades), holdings=morning["holdings"], trades=trades,
                notice=f"開始日 {account['first_day']}。当日分の買い持ち比較は日足締め後に表示。"
                       "執行コスト 未計測。",
            ))
            continue
        point = metrics[day]
        long, benchmark = point["strategy"], point["buy_hold"]
        notice = [f"開始日 {account['first_day']}。引けの判定 {close['decision']['reason']}。"]
        for label, item in (("金曜・6ATR", long), ("1306買い持ち", benchmark)):
            notice.append(
                f"{label}　分配金込み損益 {show_yen(item['total_pnl'])}、"
                f"最大DD {show_yen(item['max_drawdown'])}、引けの建玉時価 {show_yen(item['position_value'])}、"
                f"保有 {item['held_days'] if item['held_days'] is not None else '未確定'}日、"
                f"建玉なし {item['flat_days'] if item['flat_days'] is not None else '未確定'}日、"
                f"建玉100万円・1取引日あたり {show_yen(item['pnl_per_million_exposure_day'])}。"
            )
        cost_text = point["cost_status"]
        if point["measured_legs"]:
            cost_text += f" {show_yen(point['measured_cost_yen'])}（{point['measured_legs']}/{point['filled_legs']}約定）"
        capacity = close["capacity"]
        notice.append(f"決済 {point['closed_trades']}件。執行コスト {cost_text}。"
                      f"同日照合 {len(capacity['same_day'])}口座。{capacity['transferability']}。")
        if long["pending_distributions"] or benchmark["pending_distributions"]:
            notice.append("分配金の確定額待ち。")
        if close["close"] is None:
            notice.append("有効な終値なし。保有分は直近の観測値で評価。")
        pos = close["checkpoint"]["position"]
        positions = [holding(paper.CODE, pos["shares"], pos["shares"] * pos["entry"], pos["day"], pos["frozen"])] if pos else []
        total = long["total_pnl"]
        reference = close.get("reconstruction")
        if reference:
            notice.insert(0, reference["note"])
        row = make_record(
            day, paper.KEY, "事後補算（参考値）" if reference else "締め済み", close["order_count"],
            int(bool(close["execution"] and close["execution"]["fill"] is not None)),
            nav=paper.CAPITAL + total if total is not None else None, base=paper.CAPITAL,
            realized=close["realized_price_yen"], holdings=len(positions), trades=trades, positions=positions,
            benchmark=benchmark["total_pnl"], refreshed=close["filed"], notice=" ".join(notice),
        )
        row["daily"] = total - previous_total if total is not None and previous_total is not None else None
        row["comparison"] = point
        records.append(row)
        previous_total = total
    return dict(id=paper.KEY, group="その他スイング", stopped=None)
