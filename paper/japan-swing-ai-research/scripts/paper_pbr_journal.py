"""低PBR増配口座の注文・約定を既存日誌の形式に変換する。"""
from scripts.paper_pbr_action import NAME, CAPITAL, REGISTER, read


def append_pbr(root, records, plans, make_record, trade, holding):
    book = root/"output/paper-pbr-action"
    records.append(make_record(REGISTER,NAME,"登録済み・開始前",0,0,nav=CAPITAL,base=CAPITAL,
                               holdings=0,notice="初回対象12月14日。初期現金1,500万円。初回評価は2027年12月以降。"))
    by_day = {p["date"]:p for p in plans}
    for path in sorted(book.glob("20??-??-??/plan.json")):
        p = read(path)
        group = by_day.get(p["day"])
        if group is None:
            group = dict(date=p["day"],as_of=p["decision"],accounts=[])
            plans.append(group)
            by_day[p["day"]] = group
        rows = [dict(code=e["code"],company=e.get("company",""),side=side,timing=when,
                     shares=e["qty"],strategy=NAME)
                for key,side,when in [("orders","buy","寄り付き"),("sells","sell","大引け")]
                for e in p[key]]
        group["accounts"].append(dict(account=NAME,rows=rows,prepared_jst=p["sealed_at"],
                                      note=f"前夜確定。見送り {len(p['skipped'])} 件。"))
    from scripts.paper_journal_results import realized_on_sales
    for path in sorted(book.glob("20??-??-??/closing.json")):
        s = read(path)
        trades = []
        for f in s["fills"]:
            sell = f["side"]=="sell"
            trades.append(trade(f["code"],f["side"],"日足理論約定",shares=f["qty"],entry=f["entry_price"],
                                exit_price=f["price"] if sell else None,pnl=f.get("pnl"),strategy=NAME))
        for f in s["skipped"]:
            reason = f"{f['reason']}。開示 {f['stamp']}、現金 {f['cash']:,.0f} 円"
            if "available" in f:
                reason += f"、予約後余力 {f['available']:,.0f} 円"
            trades.append(trade(f["code"],"buy","見送り",shares=f.get("qty"),reason=reason,strategy=NAME))
        positions = [holding(p["code"],p["qty"],p["cost"],p["entry_day"],p.get("status")=="権利確認中")
                     for p in s["positions"]]
        note = "自己注文による価格への影響は未確認。"
        if not s["planned"]:
            note += "前夜計画なし。新規買付なし。"
        for pos in s["positions"]:
            if pos.get("status") in ("権利確認中","満期終値待ち"):
                note += f" {pos['code']} {pos['status']}。"
        row = make_record(s["day"],NAME,"締め済み",len(trades),len(s["fills"]),nav=s["nav"],base=CAPITAL,
                          realized=realized_on_sales(s["fills"]),holdings=len(positions),positions=positions,trades=trades,notice=note)
        row["daily"] = s["nav"]-s["previous_nav"]
        records.append(row)
    plans.sort(key=lambda p:p["date"])
    return [dict(id=NAME,group="その他スイング",stopped=None)]
