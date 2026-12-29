"""Project one existing paper ledger into the private diary."""
import json
from scripts.paper_taiwan import CAPITAL, FILE, NAME, REFERENCE, empty_book


def evidence(snap):
    notes = []
    for attempt in snap["attempts"]:
        missing = attempt["official_missing"]
        if missing:
            notes.append(f"{attempt['day']} {attempt['hour']:02}時 公式未取得 " + " ".join(missing))
    recovered = {c for a in snap["attempts"] for c in a["official_missing"]}
    if snap.get("complete"):
        notes.append("全社取得 " + snap["completed"])
    for c in sorted(recovered):
        row = snap["values"].get(c)
        if row:
            notes.append(f"{c} {row['source']} {row['received']}入手")
            if row.get("listed"):
                notes.append(f"{c} FinMind掲載日 {row['listed']}")
    if recovered:
        notes.append("未取得と公表遅延は区別。実公表日は未確認。")
    return "。".join(notes)


def append_taiwan(root, records, plans, make_record, trade, holding):
    from scripts.paper_journal_results import realized_on_sales
    path = root/FILE
    book = json.loads(path.read_bytes()) if path.exists() else empty_book()
    # Show the registration on the last business day's page without adding a weekend.
    records.append(make_record("2026-12-11",NAME,"登録済み・開始前",0,0,nav=CAPITAL,base=CAPITAL,
        holdings=0,notice="12月12日登録。初期現金500万円。2026年12月売上から開始。初回買付予定は2027年1月12日。"))
    by_day = {p["date"]:p for p in plans}

    def add(day, decision, rows, stamp, note):
        if day not in by_day:
            by_day[day] = dict(date=day,as_of=decision,accounts=[])
            plans.append(by_day[day])
        existing = next((a for a in by_day[day]["accounts"] if a["account"] == NAME),None)
        if existing:
            existing["rows"].extend(rows)
            existing["note"] += " " + note
        else:
            by_day[day]["accounts"].append(dict(account=NAME,rows=rows,prepared_jst=stamp,note=note))

    snapshots = book["snapshots"]
    for month, item in book["pending"].items():
        snap = snapshots[month]
        add(item["entry"], item["decision"], [], "", "35社未完・順位未作成。"+evidence(snap))
    for day, plan in sorted(book["plans"].items()):
        snap = snapshots[plan["month"]]
        label = REFERENCE if plan["reference"] else "事前確定"
        rows = [dict(code=x["code"],company="",side="buy",timing="寄り付き",shares=x["qty"],
                     strategy=NAME) for x in plan["orders"]]
        sectors = "、".join(r["sector"] for r in plan["ranking"][:4])
        add(day,plan["decision"],rows,plan["sealed_at"],
            f"{label}。{plan['month']}売上。{sectors}。決済予定 {plan['exit']}。"+evidence(snap))
    for day, s in sorted(book["days"].items()):
        plan = book["plans"].get(day)
        notes = [REFERENCE if s["reference"] else "事前確定"] if s["fills"] or plan else []
        if plan:
            notes.append(evidence(snapshots[plan["month"]]))
        trades = []
        for fill in s["fills"]:
            sell = fill["side"] == "sell"
            trades.append(trade(fill["code"],fill["side"],"日足理論約定",shares=fill["qty"],
                entry=fill["cost"]/fill["qty"],exit_price=fill["price"] if sell else None,
                pnl=fill.get("pnl"),strategy=NAME,topix=fill.get("index_pnl") if sell else None))
        for x in s["skipped"]:
            trades.append(trade(x["code"],"buy","不成立",shares=x["qty"],reason=x["reason"],strategy=NAME))
        held = [holding(p["code"],p["qty"],p["cost"],p["entry"]) for p in s["positions"]]
        if any(p["waiting"] for p in s["positions"]):
            notes.append("満期引け待ち")
        notes.append(f"現金 {s['cash']:,.0f}円。同額TOPIX累計 {s['benchmark']:+,.0f}円。執行費用未計測。")
        row = make_record(day,NAME,REFERENCE if s["reference"] else "締め済み",len(trades),len(s["fills"]),
                          nav=s["nav"],base=CAPITAL,realized=realized_on_sales(s["fills"]),holdings=len(held),positions=held,
                          trades=trades,benchmark=s["benchmark"],notice=" ".join(filter(None,notes)))
        row["daily"] = s["daily"]
        records.append(row)
    for day, plan_group in by_day.items():
        prev = book["days"].get(plan_group["as_of"])
        if prev:
            sales = [dict(code=p["code"],company="",side="sell",timing="大引け",shares=p["qty"],
                          strategy=NAME) for p in prev["positions"] if p["due"] <= day]
            if sales:
                add(day,plan_group["as_of"],sales,"","10営業日目の引け、欠測時は次の引け。")
    plans.sort(key=lambda x:x["date"])
    return [dict(id=NAME,group="その他スイング",stopped=None)]
