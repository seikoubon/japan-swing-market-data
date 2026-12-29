"""The two paper accounts' order instructions as published in the private journal."""
from contextlib import closing
import gzip
import json
import sqlite3


ACCOUNTS = ("決算前買い", "通常モメンタム")


def order_rows(model, day):
    rows = {name: [] for name in ACCOUNTS}
    for pair in model["reservations"]:
        legs = pair["legs"]
        if any(leg["shares"] < 100 for leg in legs):
            continue
        for side, account in enumerate(ACCOUNTS):
            leg = legs[side]
            timing = (f"寄り・上限{leg['limit']:,}円・比較銘柄{legs[1-side]['code']}と同額換算"
                      f"・予定決済{leg['due']}")
            rows[account].append(dict(code=leg["code"], company="", side="buy", timing=timing,
                                      shares=leg["shares"], strategy=""))
    for pair in model["state"]["open"]:
        for account, leg in zip(ACCOUNTS, pair["legs"]):
            if not leg["closed"] and not leg.get("blocked") and leg["due"] <= day:
                phase = "引け" if leg["phase"] == "close" else "寄り"
                rows[account].append(dict(code=leg["code"], company="", side="sell",
                                          timing="予定決済・" + phase, shares=leg["units"], strategy=""))
    return rows


def plan_groups(model, day, stamp, previous=None):
    accounts = {}
    for account, rows in order_rows(model, day).items():
        old = (previous or {}).get("accounts", {}).get(account)
        if old and old["rows"] == rows:
            continue
        note = "前夜の売買予定"
        if stamp[:10] == day:
            note = "朝の訂正（前夜の予定から変更）" if old else "朝に作成（前夜の予定なし）"
        accounts[account] = dict(account=account, rows=rows, prepared_jst=stamp, note=note)
    return dict(as_of=model["previous_session"], accounts=accounts)


def apply_journal_plans(root, plans):
    database = root / "paper_runtime/earnings-max-paper-20261123/live/journal.sqlite3"
    if not database.is_file():
        return
    by_day = {plan["date"]: plan for plan in plans}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = db.execute("SELECT day,payload FROM events WHERE kind IN ('plan_preview','plan_revision') "
                            "ORDER BY day,kind")
        for day, payload in events:
            view = json.loads(gzip.decompress(payload))
            if day not in by_day:
                by_day[day] = dict(date=day, as_of=view["as_of"], accounts=[])
                plans.append(by_day[day])
            groups = by_day[day]["accounts"]
            groups[:] = [g for g in groups if g["account"] not in view["accounts"]]
            groups.extend(view["accounts"].values())
    plans.sort(key=lambda plan: plan["date"])
