"""Read saved evening drafts and project the following session without writing the ledgers."""
from datetime import date, datetime, timedelta, timezone
import json
import sys

JST = timezone(timedelta(hours=9))
EARNINGS_ACCOUNTS = ("決算前買い", "通常モメンタム")
PREPARED = {"ready", "calculated", "reused"}


START="2027-01-04"


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def stored_time(path):
    return datetime.fromtimestamp(path.stat().st_mtime, JST).isoformat(timespec="seconds")


def evening_stamp(target, stamp):
    return stamp if isinstance(stamp, str) and stamp[:10] < target else None


def draft(path):
    from paper_drafts import load_draft

    raw = read(path)
    if not raw or not raw.get("key"):
        return None
    return load_draft(path, raw["key"])


def item(source, side, timing):
    return {
        "code": str(source["code"]), "company": source.get("company_name", ""),
        "side": side, "timing": timing, "shares": source.get("shares"), "strategy": source.get("strategy", ""),
    }


def group(account, rows, prepared_at, note=""):
    return {"account": account, "rows": rows, "prepared_jst": prepared_at, "note": note}


def planned_swing_exits(state, target, days, hold, early=()):
    rows = []
    for p in state.get("positions", []):
        if p.get("restricted") or p.get("shares", 0) < 100:
            continue
        amount = {**p, "shares": int(p["shares"]) // 100 * 100}
        if p["id"] in early:
            rows.append(item(amount, "sell", "早期決済・寄り"))
        elif p["entry_date"] in days and target in days and days.index(target) - days.index(p["entry_date"]) + 1 >= hold:
            rows.append(item(amount, "sell", "予定決済・引け"))
    return rows


def calendar(clean):
    from paper_inputs import JPX_2027, extended
    from research_workspace import temporary_duckdb

    files = [str(p) for p in sorted((clean / "calendar").glob("*.parquet")) if p.stem >= "2025-01"]
    if not files:
        return []
    with temporary_duckdb(threads=2, memory_limit="128MB") as db:
        rows = db.execute(
            "SELECT DISTINCT Date::VARCHAR FROM read_parquet(?) WHERE CAST(HolDiv AS VARCHAR) IN ('1','2') ORDER BY 1",
            [files],
        ).fetchall()
    if not rows:
        return []
    schedule = extended([day for day, in rows])
    latest = date.fromisoformat(schedule[-1])
    day = max(latest + timedelta(days=1), date(2027, 1, 1))
    if latest >= date(2026, 12, 30):
        while day.year == 2027:
            if day.weekday() < 5 and day.isoformat()[5:] not in JPX_2027:
                schedule.append(day.isoformat())
            day += timedelta(days=1)
    return schedule


def evening_entries(root):
    runs = root / "output/paper-no-rss"
    files = sorted(runs.glob("20??-??-??/overnight.json"))[-10:]
    for path in files:
        run = read(path)
        target = run.get("target_session")
        prepared = run.get("preparation", {})
        decision = prepared.get("close_through")
        if target and decision and decision < target and prepared.get("market_ready"):
            yield target, decision, run


def holdout_group(root, account, target, decision):
    path = root / "paper_runtime/paper-holdout-20261120/overnight" / account / target / "candidate.json"
    prepared = draft(path)
    if not prepared:
        return None
    memo = prepared["draft"]
    stamp = evening_stamp(target, memo.get("saved_jst"))
    if not stamp or memo.get("decision") != decision:
        return None
    rows = [item(r, r["side"], "寄り・約定時は同日引けに決済")
            for r in prepared["orders"] if r.get("plan_status") == "submit"]
    return group(account, rows, stamp)


def pair_groups(root, target, decision, run, days):
    from paper_pairs import ACCOUNTS, HORIZONS, initial, order_plan

    book = root / "output/paper-basic-pairs"
    close = read(book / "paper" / decision / "closing.json")
    if not close or close.get("mode") != "paper" or target not in days:
        return []
    if days.index(target) + max(HORIZONS.values()) >= len(days):
        return []
    if run.get("candidates", {}).get("BASIC_PAIRS") not in PREPARED:
        return []
    versions = [(path, evening_stamp(target, stored_time(path)))
                for path in (book / "decisions-expanded").glob(f"{decision}-*.json")]
    evening = [(path, stamp) for path, stamp in versions if stamp]
    if not evening:
        return []
    path, stamp = max(evening, key=lambda version: version[1])
    source = read(path)
    if source.get("decision_date") != decision:
        return []
    result = []
    seal=read(book/"paper"/target/"morning.json") if decision>=START else None
    if seal and (seal["decision"]!=decision or seal["status"]!="sealed" or not evening_stamp(target,seal["recorded_jst"])):
        seal=None
    for account, members in ACCOUNTS.items():
        state = close["checkpoint"].get(account)
        if not state:
            continue
        planned=seal["accounts"][account] if seal else order_plan(target,members,source["ranks"],state,days)
        holdings = {p["code"]: p for p in state["positions"]}
        rows = [item(r, "buy", "寄り") for r in planned["orders"]]
        rows += [item({**r, "shares": holdings[r["code"]]["shares"] / holdings[r["code"]]["factor"]},
                      "sell", "予定決済・寄り") for r in planned["exits"]]
        entry = group(account, rows, seal["recorded_jst"] if seal else stamp, "確定" if seal else "前日の確定残高と保存済み順位から計算")
        if seal:
            for row,r in zip(rows,planned["orders"]):
                row.update(reference=r["reference_yen"],lock=r["reserved_yen"],upper=r["limit_yen"],
                           due=r["due"],status="確定",rank=r["rank"])
            rows.extend(dict(code=r["code"],strategy=r["strategy"],side="buy",shares=None,
                             timing="保留",status="保留",lock=0,action=r["hold"]) for r in planned.get("withheld",[]))
        if account in ("A09", "SW-020"):
            # Independent reference portfolio. Never merge these into actual order rows.
            empty = initial([account])[account]
            preview = order_plan(target, members, source["ranks"], empty, days)
            entry["signal_count"] = len(source["ranks"][account])
            entry["signals"] = [
                dict(code=r["code"], shares=r["shares"], close=r["reference_yen"],
                     limit=round(r["limit_yen"], 4), amount=round(r["reserved_yen"], 2),
                     held=r["code"] in holdings)
                for r in preview["orders"]
            ]
        result.append(entry)
    return result


def add_sealed(root,clean,plans,records):
    # Keep the official ETF identifier on the ledger. Normalize only the display join.
    for r in records:
        if r["account"]=="TOPIX金曜・6ATR":
            for p in r.get("closing_positions",[])+r["trades"]:
                if p["code"]=="1306":
                    p["code"]="13060"
    from paper_topix_friday import KEY
    sessions=calendar(clean)
    for p in plans:
        day=p["date"]
        if p["as_of"]<START:
            continue
        fixed=read(root/"output/paper-topix-friday"/day/"morning.json")
        if fixed and fixed["previous"]==p["as_of"] and evening_stamp(day,fixed["as_of_jst"]):
            o=fixed["order"]
            rows=[dict(item(dict(o,code="13060"),o["side"],"寄り"),reference=o.get("reference"),
                       lock=o.get("reserved_cash",0),reason=o["reason"],status="確定")] if o else []
            p["accounts"].append(group(KEY,rows,fixed["as_of_jst"],"確定" if rows else "売買予定なし"))
        seen={r["account"] for r in p["accounts"]}
        for k in ("IDR26","低PBR増配B（0.5倍未満）","決算前買い","通常モメンタム"):
            if k not in seen:
                note="翌朝判定待ち・8時30分までの開示と共通余力" if k in EARNINGS_ACCOUNTS else "暫定・休場中の開示を対象日前夜に確認"
                sales=[]
                if k=="IDR26":
                    path=root/"output/paper-idr26"
                    close=read(path/p["as_of"]/"closing.json") or {}
                    hold=(read(path/"account.json") or {}).get("hold_sessions",10)
                    sales=planned_swing_exits(close.get("checkpoint",{}),day,sessions,hold)
                elif k.startswith("低PBR"):
                    close=read(root/"output/paper-pbr-action"/p["as_of"]/"closing.json") or {}
                    sales=[item(dict(pos,shares=pos["qty"]),"sell","250営業日・引け")
                           for pos in close.get("positions",[]) if pos["entry_day"] in sessions and day in sessions
                           and sessions.index(day)-sessions.index(pos["entry_day"])>=250]
                for sale in sales:
                    sale.update(status="暫定",due=day,lock=0,reason="保有期限")
                p["accounts"].append(dict(group(k,sales,None,note),status=note))
        for k,note in (("H206+R076","手動運用"),("台湾月次売上の加速","初回前・月次入力待ち" if day<"2027-01-10" else "月次判定の対象外または入力待ち"),("自社株買い終了・1306ヘッジ","当日判定待ち・寄付とヘッジ価格で算定。保護中")):
            if k not in seen:
                p["accounts"].append(dict(group(k,[],None,note),status=note))
        for k in ("JG04","S2-D",KEY,"A08","SW-020","A09","H04","A09+H04","A08+SW-020","BS07+D05","D04+SW-015","Alpha #2","Alpha #26"):
            if k not in seen:
                p["accounts"].append(dict(group(k,[],None,"計画の証跡不足"),status="データ不足による保留"))
        conditions=read(root/"output/paper-no-rss"/p["as_of"]/"conditions.json") or {}
        valid=conditions.get("target")==day and conditions.get("day")==p["as_of"]
        for account in p["accounts"]:
            if account["account"] in EARNINGS_ACCOUNTS:
                account["status"]="翌朝判定待ち"
            if account["account"] in ("旧P10＋JG04共用","P10_C_original","P05_P10_C_original","A09_D","H04_D","SW011_SW060_C","SW011_SW060_D"):
                account["status"]="引け注文は当日判定待ち"
            for row in account["rows"]:
                if row["code"]=="1306":
                    row["code"]="13060"
                if valid and row["code"] in conditions["events"]:
                    row.setdefault("action","JPX確認事項・"+"・".join(conditions["events"][row["code"]]))
                elif not valid or not conditions.get("complete"):
                    row.setdefault("action","JPX一部未確認・従来判定")
    if not plans:
        return
    target=max(plans,key=lambda p:p["date"])
    if target["as_of"]<START:
        return
    file=clean/"prices"/(target["as_of"][:7]+".parquet")
    if file.is_file():
        from research_workspace import temporary_duckdb
        with temporary_duckdb(threads=1,memory_limit="192MB") as db:
            prices=dict(db.execute("select Code,C from read_parquet(?) where Date=? and C>0",[str(file),target["as_of"]]).fetchall())
        for g in target["accounts"]:
            for r in g["rows"]:
                if not r.get("reference") and r["code"] in prices:
                    r["reference"]=prices[r["code"]]
                    r.setdefault("action","前営業日終値・参考")
                if r.get("reference") and r.get("shares"):
                    r["estimate"]=float(r["shares"])*r["reference"]


def swing_group(root, account, target, decision, days, *, archived_idr_preview=False):
    book = root / "output" / ("paper-idr26" if account == "IDR26" else "paper-s2-d")
    if account == "IDR26" and archived_idr_preview:
        path = root / "output/paper-no-rss" / target / "overnight-idr26/candidate.json"
        archived = draft(path)
        if not archived:
            return None
        model = archived["result"]
        stamp = evening_stamp(target, stored_time(path))
    elif account == "IDR26":
        model = read(book / target / "morning.json")
        if (not model or model.get("confirmation_policy") != "previous_evening"
                or model.get("day") != target or model.get("decision") != decision):
            return None
        stamp = evening_stamp(target, model.get("confirmed_jst"))
    else:
        path = book / target / "preview.json"
        model = draft(path)
        stamp = evening_stamp(target, (model or {}).get("prepared_jst") or (stored_time(path) if model else None))
        if not stamp or model.get("decision") != decision:
            return None
    if not stamp or (account == "IDR26" and any(
            row.get("execution_date") != target or row.get("decision_date") != decision for row in model["orders"])):
        return None
    contract = read(book / "account.json")
    hold = contract.get("hold_sessions", 10) if contract else 10
    close = read(book / decision / "closing.json")
    state = close["checkpoint"] if close else {}
    orders = [item(r, "buy", "寄り") for r in model.get("orders", [])]
    early = set(model.get("open_early_positions", []))
    orders.extend(planned_swing_exits(state, target, days, hold, early))
    return group(account, orders, stamp)


def earnings_groups(root, target, decision):
    path = root / "paper_runtime/earnings-max-paper-20261123/live/overnight" / f"{target}.json"
    model = draft(path)
    stamp = evening_stamp(target, stored_time(path)) if model else None
    if not stamp or model.get("previous_session") != decision:
        return []
    result = []
    for i, account in enumerate(EARNINGS_ACCOUNTS):
        rows = [item(r["legs"][i], "buy", "寄り・比較口座と同額換算")
                for r in model["reservations"]]
        for pair in model["state"]["open"]:
            leg = pair["legs"][i]
            if not leg["closed"] and not leg.get("blocked") and leg["due"] <= target:
                phase = "引け" if leg["phase"] == "close" else "寄り"
                rows.append(item({**leg, "shares": leg["units"]}, "sell", "予定決済・" + phase))
        result.append(group(account, rows, stamp))
    return result


def read_evening_plans(root, clean, holdout_accounts):
    sources = (root / "scripts", root / "paper_runtime/paper-holdout-20261120",
               root / "paper_runtime/paper-nz001-swing-20261124")
    sys.path[:0] = [str(path) for path in sources if str(path) not in sys.path]
    entries = list(evening_entries(root))
    merged={}
    for t,d,run in entries:
        if t in merged and d==merged[t][0]:
            run={**run,"candidates":{**merged[t][1].get("candidates",{}),**run.get("candidates",{})}}
        merged[t]=(d,run)
    entries=[(t,d,v) for t,(d,v) in merged.items()]
    if not entries:
        return []
    days = calendar(clean)
    result = []
    for target, decision, run in entries:
        accounts = [row for account in holdout_accounts if (row := holdout_group(root, account, target, decision))]
        accounts.extend(pair_groups(root, target, decision, run, days))
        old_idr_preview = run.get("candidates", {}).get("IDR26") in ("calculated", "reused")
        accounts.extend(row for account in ("IDR26", "S2-D")
                        if (row := swing_group(root, account, target, decision, days,
                                               archived_idr_preview=old_idr_preview)))
        accounts.extend(earnings_groups(root, target, decision))
        if accounts:
            result.append({"date": target, "as_of": decision, "accounts": accounts})
    return result
