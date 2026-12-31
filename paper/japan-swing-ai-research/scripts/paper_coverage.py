"""Validate saved evidence without invoking a strategy, changing books, or calling an API."""
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import gzip
from hashlib import sha256
import json
import math
import sqlite3

BAD = {"attention", "pending", "input_unavailable", "data_missing", "review", "partial",
       "error", "failed", "missed", "morning_incomplete", "要確認", "取得失敗", "締切後の保存",
       "当日市場データ欠落", "台湾取引日・入力待ち", "売上不足・順位未作成", "outside_window",
       "awaiting_first_morning", "awaiting_r2_bars", "input_waiting", "journal_pending"}
WAITING = {"pending", "input_unavailable", "input_waiting", "awaiting_first_morning", "awaiting_r2_bars",
           "台湾取引日・入力待ち", "売上不足・順位未作成"}
COVERAGE_VERSION = 3


def problem(step):
    return bool(step.get("failed") or step.get("attention") or step.get("sync_warnings")
                or step.get("status") in BAD or step.get("market_ready") is False
                or step.get("pending") or step.get("input_unavailable") or step.get("coverage_complete") is False)


def outcome(result):
    """An outbox error is recoverable without trading again. Zeros need complete inputs."""
    if result.get("journal_pending"):
        return "journal_pending"
    if result.get("reason") == "already_complete":
        return "already_complete"
    if result.get("status") == "market_closed":
        return "not_applicable"
    steps = result.get("steps", [])
    problems = {s.get("status") for s in steps if problem(s)}
    report = result.get("coverage", {})
    missing = report.get("missing", {})
    if result.get("status") == "error" or problems & {"error", "failed", "取得失敗"}:
        return "failed"
    if "input_waiting" in missing.values() or problems & WAITING:
        return "input_waiting"
    if ("market" in missing or problems & {"data_missing", "当日市場データ欠落"}
            or any(s.get("market_ready") is False for s in steps)):
        return "data_missing"
    if problems or missing or result.get("coverage_complete") is False or result.get("status") == "review":
        return "partial"
    return "complete"


def read(path):
    return json.loads(path.read_bytes())


def check(value, code):
    if not value:
        raise Evidence(code)


class Evidence(ValueError):
    pass


def event(path, day, kind):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        row = db.execute("SELECT hash,payload FROM events WHERE day=? AND kind=?", (day, kind)).fetchone()
    check(row, "missing_" + kind)
    value = json.loads(gzip.decompress(row[1]))
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    check(sha256(data.encode()).hexdigest() == row[0], "invalid_" + kind)
    return value


def validate_market(data, manifest, through):
    # market_files has verified each changed blob. Check the selected generation, not the mtime.
    pins = read(manifest)["files"]
    check(read(data/".remote.json")["files"] == pins, "manifest_mismatch")
    state = (data/"state.json").read_bytes()
    check(sha256(state).hexdigest() == pins["state.json"], "state_mismatch")
    check(json.loads(state)["incremental_update"]["end"] >= through, "input_waiting")
    from research_workspace import temporary_duckdb
    with temporary_duckdb(threads=2, memory_limit="256MB") as db:
        for group in ("prices", "master", "indices", "valuation"):
            key = f"clean/{group}/{through[:7]}.parquet"
            check(key in pins and (data/key).is_file(), "missing_" + group)
            field = {"prices":"C", "indices":"C", "master":"CoName", "valuation":"PBR"}[group]
            count, unique, populated = db.execute(
                f"select count(*),count(distinct Code),count({field}) from read_parquet(?) where Date=?",
                [str(data/key), through]).fetchone()
            check(populated > 0 and count == unique, "invalid_" + group)
            if group == "prices":
                price_count = count
            if group == "master":
                check(count == price_count, "master_price_counts")
        # A trading day may legitimately have no new filings.
        financials = sorted(k for k in pins if k.startswith("clean/financials/") and k.endswith(".parquet")
                            and k.split("/")[-1][:7] <= through[:7])
        check(financials and (data/financials[-1]).is_file(), "missing_financials")
        rows = db.execute("select count(DiscNo) from read_parquet(?, union_by_name=true) where DiscDate <= ?",
                          [[str(data/k) for k in financials[-2:]], through]).fetchone()[0]
        check(rows > 0, "empty_financial_history")
    return sha256(manifest.read_bytes()).hexdigest()


def morning_inputs(root, day, through):
    folder = root/"paper_runtime/earnings-max-paper-20261123/live/r2/morning"
    source = read(folder/(day+".json"))
    stamp = datetime.fromisoformat(source.get("verified_jst") or source["retrieved_at"])
    local = stamp.astimezone(timezone(timedelta(hours=9)))
    check(stamp.tzinfo and local.date().isoformat() == day and (local.hour,local.minute) < (8,30)
          and source["checkpoint"]["end"] >= through and source["files"]
          and len(source["manifest_sha256"]) == 64, "missing_morning_inputs")
    return source["manifest_sha256"]


def inspect(root, job, day, calendar, *, market=None):
    """Check the last two settlements and the plans due in this slot, including Sunday previews."""
    evening = job in ("overnight", "late-close")
    through = max(d for d in calendar if d < day or (evening and d == day))
    i = calendar.index(through)
    target = calendar[i+1]
    preopen = target == ((date.fromisoformat(day)+timedelta(days=1)).isoformat() if evening else day)
    from paper_drafts import EARLY
    early = EARLY and evening and day==through
    due = [d for d in calendar[max(0, i-1):i+1] if d >= "2026-12-11"]
    out = root/"output"
    common = out/"paper-no-rss"
    earnings = root/"paper_runtime/earnings-max-paper-20261123/live"
    held = root/"paper_runtime/paper-holdout-20261120/desk/JG04"
    pairs = out/"paper-basic-pairs/paper"
    missing, counts, excluded = {}, {}, []
    checks = {"recovered": []}

    def audit(label, fn):
        try:
            fn()
        except Evidence as error:
            missing[label] = str(error)
        except Exception as error:
            # File contents, URLs, credentials and raw exception text stay out of logs.
            missing[label] = type(error).__name__

    def close(folder, d):
        row = read(folder/d/"closing.json")
        check(row["day"] == d, "wrong_close_date")
        if row.get("reconstruction"):
            checks["recovered"].append([folder.name,d])
        return row

    def plan(folder):
        row = read(folder/target/"plan.json")
        check(row["day"] == target and row["decision"] == through, "wrong_plan_date")
        return row

    def orders(name, buys, sells):
        check(isinstance(buys, list) and isinstance(sells, list), "missing_order_or_exit_check")
        counts[name] = [len(buys), len(sells)]

    def fixed_exits(positions, sales):
        due_codes = sorted(p["code"] for p in positions if p.get("due") and p["due"] <= target
                           and not p.get("frozen") and not p.get("restricted"))
        check(all(c in [s["code"] for s in sales] for c in due_codes), "due_sale_missing")

    if market is not None:
        def sources():
            checks["market"] = validate_market(root.parent/"japan-swing-trading/data", market, through)
        audit("market", sources)

    def base_accounts():
        expected = {"A08", "SW-020", "A09", "H04", "A09+H04", "A08+SW-020", "D04+SW-015", "BS07+D05"}
        for d in due:
            state = close(pairs, d)
            check(set(state["checkpoint"]) == set(state["metrics"]) == expected and
                  all(math.isfinite(item["nav"]) for item in state["metrics"].values()), "partial_close")
            check(state["record_state"]=="sealed" or state.get("reconstruction"), "missing_seal")
        if not (preopen or early):
            return
        seal = read(pairs/target/"morning.json")
        check(seal["day"] == target and seal["decision"] == through and seal["status"] == "sealed"
              and set(seal["accounts"]) == expected, "partial_plan")
        check(set(seal["candidate_counts"]) == {"A08","A09","H04","SW-020","BS07","D04","D05","SW-015"}
              and all(isinstance(n, int) and n >= 0 for n in seal["candidate_counts"].values()), "missing_screen")
        check(all(seal["source"]["inputs"][k]["rows"] > 0 for k in ("prices", "master", "indices")), "empty_source")
        checks["candidate_counts"] = seal["candidate_counts"]
        for name, row in seal["accounts"].items():
            orders(name, row["orders"], row["exits"])
            fixed_exits(state["checkpoint"][name]["positions"], row["exits"])

    def provider():
        eve = (date.fromisoformat(target)-timedelta(days=1)).isoformat()
        summary = read(common/eve/"overnight.json")
        data = summary["preparation"]
        receipt = read(earnings/"r2/overnight"/(target+".json"))
        check(summary["target_session"] == target and data["market_ready"] and data["r2_checked"]
              and data["close_through"] == through and receipt["checkpoint"]["end"] >= through,
              "input_waiting")
        check(data["manifest_sha256"] == receipt["manifest_sha256"], "overnight_version_mismatch")
        checks["decision_market"] = receipt["manifest_sha256"]

    def single(name):
        folder = held if name == "JG04" else out/{"IDR26":"paper-idr26","S2-D":"paper-s2-d",
                                               "TOPIX金曜・6ATR":"paper-topix-friday"}[name]
        for d in due:
            state = close(folder,d)
            check(not state.get("requires_review"), "review")
            if name == "IDR26":
                check(state["morning"]["status"]=="confirmed" or state.get("reconstruction"), "missing_seal")
            if name == "S2-D":
                check(state["morning_status"]=="confirmed" or state.get("reconstruction"), "missing_seal")
            check(math.isfinite(state["end_nav" if name == "JG04" else "equity"]), "missing_nav")
        if not (preopen or early and name!="IDR26"):
            return
        seal = read(folder/target/("buy-confirmation.json" if name == "S2-D" else "morning.json"))
        check(seal["day"] == target and seal.get("decision", seal.get("previous")) == through, "wrong_decision")
        if name == "JG04":
            confirm = read(folder/target/"confirmation.json")
            check(confirm["day"] == target and seal["universe"] > 0 and seal["positive_scores"] >= 0, "empty_universe")
            with (folder/target/"confirmed.csv").open(encoding="utf-8-sig") as stream:
                import csv
                accepted = sum(r.get("plan_status") == "submit" for r in csv.DictReader(stream))
            check(accepted == confirm["orders"], "missing_confirmed_orders")
            counts[name] = [accepted, accepted]
            checks["candidate_counts"][name] = seal["positive_scores"]
        elif name == "IDR26":
            check(seal["confirmation_policy"] == "previous_evening" and seal["archive_through"] >= through
                  and seal["eligible_financial_history_rows"] > 0 and isinstance(seal["recent_disclosures"],list)
                  and seal["r2_version"] == checks.get("decision_market"), "disclosure_inputs")
            check(isinstance(state["settled_trades"],list), "missing_exit_check")
            checks["candidate_counts"][name] = len(seal["rankings"])
            orders(name, seal["orders"], [])
        elif name == "S2-D":
            check(seal["signal"]["history_days"] == 60 and seal["signal"]["decision_date"] == through,
                  "missing_index_signal")
            checks["candidate_counts"][name] = seal["ranked"]
            orders(name, seal["orders"], seal["open_early_positions"])
            if seal["signal"]["early"]:
                check({p["id"] for p in state["checkpoint"]["positions"]} == set(seal["open_early_positions"]),
                      "missing_early_sale")
        else:
            action = seal["signal"]["action"]
            check(action in ("buy","sell","none") and
                  ((action == "none" and seal["order"] is None) or (seal["order"] or {}).get("side")==action),
                  "missing_signal_or_sale")
            counts[name] = [int(action=="buy"), int(action=="sell")]

    def accounts(book, kind, size):
        folder = out/book
        shared = kind == "shared"
        config = read(folder/("account.json" if shared else "accounts.json"))
        expected = {config["id"]} if shared else set(config["accounts"])
        check(len(expected)==size, "registration")
        for d in due:
            state = close(folder, d)
            closed = {config["id"]: state["account"]} if shared else state["states" if kind=="practical" else "accounts"]
            check(set(closed)==expected and all(math.isfinite(x["nav"]) for x in closed.values()), "partial_close")
        prepared = plan(folder)
        entries = {config["id"]: prepared["account"]} if shared else prepared["accounts"]
        check(set(entries)==expected, "partial_plan")
        for name, row in entries.items():
            position = closed[name]
            if kind == "practical":
                orders(name, row["buy"], row["sell_open"])
                checks["candidate_counts"][name] = len(row["ranked"])
                check(row["opening_positions"] == len(position["held"]) and isinstance(row["ranked"],list),
                      "missing_holdings_or_rank")
                if row["buy_session"] == "close":
                    check(set(row["sell_open"]) == set(position["held"]), "missing_overnight_sale")
            else:
                orders(name, row["open_orders"] + row.get("close_orders", []), row["sell_orders"])
                checks["candidate_counts"][name] = len(row["candidates"]) + len(row["close_candidates"])
                check(isinstance(row["close_candidates"],list) and isinstance(row["candidates"],list),
                      "missing_close_candidates")
                fixed_exits(position["positions"],row["sell_orders"])
                overnight = {p["code"] for p in position["positions"] if p.get("strategy")=="P10"
                             and not p.get("restricted") and not p.get("frozen")}
                check(overnight <= {s["code"] for s in row["sell_orders"]}, "missing_overnight_sale")
        if shared and (preopen or early):
            morning = read(folder/target/"morning.json")
            check(morning["day"]==target and morning["jg"]["status"]=="confirmed"
                  and isinstance(morning["jg"]["rows"],list), "missing_shared_confirmation")

    def compare_earnings():
        db = earnings/"journal.sqlite3"
        for d in due:
            settled = event(db,d,"settlement")
            check(settled["day"]==d and len(settled["state"]["nav"])==2 and isinstance(settled["exits"],list),
                  "partial_settlement")
            check(not settled.get("missing_morning") or settled.get("reconstruction"), "unexplained_missing_morning")
            if settled.get("reconstruction"):
                checks["recovered"].append(["earnings",d])
        if not preopen:
            return
        preview = event(db,target,"plan_preview")
        check(preview["as_of"] == through and set(preview["accounts"])=={"決算前買い","通常モメンタム"},
              "incomplete_preview")
        for name, item in preview["accounts"].items():
            check(isinstance(item["rows"],list), "preview_missing_orders")
            orders(name,[o for o in item["rows"] if o["side"]=="buy"],[o for o in item["rows"] if o["side"]=="sell"])
        if job in ("prepare", "candidates", "retry"):
            checks["morning_market"] = morning_inputs(root,day,through)
        if job in ("candidates","retry"):
            morning = event(db,day,"morning")
            check(morning["day"]==day and morning["previous_session"]==through and
                  set(morning["ranks"])=={"earnings_max","momentum"} and isinstance(morning["reservations"],list),
                  "missing_morning_confirmation")
            snap = morning["r2_snapshot"]["manifest_sha256"]
            check(snap==checks["morning_market"], "morning_version_mismatch")
            for arm, rows in morning["ranks"].items():
                checks["candidate_counts"][arm] = sum(bool(r["signal"]) for r in rows)

    def alpha():
        book = read(common/"alpha.json")
        check(set(book["accounts"])=={"Alpha #2","Alpha #26"}, "registration")
        for name, arm in book["accounts"].items():
            for d in due:
                if d>=book["first"]:
                    state=arm["days"][d]
                    check(state["day"]==d and math.isfinite(state["nav"]) and isinstance(state["fills"],list),
                          "missing_alpha_close")
            if not (preopen or early) or target < book["first"]:
                continue
            sealed = arm["plans"][target]
            pin=checks.get("decision_market")
            if EARLY and sealed["sealed_at"][:10]==through and target>(date.fromisoformat(through)+timedelta(days=1)).isoformat():
                source=read(common/through/"overnight.json")
                check(source["target_session"]==target and source["preparation"]["market_ready"],"early_source")
                pin=source["preparation"]["manifest_sha256"]
            check(sealed["decision"]==through and sealed["day"]==target and pin and
                  sealed["manifest"]==pin, "alpha_input_mismatch")
            if target >= "2026-12-17":
                check(sealed.get("notice_through")==through and book["official_notices"]["through"] >= through,
                      "stale_delistings")
            orders(name,sealed["orders"],sealed["sells"])
            picks = {p["code"] for p in sealed["picks"]}
            checks["candidate_counts"][name]=len(picks)
            if through >= book["first"] and arm["days"][through].get("reference"):
                checks["recovered"].append([name,through])
            positions = arm["days"][through]["positions"] if through>=book["first"] else []
            check({p["code"] for p in positions if not p.get("restricted") and p["code"] not in picks} ==
                  {p["code"] for p in sealed["sells"]}, "missing_alpha_sale")

    def low_pbr():
        folder=out/"paper-pbr-action"
        for d in due:
            if d >= "2026-12-14":
                state = close(folder,d)
                check(math.isfinite(state["nav"]) and isinstance(state["fills"],list) and state["planned"],
                      "unplanned_pbr_close")
        if preopen and target >= "2026-12-14":
            sealed=plan(folder)
            check(sealed["manifest"]==checks.get("decision_market") and isinstance(sealed["processed"],list),
                  "pbr_input_mismatch")
            orders("低PBR増配B",sealed["orders"],sealed["sells"])
            checks["candidate_counts"]["低PBR増配B"] = len(sealed["orders"]) + len(sealed["skipped"])
            held = state["positions"] if through >= "2026-12-14" else []
            check({p["code"] for p in held if calendar.index(target)-calendar.index(p["entry_day"])>=250}
                  == {p["code"] for p in sealed["sells"]}, "missing_maturity_sale")

    def hedge():
        folder = out/"paper-buyback-end"
        for d in due:
            if d < "2026-12-14":
                continue
            state = close(folder,d)
            check(all(isinstance(state[k],list) for k in ("opened","closed","positions","deferred")),
                  "missing_hedge_review")
            deferred = {p["pair"] for p in state["deferred"]}
            check(all(calendar.index(d)-calendar.index(p["entry_day"]) < 5 or p["pair"] in deferred
                      for p in state["positions"]), "unreviewed_hedge_exit")
            decision = read(folder/d/"decision.json")
            check(decision["day"]==d and decision["target"]==calendar[calendar.index(d)+1]
                  and decision["status"]=="確定" and isinstance(decision["seen"],list), "missing_disclosure_index")
            if d == through:
                orders("自社株買い終了",decision["orders"],[])
                checks["candidate_counts"]["自社株買い終了"]=len(decision["orders"])

    def taiwan():
        tw=read(common/"taiwan.json")
        if tw["pending"]:
            raise Evidence("input_waiting")
        if not tw["plans"] and day < "2027-01-10":
            excluded.append("台湾月次・初回前")
            return
        for entry,plan_data in tw["plans"].items():
            check(plan_data["entry"]==entry and isinstance(plan_data["orders"],list)
                  and tw["snapshots"][plan_data["month"]]["complete"],"monthly_plan_incomplete")
        for d in due:
            if tw["plans"] and d>=min(tw["plans"]):
                check(tw["days"][d]["day"]==d,"missing_monthly_close")
        if target not in tw["plans"]:
            excluded.append("台湾月次・月次枠外")

    checks["candidate_counts"] = {}
    if preopen:
        audit("overnight inputs",provider)
    else:
        excluded.append("前夜確定・対象日外")
    audit("基本8口座",base_accounts)
    for key in ("JG04","IDR26","S2-D","TOPIX金曜・6ATR"):
        audit(key,lambda:single(key))
    for book,kind,size in (("paper-practical","practical",5),("paper-rotation","rotation",6),
                           ("paper-legacy-shared","shared",1)):
        audit(book,lambda:accounts(book,kind,size))
    audit("決算比較",compare_earnings)
    if target >= "2026-12-14" or through >= "2026-12-14":
        audit("Alpha",alpha)
        audit("低PBR増配B",low_pbr)
        audit("自社株買い終了",hedge)
    audit("台湾月次",taiwan)
    return dict(version=COVERAGE_VERSION, through=through, target=target, checked_closes=due,
                missing=missing, excluded=excluded, orders_and_exits=counts,
                zero_candidates=[] if missing else [k for k,v in checks["candidate_counts"].items() if v==0],
                sales_only=[k for k,(buys,sells) in counts.items() if sells and not buys],
                **checks)
