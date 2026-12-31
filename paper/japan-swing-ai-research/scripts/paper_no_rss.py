"""Run the paper strategies without opening a desktop app."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "paper_runtime/paper-holdout-20261120"
SWING = ROOT / "paper_runtime/paper-nz001-swing-20261124"
RUNS = ROOT / "output/paper-no-rss"
sys.path[:0] = [str(HOLDOUT), str(SWING)]
import paper_live as holdout
import paper_nz001 as nz
import paper_inputs
import ledger
import paper_idr26 as idr
from paper_idr26_sources import FEED
import paper_pairs as pairs
import paper_actions
paper_actions.install_pairs(pairs)
paper_actions.install_intraday(holdout.replay)
import paper_s2_d as s2d
import paper_topix_friday as topix_friday
from paper_drafts import REFERENCE_START, fingerprint, local_versions, partitions, tomorrow


HOLDOUT_KEYS = tuple(holdout.STRATEGIES)
NZ = "NZ001"
IDR = idr.KEY
ERRORS = (AssertionError, KeyError, OSError, ValueError)


def settings_path():
    home = Path.home() / "AppData/Local"
    for directory in (Path(os.environ.get("LOCALAPPDATA") or home), home):
        path = directory / "JapanSwingResearch/r2-connection.clixml"
        if path.is_file():
            return path
    raise FileNotFoundError("既存のR2接続設定が見つかりません")


def refresh(script, *arguments, timeout=240):
    # Hosted runs materialize and hash the clean inputs from one R2 manifest before starting.
    if manifest := os.environ.get("PAPER_CLOUD_MARKET_MANIFEST"):
        raw = Path(manifest).read_bytes()
        if json.loads(raw)["files"] != holdout.read(holdout.DATA / ".remote.json")["files"]:
            return "クラウドの市場データ版が一致しません"
        if "-SelectedManifest" in arguments:
            Path(arguments[arguments.index("-SelectedManifest") + 1]).write_bytes(raw)
        return None
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
             "-File", str(script), *arguments, "-SettingsPath", str(settings_path())],
            cwd=ROOT, timeout=timeout, check=False,
        )
        return None if result.returncode == 0 else f"{script.name} 終了コード {result.returncode}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{script.name} {exc}"


def holdout_folder(key, day):
    return holdout.HERE / "desk" / key / day


def morning_status(day):
    result = {}
    for key in holdout.active_strategies(day):
        folder = holdout_folder(key, day)
        sealed = folder / "confirmation.json"
        status = folder / "data-status.json"
        if sealed.is_file():
            result[key] = {"status": "confirmed", "orders": holdout.read(sealed)["orders"]}
        else:
            record = holdout.read(status) if status.is_file() else {}
            result[key] = {"status": "pending", "reason": record.get("reason", "朝の確定記録なし")}
    if day < nz.RETIRED_FROM:
        folder = ledger.DESK / day
        buy, sell, check = (folder / name for name in ("buy-confirmation.json", "sell-confirmation.json", "preflight.json"))
        sales = len(holdout.read(sell)["orders"]) if sell.is_file() else 0
        if buy.is_file():
            result[NZ] = {"status": "confirmed", "orders": len(holdout.read(buy)["orders"]), "sales": sales}
        else:
            missing = holdout.read(check)["source"]["missing"] if check.is_file() else []
            result[NZ] = {"status": "pending", "reason": " / ".join(missing) or "朝の買い確定記録なし", "sales": sales}
    if pairs.enabled() and day >= pairs.START:
        result[pairs.GROUP] = pairs.morning_status(day)
    if s2d.enabled(day):
        result[s2d.KEY] = s2d.status(day)
    if topix_friday.enabled(day):
        result[topix_friday.KEY] = topix_friday.status(day)
    return result


def pending_closings(through, calendar):
    tasks = {}
    for key in HOLDOUT_KEYS:
        book = holdout.HERE / "desk" / key
        last = max((p.parent.name for p in book.glob("20??-??-??/closing.json")), default="")
        for day in calendar:
            if max(REFERENCE_START, holdout.FIRST_DAY) <= day <= through and day > last and key in holdout.active_strategies(day):
                tasks.setdefault(day, set()).add(key)
        for seal in book.glob("20??-??-??/confirmation.json"):
            day = seal.parent.name
            if holdout.FIRST_DAY <= day <= through and not (seal.parent/"closing.json").is_file():
                tasks.setdefault(day, set()).add(key)

    book = ledger.DESK
    settled = sorted(p.parent.name for p in book.glob("20??-??-??/closing.json"))
    last = settled[-1] if settled else ""
    outstanding = {p.parent.name for name in ("buy-confirmation.json", "sell-confirmation.json")
                   for p in book.glob(f"20??-??-??/{name}") if last < p.parent.name <= through}
    if through < nz.RETIRED_FROM:
        outstanding.add(through)
    if last and last < through:
        carry = holdout.read(book/last/"closing.json")["checkpoint"]
        if carry["positions"] or carry["claims"]:
            outstanding.add(calendar[calendar.index(last)+1])
    if outstanding:
        start = min(outstanding)
        for day in calendar:
            if day >= paper_inputs.START and start <= day <= through and day > last:
                tasks.setdefault(day, set()).add(NZ)
    for day in idr.pending_dates(idr.DESK, through, calendar):
        tasks.setdefault(day, set()).add(IDR)
    for day in pairs.pending(through, calendar):
        tasks.setdefault(day, set()).add(pairs.GROUP)
    for day in s2d.pending_dates(through, calendar):
        tasks.setdefault(day, set()).add(s2d.KEY)
    for day in topix_friday.pending_dates(through, calendar):
        tasks.setdefault(day, set()).add(topix_friday.KEY)
    return sorted(tasks.items())


def close_ready(day):
    lake = holdout.DATA
    state = holdout.read(lake/"state.json")
    through = state.get("incremental_update", {}).get("end", "")
    if through < day:
        return f"R2の日足待ち（最新 {through or '未確認'}）"
    marker = holdout.read(lake/".remote.json")
    if marker["files"].get("state.json") != holdout.sha(lake/"state.json"):
        return "R2のマニフェストと取得状態が一致しません"
    context = holdout.inputs_for(day)
    holdout.covered(context.state, "prices", [day])
    holdout.covered(context.state, "master", [context.decision, day])
    for name in ("prices", "master"):
        rows = holdout.axis(context, name, day, day, "Date,Code")
        if rows.empty or rows.Code.duplicated().any():
            return f"{day} のJ-Quants {name} が欠落または重複しています"
    return ""


def pair_ranking_path(decision, source):
    # Account parity binds the frozen pair runner. The scheduler only changes
    # its cache key to the market inputs that the pair screens actually read.
    if "ranking_inputs_sha256" not in source:
        pins = holdout.read(pairs.DATA/".remote.json")["files"]
        scoped = partitions(pins, ("prices", "master", "indices"), "0000-00", decision)
        source["ranking_inputs_sha256"] = fingerprint({
            "files": local_versions(pairs.DATA, scoped), "code": pairs.contract()["code_sha256"]})
        pairs.check_snapshot(source)
    return pairs.BOOK/"decisions-expanded"/f"{decision}-{source['ranking_inputs_sha256']}.json"


def market_issue(through):
    if not through:
        raise holdout.WaitForData("前営業日のカレンダーがありません")
    try:
        return close_ready(through)
    except (holdout.WaitForData, *ERRORS) as exc:
        return str(exc)


def shared_evening_pull(folder, day, through, outcome):
    first, selected = folder / "first.json", folder / "selected.json"
    prior = first if first.is_file() else folder / "local.json"
    outcome["paper_receipt_ready"] = False

    def pull(previous):
        return refresh(ROOT/"scripts/r2.ps1", "-Action", "Pull",
                       "-PriorManifest", str(previous), "-SelectedManifest", str(selected), timeout=420)

    error = pull(prior)
    reason = market_issue(through)
    if not error and reason and prior.name == "local.json" and prior.is_file():
        # The local checkpoint covered the day, but the market rows did not.
        error = pull(selected)
        reason = market_issue(through)
    if error:
        return error, reason
    raw = selected.read_bytes()
    version = sha256(raw).hexdigest()
    outcome["manifest_sha256"] = version
    if json.loads(raw)["files"] != holdout.read(holdout.DATA/".remote.json")["files"]:
        return "候補計算前に共通市場の版が変わりました", "市場データの再同期待ち"
    receipt = FEED/"r2/overnight"/f"{day}.json"
    if first.is_file() and first.read_bytes() == raw and receipt.is_file():
        try:
            record = holdout.read(receipt)
        except (OSError, ValueError):
            record = None
        if isinstance(record, dict) and record.get("manifest_sha256") == version:
            outcome["paper_receipt_ready"] = not reason
            return None, reason
    process = subprocess.run([sys.executable, "-X", "utf8", "-B", "scripts/paper_earnings/r2_sync.py",
                              "--overnight", "--from-manifest", selected], cwd=ROOT, capture_output=True)
    if process.returncode == 0:
        record = json.loads(process.stdout)
        if not reason and record.get("manifest_sha256") == version and record.get("through", "") >= through:
            outcome["paper_receipt_ready"] = True
            return None, reason
    outcome["sync_warnings"].append("決算前買い・IDR26の対象日までの受信証跡待ち")
    return None, reason


def prepare_morning(day, through, *, offline=False, force_sync=False, manifest_directory=None):
    outcome = {"close_through": through, "sync_warnings": [], "market_ready": False, "r2_checked": False}
    warnings = outcome["sync_warnings"]
    reason = "" if force_sync and not offline else market_issue(through)
    if not offline and (force_sync or reason):
        if manifest_directory is not None:
            message, reason = shared_evening_pull(manifest_directory, day, through, outcome)
        else:
            message = refresh(ROOT/"scripts/r2.ps1", "-Action", "Pull", timeout=420 if force_sync else 90)
            reason = market_issue(through)
        if message:
            warnings.append(message)
        else:
            outcome["r2_checked"] = True
    elif not reason:
        outcome["r2_checked"] = True
    if reason:
        warnings.append(reason)
    else:
        outcome["market_ready"] = True
        if pairs.enabled() and day >= pairs.START:
            try:
                with patch.object(pairs, "rankings_path", pair_ranking_path):
                    pairs.get_rankings(through, pairs.proof(through))
            except (holdout.WaitForData, pairs.duckdb.Error, *ERRORS) as exc:
                warnings.append(f"{pairs.GROUP} {exc}")
    outcome["status"] = "pending" if warnings else "complete"
    return outcome


def close_books(tasks, calendar):
    results = {}
    blocked = set()
    for day, keys in tasks:
        try:
            reason = close_ready(day)
        except (holdout.WaitForData, *ERRORS) as exc:
            reason = str(exc)
        output = results[day] = {}
        for key in (*HOLDOUT_KEYS, NZ, IDR, pairs.GROUP, s2d.KEY, topix_friday.KEY):
            if key not in keys:
                continue
            if reason or key in blocked:
                output[key] = {"status": "pending", "reason": reason or "前営業日の締め待ち"}
                blocked.add(key)
                continue
            try:
                if key == NZ:
                    with ledger.book_lock(ledger.DESK):
                        ledger.initialize(ledger.DESK)
                        row = nz.settle(ledger.DESK, day, calendar)
                    output[key] = {"status": "closed", "equity": row["equity"]}
                elif key == IDR:
                    with ledger.book_lock(idr.DESK):
                        idr.initialize(idr.DESK, "paper")
                        row = idr.settle(idr.DESK, day, calendar)
                    output[key] = {"status": "closed", "equity": row["equity"],
                                   "filled": sum(item["state"] == "filled" for item in row["opening_orders"]),
                                   "settled": len(row["settled_trades"])}
                elif key == pairs.GROUP:
                    row = pairs.close(day, calendar)
                    output[key] = {"status": "closed", "record_mode": row["mode"], "record_state": row["record_state"],
                                   "accounts": {k: {"filled": a["fills"], "equity": a["nav"]}
                                                for k, a in row["metrics"].items()}}
                elif key == s2d.KEY:
                    row = s2d.settle(day,calendar)
                    output[key] = {"status":"closed","equity":row["equity"],"filled":row["filled"],
                                   "early_exits":row["early_exits"],"morning_status":row["morning_status"]}
                elif key == topix_friday.KEY:
                    row = topix_friday.settle(day, calendar)
                    output[key] = {"status": "closed", "equity": row["equity"],
                                   "signal": row["decision"], "holdings": int(row["position_value"] > 0)}
                else:
                    holdout.close(SimpleNamespace(day=day, strategy=[key]))
                    path = holdout_folder(key, day) / "closing.json"
                    if not path.is_file():
                        raise holdout.WaitForData("公式日足の価格待ち")
                    row = holdout.read(path)
                    output[key] = {"status": "review" if row["requires_review"] else "closed",
                                   "pnl_0bp": row["reference_pnl_0bp"], "end_nav": row["end_nav"]}
                    if row["requires_review"]:
                        blocked.add(key)
            except holdout.WaitForData as exc:
                output[key] = {"status": "pending", "reason": str(exc)}
                blocked.add(key)
            except ERRORS as exc:
                output[key] = {"status": "error", "reason": str(exc)}
                blocked.add(key)
    return results


def confirm_books(day, calendar, keys, result, *, offline=False, overnight=False):
    reasons = {}
    actions = {
        topix_friday.KEY: lambda: topix_friday.prepare(day, calendar, confirm=True, overnight=overnight),
        s2d.KEY: lambda: s2d.morning(day, calendar, overnight=overnight),
        pairs.GROUP: lambda: pairs.morning(day, calendar, overnight=overnight),
    }
    with patch.object(pairs, "rankings_path", pair_ranking_path):
        for key, action in actions.items():
            if key in keys:
                try:
                    action()
                except (holdout.WaitForData, *ERRORS) as exc:
                    reasons[key] = str(exc)
    holdout_pending = [key for key in HOLDOUT_KEYS if key in keys]
    if holdout_pending:
        try:
            result["candidate_calculation"] = holdout.morning(SimpleNamespace(
                day=day, strategy=holdout_pending, refresh=not offline, preview=False,
                use_overnight=True, confirm_overnight=overnight, calendar=calendar))
        except (holdout.WaitForData, *ERRORS) as exc:
            reasons.update(dict.fromkeys(holdout_pending, str(exc)))
    if NZ in keys:
        try:
            with ledger.book_lock(ledger.DESK):
                ledger.initialize(ledger.DESK)
                row = nz.preflight(ledger.DESK, day, confirm=True, refresh=not offline)
            result.setdefault("candidate_calculation", {})[NZ] = "reused" if row["preview_reused"] else (
                "calculated" if row["data_ready"] else "pending")
        except (holdout.WaitForData, *ERRORS) as exc:
            reasons[NZ] = str(exc)
    result["confirmations"] = morning_status(day)
    for key, reason in reasons.items():
        if result["confirmations"][key]["status"] == "pending":
            result["confirmations"][key]["reason"] = reason
            result.setdefault("sync_warnings", []).append(f"{key} {reason}")


def early_plans(day,calendar,result,offline):
    """Seal only strategies whose complete input ends on the prior trading day."""
    from paper_drafts import market_evening
    with market_evening(day,calendar) as target:
        prep=prepare_morning(target,day,offline=True)
        manifest=os.getenv("PAPER_CLOUD_MARKET_MANIFEST")
        if manifest:
            prep["manifest_sha256"]=sha256(Path(manifest).read_bytes()).hexdigest()
        result.update(target_session=target,preparation=prep)
        if not prep["market_ready"] or prep["sync_warnings"]:
            return
        pending={key for key,row in morning_status(target).items() if row["status"]=="pending"}
        eligible={pairs.GROUP,s2d.KEY,topix_friday.KEY,"JG04"}
        candidates={pairs.GROUP:"ready"}
        if "JG04" in pending:
            candidates.update(holdout.morning(SimpleNamespace(day=target,strategy=["JG04"],
                refresh=False,preview=True,overnight=True,calendar=calendar)) or {})
        result["candidates"]=candidates
        confirm_books(target,calendar,eligible & pending,result,offline=True,overnight=True)
        result["confirmations"]={k:v for k,v in result["confirmations"].items() if k in eligible}
        result["early_missing"]=sorted(k for k in eligible if result["confirmations"][k]["status"]!="confirmed")


def overnight_drafts(day, calendar, *, offline, manifest_directory=None):
    through = calendar[calendar.index(day)-1]
    prep = prepare_morning(day, through, offline=offline, force_sync=True, manifest_directory=manifest_directory)
    result = {"target_session": day, "status": "pending", "preparation": prep}
    if not prep["market_ready"] or not prep["r2_checked"]:
        return result
    result["closings"] = close_books(pending_closings(through, calendar), calendar)
    active=holdout.active_strategies(day)
    fixed={k:"reused" for k in active if (holdout.HERE/"desk"/k/day/"confirmation.json").is_file()}
    candidates=holdout.morning(SimpleNamespace(
        day=day, strategy=[k for k in active if k not in fixed], refresh=not offline, preview=True,
        overnight=True, calendar=calendar)) or {}
    result["candidates"]=candidates={**fixed,**candidates}
    if day >= idr.START:
        try:
            if manifest_directory is not None and not prep["paper_receipt_ready"]:
                raise holdout.WaitForData("共通市場版と一致するIDR26の受信証跡待ち")
            candidates[IDR] = idr.confirm_overnight(idr.DESK, day, calendar)["status"]
        except (holdout.WaitForData, *ERRORS) as exc:
            candidates[IDR] = str(exc)
    if pairs.enabled() and day >= pairs.START:
        candidates[pairs.GROUP] = "ready" if not any(
            line.startswith(pairs.GROUP) for line in prep["sync_warnings"]) else "pending"
    eligible = {pairs.GROUP, s2d.KEY, topix_friday.KEY}
    if candidates.get("JG04") in ("calculated", "reused"):
        eligible.add("JG04")
    pending = {key for key, row in morning_status(day).items() if row["status"] == "pending"}
    blocked = {key for rows in result["closings"].values() for key, row in rows.items() if row["status"] != "closed"}
    confirm_books(day, calendar, (pending & eligible) - blocked, result, offline=offline, overnight=True)
    if (all(value in {"ready", "calculated", "reused", "confirmed"} for value in candidates.values())
            and all(row["status"] == "confirmed" for key, row in result["confirmations"].items() if key in eligible)
            and all(row["status"] == "closed" for outcomes in result["closings"].values() for row in outcomes.values())):
        result["status"] = "complete"
    return result


def run(phase, *, offline=False, manifest_directory=None):
    now = ledger.now()
    day = now.date().isoformat()
    result = {"phase": phase, "date": day, "jst": now.isoformat(), "roundtrip_bp": 0}
    calendar = None
    if phase == "topix-friday-setup":
        calendar = paper_inputs.local_calendar()
        account = topix_friday.initialize(calendar)
        return {**result, "status": "ready", "paper": account, "first_session_preview":
                topix_friday.prepare(topix_friday.START, calendar)}
    early=False
    if phase == "overnight":
        if now.hour < 20:
            return {**result, "status": "outside_window"}
        calendar = paper_inputs.local_calendar()
        target = tomorrow(day, calendar)
        if target and target >= paper_inputs.START:
            return {**result, **overnight_drafts(target, calendar, offline=offline, manifest_directory=manifest_directory)}
        from paper_drafts import EARLY
        early=EARLY and day in calendar and now.hour==20
        phase = "close"
        result["target_session"] = None
    if phase=="pairs-setup":
        calendar=paper_inputs.local_calendar()
        first_replay=next(d for d in calendar if d>pairs.CUTOFF)
        if pairs.START not in calendar or (not pairs.enabled() and now>=ledger.clock(pairs.START,"09:00")):
            raise ValueError("固定した事前記録の開始日を営業日・寄り前に確認できません")
        with holdout.book_lock(pairs.BOOK):
            pairs.initialize()
            preview=pairs.BOOK/"expanded-preview.json"
            if not preview.is_file():
                holdout.save(preview,pairs.plan(first_replay,calendar,preview=True))
            row=holdout.read(preview)
            pairs.publish()
        return {**result,"status":"ready","paper_start":pairs.START,"replay_start":first_replay,
                "preview_day":row["day"],"preview_mode":row["mode"],"decision":row["decision"],
                "candidate_counts":row["candidate_counts"],"storage":str(pairs.BOOK),
                "preview_orders":{k:len(p["orders"]) for k,p in row["accounts"].items()}}
    morning = phase == "morning"
    preparing = phase == "prepare"
    early_close = phase == "close" and ledger.clock(day,"07:00") <= now < ledger.clock(day,"08:30")
    if day < paper_inputs.START or (now.weekday() >= 5 and not early_close):
        return {**result, "status": "market_closed"}
    calendar = calendar if calendar is not None else paper_inputs.local_calendar()
    if day not in calendar and not early_close:
        return {**result, "status": "market_closed"}
    if preparing:
        if not ledger.clock(day,"08:00") <= now < ledger.clock(day,"08:35"):
            return {**result, "status": "outside_window"}
        through = next((session for session in reversed(calendar) if session < day), "")
        return {**result, **prepare_morning(day, through, offline=offline)}
    if morning:
        if now < ledger.clock(day,"08:00"):
            return {**result, "status": "outside_window"}
        if now >= ledger.clock(day,"09:00"):
            confirmations = morning_status(day)
            missed = any(row["status"] in ("pending", "missed") for row in confirmations.values())
            return {**result, "status": "morning_incomplete" if missed else "complete",
                    "confirmations": confirmations}
    if not morning and not early_close and now < ledger.clock(day,"15:30"):
        return {**result, "status": "outside_window"}

    through = next((session for session in reversed(calendar) if session < day), "") if morning or early_close else day
    result["close_through"] = through
    tasks = pending_closings(through, calendar)
    if morning and day >= nz.RETIRED_FROM:
        tasks = [(session, keys - {NZ}) for session, keys in tasks if keys - {NZ}]
    current = morning_status(day) if morning else {}
    to_confirm = [key for key, row in current.items() if row["status"] != "confirmed"]
    diagnostics = result["sync_warnings"] = []
    needs_market = bool(tasks or to_confirm)
    reuse_r2 = bool(through and needs_market and not market_issue(through))
    if morning:
        result["reused_preparation"] = {"market": reuse_r2 if needs_market else None}
    if needs_market and not (offline or reuse_r2):
        if message := refresh(ROOT/"scripts/r2.ps1", "-Action", "Pull",
                              timeout=max(1, min(90, (ledger.clock(day,"09:00")-ledger.now()).total_seconds()))
                              if morning else 240):
            diagnostics.append(message)
            if morning and to_confirm:
                result["confirmations"] = current
                result["status"] = "morning_incomplete" if ledger.now() >= ledger.clock(day,"08:54") else "pending"
                return result
    result["closings"] = close_books(tasks, calendar)

    if morning:
        confirm_books(day, calendar, to_confirm, result, offline=offline)
    close_rows = [row["status"] for outcomes in result["closings"].values() for row in outcomes.values()]
    morning_rows = [row["status"] for row in result.get("confirmations", {}).values()]
    result["status"] = ("review" if {"error", "review"}.intersection(close_rows) else
                        "morning_incomplete" if "pending" in morning_rows and ledger.now() >= ledger.clock(day,"08:54") else
                        "pending" if "pending" in close_rows + morning_rows else "complete")
    if early and result["status"]=="complete":
        try:
            early_plans(day,calendar,result,offline)
        except Exception as exc:
            result["early_missing"]=[type(exc).__name__]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("overnight", "prepare", "morning", "close",
                                          "pairs-setup", "topix-friday-setup"))
    parser.add_argument("--manifest-directory", type=Path)
    args = parser.parse_args()
    try:
        with holdout.book_lock(RUNS):
            result = run(args.phase, manifest_directory=args.manifest_directory)
            if result["status"] not in ("market_closed", "outside_window"):
                holdout.save(RUNS/result["date"]/(args.phase+".json"), result)
    except (holdout.WaitForData, *ERRORS) as exc:
        result = {"phase": args.phase, "status": "error", "reason": str(exc)}
    print(json.dumps(result, ensure_ascii=False))
    failure = ("morning_incomplete", "review", "error", "missed")
    return 2 if result["status"] in failure or (args.phase == "overnight" and result["status"] == "pending") else 0


if __name__ == "__main__":
    raise SystemExit(main())
