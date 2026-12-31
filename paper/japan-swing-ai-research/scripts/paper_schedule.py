"""Run the existing paper jobs from Windows Task Scheduler."""

import argparse
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, timedelta
import gzip
import json
import os
import re
import paper_coverage as coverage
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import paper_no_rss as paper
from paper_drafts import tomorrow
from paper_s2_d import INDEX_CSV, DESK, enabled, index_window, observe_index
from r2_cache import publish


ROOT = paper.ROOT
LOGS = ROOT / "output/paper-schedule"
EARNINGS_R2 = "scripts/paper_earnings/r2_sync.py"
EARNINGS = "scripts/paper_earnings/run.py"
NO_RSS = "scripts/paper_no_rss.py"
JOURNAL_SYNC = os.getenv("PAPER_JOURNAL_SYNC")
LEGACY_SHARED = "scripts/paper_legacy_shared.py"
ACCOUNT_UPDATES = {
    "scripts/paper_practical.py": "paper-practical",
    "scripts/paper_rotation.py": "paper-rotation",
    LEGACY_SHARED: "paper-legacy-shared",
}
WINDOWS = {
    "prior-close": ("07:55", "08:20"), "prepare": ("08:20", "08:30"),
    "candidates": ("08:30", "09:00"),
    "retry": ("08:54", "09:00"), "overnight": ("20:00", None),
    "late-close": ("20:55", None),
}


def published_closes(days):
    response = subprocess.run(
        ["curl.exe", "--disable", "--proto", "=https", "--fail", "--silent", "--show-error",
         "--max-time", "8", "--max-filesize", "262144", INDEX_CSV],
        capture_output=True, check=True, timeout=10,
    )
    rows = csv.DictReader(response.stdout.decode("cp932").splitlines())
    if rows.fieldnames != ["データ日付", "終値", "始値", "高値", "安値"]:
        raise ValueError("日経平均の公式CSVの列が変わりました")
    values = {}
    dates = {day.replace("-", "/"): day for day in days}
    for row in rows:
        day = dates.get(row["データ日付"])
        if day is None:
            continue
        if day in values:
            raise ValueError(f"日経平均の公式CSVに {day} が重複しています")
        close = float(row["終値"])
        if not 0 < float(row["安値"]) <= close <= float(row["高値"]) < float("inf"):
            raise ValueError(f"{day} の日経平均終値が四本値と整合しません")
        values[day] = close
    return values


def update_index(day, calendar, *, evening=False, required=False):
    result = {"step": "S2-D index", "status": "complete", "failed": False}
    try:
        if not enabled(day):
            return result
        if evening:
            previous_missing = index_window(DESK, day, calendar, paper.ledger.now())[2]
            missing = previous_missing + ([] if (DESK / "nikkei" / f"{day}.json").is_file() else [day])
        else:
            missing = index_window(DESK, day, calendar, paper.ledger.now())[2]
        if not missing:
            return result
        found = published_closes(missing)
        with paper.ledger.book_lock(DESK):
            for date, close in sorted(found.items()):
                if not evening and paper.ledger.now() >= paper.ledger.clock(day, "09:00"):
                    break
                observe_index(DESK, date, close, calendar=calendar, source=INDEX_CSV)
                missing.remove(date)
        if missing:
            result.update(status="pending", missing=missing, failed=required)
    except Exception as exc:
        result.update(status="error", error_type=type(exc).__name__, failed=required)
    return result


def command(script, argument, *options):
    return independent(f"{Path(script).name} {argument}", run_command, script, argument, *options)


def run_command(script, argument, *options):
    step = f"{Path(script).name} {argument}"
    try:
        process = subprocess.run([sys.executable, "-X", "utf8", "-B", script, argument, *options], cwd=ROOT,
                                 capture_output=True, encoding="utf-8", errors="replace", check=False)
    except OSError as exc:
        return {"step": step, "status": "error", "error_type": type(exc).__name__, "failed": True}
    rows = []
    for line in process.stdout.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    record = rows[-1] if rows else {}
    failed = bool(process.returncode or not rows or any(coverage.problem(row) for row in rows))
    result = {"step": step, "status": record.get("status", "error" if failed else "complete"),
              "exit_code": process.returncode, "failed": failed}
    for row in rows:
        if row.get("status") in coverage.BAD:
            result["status"] = row["status"]
        if row.get("attention"):
            result.setdefault("attention", {})["child"] = True
        if row.get("pending") or row.get("input_unavailable"):
            result["status"] = "input_unavailable" if row.get("input_unavailable") else "pending"
    for key in ("sync_warnings", "manifest_sha256", "through"):
        if record.get(key):
            result[key] = record[key]
    if warnings := record.get("preparation", {}).get("sync_warnings"):
        result["sync_warnings"] = warnings
    if version := record.get("preparation", {}).get("manifest_sha256"):
        result["manifest_sha256"] = version
    if script == NO_RSS and argument == "overnight" and options:
        prep = record.get("preparation", {})
        result["market_ready"] = bool(prep.get("market_ready") and prep.get("r2_checked"))
        result["paper_receipt_ready"] = bool(prep.get("paper_receipt_ready"))
    for section in ("confirmations", "closings", "candidates"):
        for key, row in record.get(section, {}).items():
            if isinstance(row, dict) and coverage.problem(row):
                result.setdefault("attention", {})[key] = row.get("reason") or row["status"]
            elif section == "closings" and isinstance(row, dict):
                for account, outcome in row.items():
                    if isinstance(outcome, dict) and coverage.problem(outcome):
                        result.setdefault("attention", {})[f"{key} {account}"] = outcome.get("reason") or outcome["status"]
            elif section == "candidates" and row not in ("ready", "calculated", "reused", "confirmed"):
                result.setdefault("attention", {})[key] = row
    if argument == "close":
        result["ledger_changed"] = any(
            outcome["status"] in ("closed", "review")
            for accounts in record.get("closings", {}).values() for outcome in accounts.values()
        )
        if result.get("sync_warnings"):
            result["failed"] = True
    if argument == "update":
        result["ledger_changed"] = bool(record.get("closed") or record.get("planned"))
    if script == EARNINGS and argument == "morning" and not failed:
        result["journal_revision"] = bool(record.get("journal_revision"))
    if script == EARNINGS and argument == "prepare" and record.get("recovered_settlements"):
        result["journal_revision"] = True
    if failed:
        names = re.findall(r"\b[A-Za-z]+(?:Error|Exception)\b", process.stderr or "")
        result["error_type"] = names[-1] if names else "child_status"
    return result


def sync_journal():
    if not JOURNAL_SYNC:
        return {"step":"journal-sync","status":"error","failed":True,"error_type":"MissingLocalSetting"}
    step = {"step": "journal-sync", "status": "error", "failed": True}
    try:
        response = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
             "-File", str(JOURNAL_SYNC), "-ResearchRoot", str(ROOT)],
            cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=150, check=True,
        )
        receipt = json.loads(response.stdout)
        if not isinstance(receipt, dict) or receipt.get("verified") is not True or not all(
            isinstance(receipt.get(key), str) for key in ("digest", "generated")
        ):
            raise ValueError("Missing verified journal receipt")
        return {"step": "journal-sync", "status": "verified", "failed": False,
                "receipt": {key: receipt[key] for key in ("verified", "digest", "generated")}}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {**step, "error_type": type(exc).__name__}


def skip_reason(job, now, calendar):
    day = now.date().isoformat()
    adjacent = (now.date() + timedelta(days=-1 if job == "prior-close" else 1)).isoformat()
    if max(day, adjacent if job in ("overnight", "late-close") else day) > calendar[-1]:
        raise ValueError("JPX営業日カレンダーの範囲外です")
    if day not in calendar and not (job in ("overnight", "late-close", "prior-close") and adjacent in calendar):
        return "market_closed"
    start, end = WINDOWS[job]
    if now < paper.ledger.clock(day, start) or (end and now >= paper.ledger.clock(day, end)):
        return "outside_window"
    return None


def update_accounts(day=None):
    return [command(script, "update") for script, book in ACCOUNT_UPDATES.items()
            if day is None or not (ROOT / "output" / book / day / "plan.json").is_file()]


def record_ready(check, *args):
    try:
        return check(*args)
    except (OSError, EOFError, ValueError, LookupError, TypeError, sqlite3.Error):
        return False


def account_book_ready(book, through, target):
    folder = ROOT / "output" / book
    close = json.loads((folder / through / "closing.json").read_bytes())
    plan = json.loads((folder / target / "plan.json").read_bytes())
    if close["day"] != through or plan["day"] != target or plan["decision"] != through:
        return False
    if book == "paper-legacy-shared":
        return bool(close["account"] and plan["account"])
    members = set(json.loads((folder / "accounts.json").read_bytes())["accounts"])
    states = close["states" if book == "paper-practical" else "accounts"]
    return bool(members) and set(states) == members and set(plan["accounts"]) == members


def shared_confirmed(day):
    path = ROOT / "output/paper-legacy-shared" / day / "morning.json"
    row = json.loads(path.read_bytes())
    return row["day"] == day and row["jg"]["status"] == "confirmed"


def common_confirmed(day):
    statuses = paper.morning_status(day)
    pairs = statuses[paper.pairs.GROUP]
    idr = json.loads((paper.idr.DESK / day / "morning.json").read_bytes())
    required = {*paper.holdout.active_strategies(day), paper.pairs.GROUP, paper.s2d.KEY, paper.topix_friday.KEY}
    return (required <= statuses.keys() and set(pairs["accounts"]) == set(paper.pairs.ACCOUNTS)
            and all(row["status"] == "confirmed" for row in statuses.values())
            and idr["day"] == day and isinstance(idr["orders"], list))


def common_evening_ready(through, target, preopen, calendar):
    if paper.pending_closings(through, calendar):
        return False
    books = [paper.idr.DESK, paper.s2d.DESK, paper.topix_friday.DESK]
    books.extend(paper.holdout.HERE / "desk" / key for key in paper.holdout.active_strategies(through))
    closed = json.loads((paper.pairs.folder(through) / "closing.json").read_bytes())
    if preopen:
        eve = (date.fromisoformat(target) - timedelta(days=1)).isoformat()
        receipt = json.loads((paper.RUNS / eve / "overnight.json").read_bytes())
        if (receipt.get("target_session") != target or not receipt["preparation"]["market_ready"]
                or receipt["preparation"]["close_through"] != through):
            return False
    return (all((book / through / "closing.json").is_file() for book in books)
            and set(closed["checkpoint"]) == set(paper.pairs.ACCOUNTS)
            and (not preopen or common_confirmed(target)))


def earnings_evening_ready(through, target, preopen):
    database = ROOT / "paper_runtime/earnings-max-paper-20261123/live/journal.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM events WHERE day=? AND kind='settlement'", (through,)).fetchone():
            return False
        if not preopen:
            return True
        preview = db.execute("SELECT payload FROM events WHERE day=? AND kind='plan_preview'", (target,)).fetchone()
    from paper_earnings.plan_view import ACCOUNTS
    if not preview:
        return False
    view = json.loads(gzip.decompress(preview[0]))
    return (view["as_of"] == through and set(view["accounts"]) == set(ACCOUNTS)
            and all(isinstance(row["rows"], list) for row in view["accounts"].values()))


def evening_work(day, calendar):
    through = max(date for date in calendar if date <= day)
    target = calendar[calendar.index(through) + 1]
    preopen = bool(tomorrow(day, calendar))
    missing = {script for script, book in ACCOUNT_UPDATES.items()
               if not record_ready(account_book_ready, book, through, target)}
    if not record_ready(common_evening_ready, through, target, preopen, calendar):
        missing.add(NO_RSS)
    if not record_ready(earnings_evening_ready, through, target, preopen):
        missing.add(EARNINGS)
    from paper_drafts import EARLY
    if EARLY and day==through and not preopen:
        statuses=paper.morning_status(target)
        if any(statuses.get(k,{}).get("status")!="confirmed" for k in
                (paper.pairs.GROUP,paper.s2d.KEY,paper.topix_friday.KEY,"JG04")):
            missing.add(NO_RSS)
    if (preopen or EARLY and day==through) and not record_ready(shared_confirmed, target):
        missing.add("shared-confirmation")
    return missing


def catchup_complete(job, day, calendar):
    if os.getenv("PAPER_CLOUD_MARKET_MANIFEST") and day >= "2026-12-14":
        if not record_ready(lambda: not coverage.inspect(ROOT, job, day, calendar)["missing"]):
            return False
    if job == "retry":
        return record_ready(common_confirmed, day) and record_ready(shared_confirmed, day)
    if job == "late-close":
        return not evening_work(day, calendar)
    if job == "prior-close":
        through = max(date for date in calendar if date < day)
        if day > "2026-12-14":
            from paper_alpha import complete as alpha_complete
            if not alpha_complete(ROOT, through):
                return False
        target = calendar[calendar.index(through) + 1]
        return (record_ready(lambda: not paper.pending_closings(through, calendar))
                and all(record_ready(account_book_ready, book, through, target) for book in ACCOUNT_UPDATES.values()))
    return False


def confirm_pending(day, calendar, *, retry=False):
    pending = {key for key, row in paper.morning_status(day).items() if row["status"] == "pending"}
    steps = []
    if "S2-D" in pending:
        steps.append(update_index(day, calendar, required=retry))
    if pending:
        steps.append(command(NO_RSS, "morning"))
    else:
        steps.append({"step": "paper_no_rss.py morning", "status": "already_complete", "failed": False})
    if not (ROOT / "output/paper-legacy-shared" / day / "morning.json").is_file():
        steps.append(command(LEGACY_SHARED, "morning"))
    return steps


def run_job(job, day, calendar, *, calculate_earnings=True):
    if job in ("prior-close", "late-close"):
        return [command(NO_RSS, "close")]
    if job == "prepare":
        return [command(EARNINGS_R2, "--morning"), command(EARNINGS, "prepare")]
    if job == "candidates":
        return [command(EARNINGS, "morning"), *update_accounts(day), *confirm_pending(day, calendar)]
    if job == "overnight":
        with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=1) as pool:
            index = pool.submit(update_index, day, calendar, evening=True, required=True) if day in calendar else None
            target = tomorrow(day, calendar)
            prior = Path(folder) / "first.json"
            steps = [command(EARNINGS_R2, "--overnight", *(["--stage-manifest", prior] if target else []))]
            if steps[0]["failed"]:
                prior.unlink(missing_ok=True)
            if index is not None:
                steps.append(index.result())
            steps.append(command(NO_RSS, "overnight", *(["--manifest-directory", folder] if target else [])))
            version = steps[-1].get("manifest_sha256") if steps[-1].get("paper_receipt_ready") else None
            if target and not version and not steps[-1].get("manifest_sha256"):
                # The full archive pull failed. Keep the independent paper reader available.
                fallback = command(EARNINGS_R2, "--overnight")
                steps.append(fallback)
                if not fallback["failed"] and fallback.get("through", "") >= calendar[calendar.index(target)-1]:
                    version = fallback.get("manifest_sha256")
            if not calculate_earnings:
                return steps
            if target and not version:
                steps.append({"step": "run.py overnight", "status": "pending", "failed": True,
                              "reason": "共通市場版と一致する決算前買いの受信証跡待ち"})
            else:
                steps.append(command(EARNINGS, "overnight"))
            if target:
                steps[-1]["overnight_receipt_sha256"] = version
            return steps
    steps = []
    if job == "retry" and os.getenv("PAPER_CLOUD_MARKET_MANIFEST") and day >= "2026-12-14":
        # Retry only missing morning work against the original pre-08:30 receipt.
        db = ROOT / "paper_runtime/earnings-max-paper-20261123/live/journal.sqlite3"
        previous = calendar[calendar.index(day)-1]
        if record_ready(coverage.morning_inputs, ROOT, day, previous) and not record_ready(
                coverage.event, db, day, "morning"):
            steps.append(command(EARNINGS, "morning"))
    return [*steps, *confirm_pending(day, calendar, retry=True)]


def independent(name, operation, *args):
    try:
        return operation(*args)
    except Exception as exc:
        return dict(step=name, status="error", failed=True, error_type=type(exc).__name__)


def optional_step(name, module, method, *args):
    import importlib
    return independent(name, lambda: getattr(importlib.import_module(module), method)(*args))


def summarize(result):
    for step in result["steps"]:
        # Never publish raw child exceptions, response text, URLs or credentials.
        reason = step.pop("reason", None)
        detail = step.pop("detail", reason)
        if isinstance(detail, str) and re.fullmatch("[A-Za-z]+(?:Error|Exception)", detail):
            step["error_type"] = detail
        if step.get("sync_warnings"):
            step["sync_warnings"] = len(step["sync_warnings"]) if isinstance(step["sync_warnings"],list) else 1
        if isinstance(step.get("attention"),dict):
            step["attention"] = sorted(step["attention"])
        if coverage.problem(step):
            step["failed"] = True
    result["status"] = ("review" if result.get("coverage_complete") is False or
                        any(coverage.problem(step) for step in result["steps"]) else "complete")
    result["outcome"] = coverage.outcome(result)


def main(*, journal=sync_journal):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=WINDOWS)
    parser.add_argument("--check", action="store_true", help="Report the plan without running commands or writing logs")
    args = parser.parse_args()
    now = paper.ledger.now()
    day = now.date().isoformat()
    result = {"job": args.job, "jst": now.isoformat(), "steps": []}
    try:
        calendar = paper.paper_inputs.local_calendar()
        reason = skip_reason(args.job, now, calendar)
        if args.check:
            result.update(status=reason or "ready", calendar_through=calendar[-1],
                          next_day_session=tomorrow(day, calendar))
        elif reason:
            result["status"] = reason
            result["outcome"] = "not_applicable" if reason=="market_closed" else "missed"
        else:
            job = args.job
            missing = evening_work(day, calendar) if job == "late-close" else None
            if missing is None:
                result["steps"] = run_job(job, day, calendar)
            elif NO_RSS in missing:
                # Shared synchronization pins the inputs needed by both strategies.
                result["steps"] = run_job("overnight", day, calendar, calculate_earnings=EARNINGS in missing)
            elif EARNINGS in missing:
                sync = command(EARNINGS_R2, "--overnight")
                result["steps"] = [sync]
                if not sync["failed"]:
                    result["steps"].append(command(EARNINGS, "overnight"))
            else:
                result["steps"] = []
            market_ready = all(step.get("market_ready", True) for step in result["steps"])
            if job in ("prior-close", "overnight", "late-close") and market_ready:
                if missing is None:
                    result["steps"].extend(update_accounts())
                else:
                    result["steps"].extend(command(script, "update") for script in ACCOUNT_UPDATES if script in missing)
            from paper_drafts import EARLY
            if (job == "overnight" or missing and "shared-confirmation" in missing) and market_ready and (tomorrow(day, calendar) or EARLY and day in calendar):
                result["steps"].append(command(LEGACY_SHARED, "overnight"))
            manifest = os.getenv("PAPER_CLOUD_MARKET_MANIFEST")
            if job in ("prior-close", "overnight", "late-close") and day >= "2026-12-13" and manifest:
                result["steps"].append(optional_step("Alpha", "paper_alpha", "step", job, calendar, paper.ledger.now()))
            if job in ("overnight", "late-close", "prepare") and day >= "2026-12-12" and manifest:
                result["steps"].append(optional_step("台湾月次", "paper_taiwan", "step", job, calendar, paper.ledger.now()))
            if job in ("overnight", "late-close") and day >= "2026-12-13":
                result["steps"].append(optional_step("低PBR増配B", "paper_pbr_action", "evening_step",
                                                     day, calendar, paper.ledger.now()))
            if job in ("overnight", "late-close") and day >= "2026-12-12" and manifest:
                result["steps"].append(optional_step("自社株買い終了", "paper_buyback_end", "evening_step", day, calendar))
            if job in ("overnight", "late-close"):
                remaining = evening_work(day, calendar)
                result["coverage_complete"] = not remaining
                if remaining:
                    result["steps"].append(dict(step="evening coverage", status="pending", failed=True, missing=sorted(remaining)))
            if manifest and day >= "2026-12-14":
                report = coverage.inspect(ROOT, job, day, calendar, market=Path(manifest))
                result["coverage"] = report
                result["coverage_complete"] = result.get("coverage_complete", True) and not report["missing"]
                if report["missing"]:
                    result["steps"].append(dict(step="account coverage", status="partial",
                                                missing=report["missing"], failed=True))
            if job == "overnight" or any(step.get("journal_revision") for step in result["steps"]) or (
                bool(missing) or job == "prior-close" and any(step.get("ledger_changed") for step in result["steps"])
            ):
                result["steps"].append(independent("journal", journal))
            summarize(result)
    except Exception as exc:
        summarize(result)
        result.update(status="error", outcome="failed", error_type=type(exc).__name__)
    if not args.check and result["status"] not in ("market_closed", "outside_window"):
        path = LOGS / day / f"{args.job}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        publish(path, result)
    print(json.dumps(result, ensure_ascii=True))
    return int(result["status"] in ("error", "review") or not args.check and result["status"]=="outside_window")


if __name__ == "__main__":
    raise SystemExit(main())
