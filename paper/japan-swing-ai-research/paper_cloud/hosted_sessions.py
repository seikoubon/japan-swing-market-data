"""Run the pre-open stages on one hosted runner, or run the evening catch-up."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

from botocore.exceptions import BotoCoreError, ClientError
from overnight import JST, ROOT, commit_snapshot, journal_export, market_files, publish_journal, store_head
from overnight import mark_delivered, stage_log, verify_evening
from snapshot import capture


def saved_files(archive):
    """Use the verified snapshot manifest, including timestamps the journal uses as evidence."""
    with ZipFile(archive) as bundle:
        return json.loads(bundle.read("manifest.json"))["files"]


def clean_stage(stage):
    from paper_coverage import problem
    return (stage.get("status") == "complete" and not stage.get("journal_pending")
            and not problem(stage) and not stage.get("coverage", {}).get("missing")
            and not any(problem(step) for step in stage.get("steps", [])))


def journal_waiting(record):
    return (record.get("overnight_journal_pending", False)
            or any(stage.get("journal_pending") for stage in record.get("session", {}).get("stages", {}).values()))


def execute(job):
    sys.path.insert(0, str(ROOT / "scripts"))
    import paper_schedule
    sys.argv = ["paper_schedule.py", job]
    return paper_schedule.main(journal=lambda: {"step": "journal-export", "status": "prepared", "failed": False})


def phase_clock(work, start):
    hook = work / "test-clock"
    hook.mkdir(exist_ok=True)
    (hook / "sitecustomize.py").write_text(
        "import os,time,time_machine,datetime\n"
        "start=datetime.datetime.fromisoformat(os.environ['PAPER_TEST_CLOCK'])\n"
        "elapsed=time.time()-float(os.environ['PAPER_TEST_START'])\n"
        "clock=time_machine.travel(start+datetime.timedelta(seconds=elapsed),tick=True)\nclock.start()\n",
        encoding="utf-8")
    return dict(os.environ, PYTHONPATH=str(hook), PAPER_TEST_CLOCK=start.isoformat(), PAPER_TEST_START=str(time.time()))


def run_session(group, mode, day, work, state, market, data, current, etag, source, incoming_etag):
    import paper_schedule
    testing = mode == "verify"
    if mode not in ("live", "verify") or testing and os.getenv("RUNNER_ENVIRONMENT") != "github-hosted":
        raise ValueError("Unsupported paper session mode")
    date = dt.date.fromisoformat(day)
    calendar = paper_schedule.paper.paper_inputs.local_calendar()
    jobs = ["late-close"] if group == "late-close" else ["prior-close", "prepare", "candidates", "retry"]
    if date.weekday() == 5 and group == "morning":
        jobs = ["prior-close"]
    if (group == "morning" and date.weekday() == 6) or (group == "late-close" and date.weekday() == 5):
        print("No scheduled session on this weekday")
        return
    previous = current.get("schedule", {})
    if previous.get("job") == "overnight" and previous.get("jst", "").startswith(current["evening"] + "T"):
        log = paper_schedule.LOGS / dt.date.fromisoformat(current["evening"]).isoformat() / "overnight.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(previous), encoding="utf-8")
    record = {**current, "sha256": source["sha256"], "key": source["key"]}
    if source["sha256"] != current["sha256"]:
        record["last_local"] = source["sha256"]
    stages = dict(current.get("session", {}).get("stages", {})) if current.get("session", {}).get("date") == day else {}
    failed = []
    idr = ROOT / "output/paper-idr26" / day / "morning.json"
    idr_before = idr.read_bytes() if idr.exists() else None
    refresh_needed = True  # The session entry point loads only the trading calendar.
    last_snapshot = work / "state.zip"
    # Carry an unsent import across the transition to a new day's stage receipts.
    if journal_waiting(record):
        record["overnight_journal_pending"] = True
    attempted_import = False

    def send_pending():
        nonlocal record, etag, refresh_needed, attempted_import
        if testing or not journal_waiting(record):
            return
        attempted_import = True
        try:
            if refresh_needed:
                market_files(market, data, work)
                refresh_needed = False
            payload = journal_export()
            if state is None:  # pre-existing isolated verification harness has no S3 client
                receipt = publish_journal(payload)
            else:
                try:
                    receipt = state.deliver(record, etag, incoming_etag, payload, publish_journal)
                finally:
                    etag = state.etag
            mark_delivered(record, receipt)
        except Exception as exc:
            # The ledger and outbox are durable. Keep the next timed stage runnable.
            print(f"Journal import still pending ({type(exc).__name__})", flush=True)
            return
        if group == "late-close" and record["complete"]:
            verify_evening(record, stages.get("late-close", {}))
        print("Journal sent and verified", flush=True)
        record, etag = store_head(state, record, etag, incoming_etag)

    for job in jobs:
        prior = stages.get(job, {}) if not testing else {}
        if clean_stage({**prior, "journal_pending":False}) and job != "late-close":
            send_pending()
            continue
        start, end = paper_schedule.WINDOWS[job]
        at = dt.datetime.fromisoformat(f"{day}T{start}").replace(tzinfo=JST)
        if paper_schedule.skip_reason(job, at, calendar) == "market_closed":
            continue
        if (job in ("prior-close", "retry") and not failed and not testing
                and (job != "retry" or not journal_waiting(record))
                and (job != "retry" or all(clean_stage(stages.get(name, {}))
                     for name in ("prior-close", "prepare", "candidates")))
                and paper_schedule.catchup_complete(job, day, calendar)):
            stages[job] = dict(job=job, jst=dt.datetime.now(JST).isoformat(), status="complete",
                               reason="already_complete", outcome="already_complete", steps=[], journal_pending=False)
            from paper_market import stamp
            stages[job]["paper_input"] = stamp(work)
            record["session"] = {"date":day, "stages":stages}
            record, etag = store_head(state, record, etag, incoming_etag)
            send_pending()
            print(f"{job}: already complete", flush=True)
            continue
        if not testing:
            now = dt.datetime.now(JST)
            if now.date() != date:
                raise RuntimeError("Session date elapsed")
            if now < at:
                time.sleep((at-now).total_seconds())
        env = phase_clock(work, at) if testing else os.environ
        now = at if testing else dt.datetime.now(JST)
        if now.date() != date or end and now.time() >= dt.time.fromisoformat(end):
            failed.append(job)
            print(f"{job}: deadline elapsed", flush=True)
            continue
        if refresh_needed or job in ("prepare", "late-close", "prior-close"):
            try:
                market_files(market, data, work)
                refresh_needed = False
            except (BotoCoreError, ClientError, OSError, ValueError):
                failed.append(job)
                refresh_needed = True
                print(f"{job}: market refresh failed", flush=True)
                continue
        if job=="late-close" and not testing:
            from sector_live import MODE,stage_conditions
            if MODE!="disabled":
                stage_conditions(work,market,day)
        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), job],
                              cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        path = paper_schedule.LOGS / day / (job + ".json")
        if not path.exists():
            failed.append(job)
            print(f"{job}: no completion receipt", flush=True)
            continue
        result = json.loads(path.read_bytes())
        from paper_market import stamp
        result["paper_input"] = stamp(work)
        status = result.get("status", "error")
        if proc.returncode or result.get("job") != job or not clean_stage(result):
            failed.append(job)
            if status == "complete":
                result.update(status="review", outcome="partial")
            stage_log(result)
        if (idr.read_bytes() if idr.exists() else None) != idr_before:
            raise RuntimeError("Previous-evening confirmation was modified")
        print(f"{job}: {result.get('outcome', result.get('status'))}", flush=True)
        if testing:
            continue
        if job in ("late-close","prepare"):
            from sector_live import isolated
            result["industry"]=isolated(ROOT,day,calendar,work,market,data,group,state)
        archive = work / (job + ".zip")
        sha = capture(ROOT, archive)["sha256"]
        changed = saved_files(last_snapshot) != saved_files(archive)
        needs_journal = (any(s.get("step") == "journal-export" or s.get("journal_revision")
                             or s.get("ledger_changed") for s in result.get("steps", []))
                         or job == "late-close" and (changed or record.get("evening") != day))
        if needs_journal:
            record["overnight_journal_pending"] = True
        if job == "late-close":
            if record.get("evening") != day:
                result["overnight_missing"] = True
                print("Missing overnight receipt. Late-close coverage checked.", flush=True)
                record.pop("schedule", None)
            record.update(evening=day, processing_complete=clean_stage(result)
                          and result.get("coverage_complete") is True)
            record.pop("evening_verified", None)
        if journal_waiting(record) or job == "late-close":
            record["complete"] = bool(record.get("processing_complete")) and not journal_waiting(record)
        stages[job] = {**result, "journal_pending": needs_journal}
        record["session"] = {"date": day, "stages": stages}
        if changed:
            record.update(parent=record["sha256"], sha256=sha)
            record, etag = commit_snapshot(state, archive, record, etag, incoming_etag, work)
        else:
            if job == "late-close" and record["complete"]:
                verify_evening(record, result)
            record, etag = store_head(state, record, etag, incoming_etag)
        last_snapshot = archive
        send_pending()
    if group == "morning" and not attempted_import:
        send_pending()
    if failed or (not testing and journal_waiting(record)):
        raise RuntimeError("One or more paper stages require review")
    if testing:
        print("Isolated session completed; the previous-evening order seal was preserved")


if __name__ == "__main__":
    raise SystemExit(execute(sys.argv[1]))
