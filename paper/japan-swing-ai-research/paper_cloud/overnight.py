"""Execute the existing 20:00 job against a private, versioned copy of the paper books."""
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo
from botocore.exceptions import BotoCoreError, ClientError

from r2 import connection, STATE_BUCKET, MARKET_PREFIX, read_bytes
from paper_once import Live, r2
from snapshot import capture, digest_file, restore


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
STATE = "paper-overnight/v1"
JST = ZoneInfo("Asia/Tokyo")
JOURNAL = json.loads(Path(__file__).with_name("journal_target.json").read_bytes())["url"]


def head(client, name):
    data, etag = read_bytes(client, STATE_BUCKET, f"{STATE}/{name}.json")
    record = json.loads(data)
    if not re.fullmatch("[0-9a-f]{64}", record["sha256"]):
        raise ValueError("Invalid ledger digest")
    return record, etag


from paper_market import market_files, context as market_context, stamp as market_stamp, verify_same_day


def journal_export():
    sys.path.insert(0, str(BASE / "journal"))
    from export import build
    return build(ROOT)


def journal_digest(payload):
    body = {key: value for key, value in payload.items() if key != "generated"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode()).hexdigest()


def publish_journal(payload):
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    # Match the private journal's JSON.stringify number and Unicode representation.
    expected = subprocess.check_output(["node", "-e",
        "const p=JSON.parse(require('fs').readFileSync(0,'utf8'));"
        "process.stdout.write(require('crypto').createHash('sha256').update("
        "JSON.stringify([p.dates,p.accounts,p.records,p.plans])).digest('hex'))"], input=data).decode()
    request = Request(JOURNAL, data=data, headers={
        "Content-Type": "application/json; charset=utf-8", "X-Paper-Journal-Import": "1",
        "OAI-Sites-Authorization": "Bearer " + os.environ["PAPER_JOURNAL_IMPORT_TOKEN"]})
    with build_opener(NoRedirect).open(request, timeout=45) as response:
        receipt = json.load(response)
    if (receipt.get("digest") != expected or not receipt.get("generated") or receipt.get("verified") is not True
            or any(receipt.get(n) != len(payload[n]) for n in ("accounts", "records"))
            or receipt.get("days") != len(payload["dates"])):
        raise ValueError("Journal import was not verified")
    return {key: receipt[key] for key in ("verified", "digest", "generated", "accounts", "days", "records")}


def mark_delivered(record, receipt):
    if (not receipt or receipt.get("verified") is not True
            or not re.fullmatch("[0-9a-f]{64}", receipt.get("digest", ""))):
        raise ValueError("Journal outbox has no verified receipt")
    record["journal_receipt"] = dict(receipt, ledger=record["sha256"])
    record["overnight_journal_pending"] = False
    for stage in record.get("session", {}).get("stages", {}).values():
        if stage.get("journal_pending"):
            stage["journal_pending"] = False
    record["complete"] = record.get("processing_complete", record.get("complete", False))


def verify_evening(record, stage):
    from paper_coverage import COVERAGE_VERSION, problem
    report = stage.get("coverage", {})
    receipt = record.get("journal_receipt", {})
    if (stage.get("coverage_complete") is True and stage.get("status") == "complete"
            and report.get("version") == COVERAGE_VERSION and not report.get("missing")
            and report.get("market") == digest_file(Path(os.environ["PAPER_CLOUD_MARKET_MANIFEST"]))
            and not any(problem(s) for s in stage["steps"]) and not record.get("overnight_journal_pending")
            and receipt.get("verified") is True and receipt.get("ledger") == record["sha256"]):
        record["evening_verified"] = dict(coverage=COVERAGE_VERSION, ledger=record["sha256"],
                                          market=report["market"], journal=receipt["digest"])


def stage_log(stage):
    # Only status codes and account keys, never HTTP responses or process output.
    report = stage.get("coverage", {})
    print("Paper stage", stage.get("job"), stage.get("outcome", stage.get("status")),
          "inputs", report.get("through"), "target", report.get("target"),
          "checked", len(report.get("orders_and_exits", {})),
          "zero", len(report.get("zero_candidates", [])), "recovered", len(report.get("recovered", [])),
          "missing", list(report.get("missing", {}).values()),
          "issues", [(i, s.get("status"), s.get("error_type"), bool(s.get("attention")))
                     for i, s in enumerate(stage.get("steps", [])) if s.get("failed")],
          stage.get("error_type", ""), flush=True)


def commit_snapshot(state, archive, record, etag, incoming_etag, work):
    return state.save(record, etag, incoming_etag, archive.read_bytes())


def store_head(state, record, etag, incoming_etag):
    if isinstance(state, Live):
        return state.save(record, etag, incoming_etag)
    # Late-close fast path does not open or modify any book, nor does it change receipts.
    if head(state,"incoming")[1] != incoming_etag:
        raise RuntimeError("The source ledger changed before commit")
    return r2(state,STATE_BUCKET,STATE,read_bytes).commit(record,etag)


def skip_late_close(day, current, incoming, market):
    from paper_coverage import COVERAGE_VERSION
    if (current.get("schedule") or {}).get("industry")=="pending":
        return False
    proof = current.get("evening_verified", {})
    receipt = current.get("journal_receipt", {})
    if (proof.get("coverage") != COVERAGE_VERSION or receipt.get("verified") is not True
            or receipt.get("ledger") != current["sha256"] or not receipt.get("digest")
            or proof.get("journal") != receipt["digest"] or current.get("evening") != day or current.get("complete") is not True
            or current.get("overnight_journal_pending", True) or proof.get("ledger") != current["sha256"]
            or incoming.get("parent") == current["sha256"]
            or any(row.get("journal_pending") for row in current.get("session", {}).get("stages", {}).values())):
        return False
    try:
        raw, _ = read_bytes(market, "japan-swing-data", MARKET_PREFIX + "/latest.json")
    except (BotoCoreError, ClientError, OSError):
        return False
    return proof.get("market") == hashlib.sha256(raw).hexdigest()


def run(mode, evening, work):
    sys.path.insert(0, str(ROOT / "scripts"))
    endpoint = os.environ["SWING_S3_ENDPOINT"]
    state = connection(endpoint, os.environ["PAPER_STATE_ACCESS_KEY_ID"], os.environ["PAPER_STATE_SECRET_ACCESS_KEY"])
    market = connection(endpoint, os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"])
    current, etag = head(state, "latest")
    incoming, incoming_etag = head(state, "incoming")
    session = os.getenv("PAPER_SESSION", "overnight")
    verify_same_day(current, evening, live=(mode == "live"))
    if session not in ("overnight", "morning", "late-close"):
        raise ValueError("Unknown session")
    if mode == "live" and session != "overnight":
        clock = dt.datetime.now(JST).time()
        if (session == "morning" and not dt.time(7, 40) <= clock < dt.time(9)
                or session == "late-close" and clock < dt.time(20, 40)):
            raise ValueError("Outside the paper session launch window")
    if mode in ("live", "shadow") and (dt.datetime.now(JST).date().isoformat() != evening
                             or (session == "overnight" and dt.datetime.now(JST).hour < 20)):
        raise ValueError("Outside the requested Japanese evening")
    if (mode == "live" and session == "late-close" and current.get("evening") == evening
            and current.get("evening_verified")):
        at = dt.datetime.fromisoformat(evening + "T20:55:00").replace(tzinfo=JST)
        delay = (at - dt.datetime.now(JST)).total_seconds()
        if delay > 0 and skip_late_close(evening, current, incoming, market):
            time.sleep(delay)
        current, etag = head(state, "latest")
        incoming, incoming_etag = head(state, "incoming")
        contract = verify_same_day(current, evening)
        if dt.datetime.now(JST) >= at and skip_late_close(evening, current, incoming, market):
            stages = dict(current.get("session", {}).get("stages", {})) if current.get("session", {}).get("date") == evening else {}
            stages["late-close"] = dict(job=session, jst=dt.datetime.now(JST).isoformat(),
                                        steps=[], status="complete", reason="already_complete", outcome="already_complete", journal_pending=False)
            stages["late-close"]["paper_input"] = {**(current.get("schedule") or {}).get("paper_input",{}), **contract}
            store_head(state, {**current, "session":{"date":evening, "stages":stages}}, etag, incoming_etag)
            print("Late close verified without restoring books or market files")
            return
    retry = session == "overnight" and current.get("evening") == evening and mode == "live" and (
        current.get("processing_complete", current.get("complete")) is True)
    source = incoming if not retry and incoming.get("parent") == current["sha256"] else current
    if mode == "journal" and (source["sha256"] != current["sha256"] or evening != current["evening"]):
        raise ValueError("Journal reconciliation requires the latest cloud evening")
    archive = work / "state.zip"
    state.download_file(STATE_BUCKET, source["key"], str(archive))
    if digest_file(archive) != source["sha256"]:
        raise ValueError("Paper state checksum mismatch")
    if mode == "live":
        state = Live(r2(state,STATE_BUCKET,STATE,read_bytes), current, etag, source, archive.read_bytes(), work)
    restored = work / "restored"
    count = restore(archive, restored)
    import shutil
    shutil.copytree(restored, ROOT, dirs_exist_ok=True)
    data = BASE / "japan-swing-trading/data"
    os.environ["SWING_DATA_DIR"] = str(data)
    market_context(evening, session, current)
    os.environ["PAPER_CLOUD_MARKET_MANIFEST"] = str(market_files(market, data, work, calendar_only=session != "overnight"))
    import paper_schedule
    if session != "overnight":
        from hosted_sessions import run_session
        return run_session(session, mode, evening, work, state, market, data, current, etag,
                           source, incoming_etag)
    if mode == "journal":
        payload = journal_export()
        if (journal_digest(payload) != os.environ.get("PAPER_EXPECTED_JOURNAL")
                or head(state, "latest")[1] != etag or head(state, "incoming")[1] != incoming_etag):
            raise ValueError("Journal changed before reconciliation")
        if not current["key"].startswith(STATE + "/objects/"):
            raise ValueError("Journal reconciliation cannot promote a different ledger")
        if current.get("once_outbox"):
            raise ValueError("Retry the pending journal before manual reconciliation")
        receipt = publish_journal(payload)
        print("Private journal import verified against the supplied digest", receipt["digest"],
              "ledger", current["sha256"])
        return
    if mode == "verify":
        calendar = paper_schedule.paper.paper_inputs.local_calendar()
        if not calendar:
            raise ValueError("Missing trading calendar")
        payload = journal_export()
        digest = journal_digest(payload)
        if current.get("evening") == evening and evening >= "2026-12-14":
            from paper_coverage import inspect
            report = inspect(ROOT, "overnight", evening, calendar,
                             market=Path(os.environ["PAPER_CLOUD_MARKET_MANIFEST"]))
            print("Read-only coverage", report["version"], "through", report["through"], "target",
                  report["target"], "ledger", source["sha256"], "market", report.get("market"),
                  "checked", len(report["orders_and_exits"]), "missing", list(report["missing"].values()), flush=True)
            if report["missing"] or journal_digest(journal_export()) != digest:
                raise RuntimeError("Incomplete accounts or non-repeatable journal")
        print(f"Verified {count} ledger files, {len(payload['accounts'])} accounts, {len(payload['records'])} records, {len(payload['plans'])} plans. Digest {digest}", flush=True)
        if evening == "2026-12-10" and current.get("evening") == evening and digest_file(
                Path(os.environ["PAPER_CLOUD_MARKET_MANIFEST"])) == Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[0]:
            hook = work / "clock"
            hook.mkdir()
            (hook / "sitecustomize.py").write_text(
                "import time_machine\nclock = time_machine.travel('2026-12-10T11:20:00+00:00', tick=True)\nclock.start()\n",
                encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(hook))
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "replay", evening],
                           env=env, cwd=ROOT, check=True)
        return
    status = 0
    if not retry:
        if mode=="live":
            from sector_live import MODE,stage_conditions
            if MODE!="disabled" and evening in paper_schedule.paper.paper_inputs.local_calendar():
                stage_conditions(work,market,evening)
        sys.argv = ["paper_schedule.py", "overnight"]
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
            status = paper_schedule.main(journal=lambda: {"step": "journal-export", "status": "prepared", "failed": False})
        log = ROOT / "output/paper-schedule" / evening / "overnight.json"
        if status and (not log.exists() or json.loads(log.read_bytes()).get("status") != "review"):
            raise RuntimeError("The paper job did not complete")
        if not log.exists():
            print("Market closed")
            return
        schedule = json.loads(log.read_bytes())
        schedule["paper_input"] = market_stamp(work)
        if mode=="live":
            from sector_live import isolated
            schedule["industry"]=isolated(ROOT,evening,paper_schedule.paper.paper_inputs.local_calendar(),
                                         work,market,data,"overnight",state)
        if (evening in paper_schedule.paper.paper_inputs.local_calendar()
                and current.get("session", {}).get("date") != evening):
            schedule["morning_receipt_missing"] = True
            print("No morning runner receipt. Checking settlement and reconstruction evidence.", flush=True)
        stage_log(schedule)
        if mode == "shadow":
            payload = journal_export()
            if status:
                raise RuntimeError("Shadow calculation requires review")
            print(f"Shadow calculation complete: {len(payload['accounts'])} accounts")
            return
        if dt.datetime.now(JST).date().isoformat() != evening:
            raise RuntimeError("Confirmation window elapsed")
        updated = work / "updated.zip"
        digest = capture(ROOT, updated)["sha256"]
        record = {"sha256": digest, "parent": source["sha256"], "evening": evening,
                  "last_local": incoming["sha256"] if source is incoming else current.get("last_local"),
                  "processing_complete": not status and schedule.get("coverage_complete") is True,
                  "complete": False, "schedule": schedule}
        if not record["processing_complete"]:
            status = 1
        if current.get("session", {}).get("date") == evening:
            record["session"] = current["session"]
        record["overnight_journal_pending"] = True
        record, etag = commit_snapshot(state, updated, record, etag, incoming_etag, work)
    else:
        # Repeating a sealed evening only drains its outbox. Never recalculate the orders.
        record = current
        if not record.get("overnight_journal_pending") and not any(
                s.get("journal_pending") for s in record.get("session", {}).get("stages", {}).values()):
            print("Overnight already complete")
            return
        schedule = record.get("schedule", {})
    try:
        receipt = state.deliver(record, etag, incoming_etag, journal_export(), publish_journal)
        etag = state.etag
        mark_delivered(record, receipt)
    except Exception as exc:
        print(f"journal_pending ({type(exc).__name__})", flush=True)
        raise
    if record["complete"]:
        verify_evening(record, schedule)
    store_head(state, record, etag, incoming_etag)
    print("Ledger committed and private journal verified")
    if status:
        raise RuntimeError("Completed ledger updates were saved. Some steps require review.")


def replay(evening):
    sys.path.insert(0, str(ROOT / "scripts"))
    import paper_schedule
    now = paper_schedule.paper.ledger.now()
    if now.date().isoformat() != evening or now.hour != 20:
        raise ValueError("Isolated replay clock unavailable")
    if os.environ.get("PAPER_MODE") != "verify" or not (
            os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted" or ".tmp" in ROOT.parts):
        raise ValueError("Replay requires an isolated verification workspace")
    sample = "2026-12-11"
    plans = [ROOT / "output" / book / sample / name for book, name in (
        ("paper-practical", "plan.json"), ("paper-rotation", "plan.json"),
        ("paper-legacy-shared", "plan.json"), ("paper-legacy-shared", "morning.json"),
        ("paper-idr26", "morning.json"))]
    plans.append(ROOT / "paper_runtime/earnings-max-paper-20261123/live/overnight" / (sample + ".json"))
    def decisions():
        practical, rotation, legacy, morning, disclosure, earnings = (json.loads(p.read_bytes()) for p in plans)
        # This memoization key includes local filesystem IDs. Market content hashes remain in source.inputs.
        for account in rotation["accounts"].values():
            account.get("source", {}).pop("ranking_inputs_sha256", None)
        return (practical["accounts"], rotation["accounts"], legacy["account"], morning["jg"]["rows"],
                disclosure["orders"], earnings["payload"]["reservations"])
    expected = decisions()
    for path in plans:
        path.unlink()
    sys.argv = ["paper_schedule.py", "overnight"]
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        status = paper_schedule.main(journal=lambda: {"step":"journal", "status":"prepared", "failed":False})
    log = json.loads((ROOT / "output/paper-schedule" / evening / "overnight.json").read_bytes())
    print("Replay step status", [(i, s.get("status")) for i,s in enumerate(log["steps"])], flush=True)
    if status:
        for i,s in enumerate(log["steps"]):
            if s.get("failed"):
                print("Replay step", i, "error classes", re.findall(r"\b[A-Z]\w*(?:Error|Exception)\b",
                      json.dumps(s, ensure_ascii=False))[:8])
        raise RuntimeError("Isolated replay requires review")
    if not all(path.is_file() for path in plans):
        raise RuntimeError("A next-day paper output was missing after replay")
    if decisions() != expected:
        raise RuntimeError("Recomputed next-day paper decisions differ")
    print("Isolated evening entry point verified")


if __name__ == "__main__":
    mode, evening = sys.argv[1:]
    if mode == "replay":
        replay(evening)
        sys.exit(0)
    if mode not in {"verify", "shadow", "live", "journal"}:
        raise ValueError("Invalid mode")
    with TemporaryDirectory() as directory:
        try:
            run(mode, evening, Path(directory))
        except Exception as exc:
            import traceback
            lines = [frame.lineno for frame in traceback.extract_tb(exc.__traceback__)
                     if Path(frame.filename).resolve() == Path(__file__).resolve()]
            print(f"Paper job failed ({type(exc).__name__}, runtime lines {lines})", file=sys.stderr)
            sys.exit(1)
