"""Checkout-only paper launcher. No provider responses or private job output in CI logs."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SCOPE = (
    ".github/paper_runner.py", ".github/paper-deps/uv.lock",
    ".github/paper-deps/pyproject.toml", ".github/workflows/paper-overnight.yml",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()


def verified():
    expected = json.loads((ROOT / ".github/paper-verified.json").read_bytes())
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD:paper")
    if (not re.fullmatch(r"[0-9a-f]{40}", head) or head != os.environ["GITHUB_SHA"]
            or os.environ["GITHUB_REF"] != "refs/heads/main"
            or os.environ["GITHUB_REPOSITORY"] != "seikoubon/japan-swing-market-data"
            or os.environ["GITHUB_EVENT_NAME"] != "workflow_dispatch"
            or os.environ["GITHUB_ACTOR"] != "seikoubon"
            or tree != expected["tree"] or git("status", "--porcelain", "--untracked-files=all",
                                           "--", "paper", ".github/paper-verified.json", *SCOPE)):
        raise ValueError("Unverified checkout")
    for name in SCOPE:
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected["files"][name]:
            raise ValueError("Unverified execution contract")
    return head, tree


def restore(home, store):
    source = ROOT / "paper"
    sys.path.insert(0, str(source))
    from resources import hydrate
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Unsupported link")
    for name in ("japan-swing-ai-research", "japan-swing-trading", "journal"):
        if (home / name).exists():
            raise ValueError("Expected fresh workspace")
    start = time.monotonic()
    stats = hydrate(source, store, "japan-swing-paper-state")
    for name in ("japan-swing-ai-research", "japan-swing-trading", "journal"):
        shutil.copytree(source / name, home / name)
    return dict(files=stats["files"], bytes=stats["bytes"], seconds=round(time.monotonic()-start, 3))


# Same JPX cash dates as paper_inputs.local_calendar and sessions.extended.
# https://www.jpx.co.jp/corporate/about-jpx/calendar/index.html
# Expire automatically. An unknown interval is never interpreted as a closure.
_HOLIDAYS = frozenset(
    "2026-12-31 2027-01-01 2027-01-11 2027-02-11 2027-02-23 2027-03-22 "
    "2027-04-29 2027-05-03 2027-05-04 2027-05-05 2027-07-19 2027-08-11 "
    "2027-09-20 2027-09-23 2027-10-11 2027-11-03 2027-11-23 2027-12-31".split())
_MARKET = "japan-swing-data"
_STATE = "japan-swing-paper-state"
_PREFIX = "paper-overnight/v1/"
_HEX = re.compile("[a-f0-9]{64}")


def _open(d):
    if not "2026-12-01" <= d.isoformat() <= "2027-12-31":
        raise ValueError("Calendar extension expired")
    return d.weekday() < 5 and d.isoformat() not in _HOLIDAYS


def interval(day, session, clock):
    from datetime import timedelta
    # prior-close needs yesterday even on a holiday. Evening needs tomorrow.
    t = clock.hour * 60 + clock.minute
    if (clock.utcoffset() != timedelta(hours=9) or day != clock.date() or
            session not in ("overnight", "morning", "late-close") or
            (session == "morning" and (day.weekday() == 6 or not 460 <= t < 540)) or
            (session == "overnight" and t < 1200) or
            (session == "late-close" and (day.weekday() >= 5 or t < 1240))):
        return None
    try:
        if _open(day) or _open(day + timedelta(days=-1 if session == "morning" else 1)):
            return None
        before = after = day
        while not _open(before):
            before -= timedelta(days=1)
        while not _open(after):
            after += timedelta(days=1)
    except ValueError:
        return None
    return before, after


def _read(s3, bucket, name):
    from contextlib import closing
    obj = s3.get_object(Bucket=bucket, Key=name)
    with closing(obj["Body"]) as stream:
        body = stream.read()
    return body, obj.get("ETag")


def _confirmed(market, day, session, clock, before, after, versions):
    from datetime import datetime, timedelta
    from tempfile import TemporaryDirectory
    morning = session == "morning" or day.weekday() == 5
    end = day - timedelta(days=int(morning))
    raw, etag = _read(market, _MARKET, "japan-swing/v1/latest.json")
    versions.append((market, _MARKET, "japan-swing/v1/latest.json", etag))
    metadata = json.loads(raw)
    stamp = datetime.fromisoformat(metadata["created_at"])
    if stamp.tzinfo is None or stamp > clock:
        return None
    local = stamp.astimezone(clock.tzinfo)
    if (metadata["version"] != 1 or local.date() != day or
            not (4 <= local.hour < 9 if morning else local.hour >= 19)):
        return None
    files = metadata["files"]

    def blob(key):
        h = files[key]
        if not _HEX.fullmatch(h):
            raise ValueError("Bad version")
        part, _ = _read(market, _MARKET, "japan-swing/v1/blobs/" + h)
        if hashlib.sha256(part).hexdigest() != h:
            raise ValueError("Digest mismatch")
        return part

    report = json.loads(blob("reports/latest.json"))
    if (report["errors"] != 0 or report["core_coverage_complete"] is not True or
            report["freshness"]["delayed"] is not False or
            report["inventory"]["prices"]["end"] != before.isoformat() or
            report["inventory"]["calendar"]["end"] != end.isoformat()):
        return None
    sys.path.insert(0, str(ROOT / "paper/japan-swing-ai-research"))
    try:
        from research_workspace import temporary_duckdb
    finally:
        sys.path.pop(0)
    with TemporaryDirectory() as tmp, temporary_duckdb(threads=1) as db:
        paths = []
        dates = [before + timedelta(days=i) for i in range((after-before).days + 1)]
        for ym in sorted({d.strftime("%Y-%m") for d in dates}):
            key = "clean/calendar/" + ym + ".parquet"
            if ym > end.strftime("%Y-%m") and key not in files:
                continue
            dest = Path(tmp) / (ym + ".parquet")
            dest.write_bytes(blob(key))
            paths.append(str(dest))
        rows = db.execute("select Date::date, HolDiv::varchar from read_parquet(?) "
                          "where Date::date between ? and ? order by 1", [paths, before, after]).fetchall()
    values = dict(rows)
    if len(values) != len(rows) or any(d not in values for d in dates if d <= end):
        return None
    for d, flag in rows:
        if flag not in (("1", "2") if _open(d) else ("0", "3")):
            return None
    return hashlib.sha256(raw).hexdigest()


def _settled(state, day, before, after, tree, versions, clock):
    from datetime import date, datetime, timedelta
    sys.path.insert(0, str(ROOT / "paper/japan-swing-ai-research/scripts"))
    try:
        from paper_coverage import COVERAGE_VERSION, problem
    finally:
        sys.path.pop(0)

    def head(name):
        key = _PREFIX + name + ".json"
        raw, etag = _read(state, _STATE, key)
        versions.append((state, _STATE, key, etag))
        return json.loads(raw)

    def timely(row, expected, start, stop):
        stamp = datetime.fromisoformat(row["jst"])
        return (stamp.utcoffset() == timedelta(hours=9) and stamp.date() == expected
                and start <= stamp.hour * 60 + stamp.minute < stop and stamp <= clock)

    cur, local = head("latest"), head("incoming")
    h = cur["sha256"]
    prior = before.isoformat()
    proof, journal, delivered = cur["evening_verified"], cur["journal_receipt"], cur["once_delivered"]
    if (not all(_HEX.fullmatch(v) for v in (h, local["sha256"], local["parent"], journal["digest"], proof["market"]))
            or local["parent"] == h or date.fromisoformat(local["evening"]) >= before or cur["evening"] != prior
            or local["key"] != "paper-shadow/v1/objects/"+local["sha256"]+".zip"
            or cur["key"] != _PREFIX+"objects/"+h+".zip" or cur["complete"] is not True
            or cur["processing_complete"] is not True or cur["overnight_journal_pending"] is not False
            or any(k in cur for k in ("once_outbox", "once_sending_until", "once_sending_claim"))
            or delivered["ledger"] != h or delivered["digest"] != journal["digest"]
            or not _HEX.fullmatch(delivered["sha256"])
            or proof["ledger"] != h or proof["journal"] != journal["digest"]
            or proof["coverage"] != COVERAGE_VERSION or journal["ledger"] != h or journal["verified"] is not True):
        return False
    # Require affirmative close coverage and the receipt for the next morning's prior-close.
    evening, stages = cur["schedule"], cur["session"]["stages"]
    coverage = evening["coverage"]
    if (evening["job"] != "overnight" or evening["status"] != "complete" or evening["coverage_complete"] is not True
            or not timely(evening, before, 1200, 1440) or evening.get("morning_receipt_missing") or evening.get("journal_pending")
            or problem(evening) or not evening["steps"] or any(map(problem, evening["steps"]))
            or coverage["version"] != COVERAGE_VERSION or coverage["missing"] != {}
            or coverage["through"] != prior or coverage["target"] != after.isoformat()
            or prior not in coverage["checked_closes"] or proof["market"] != coverage["market"]
            or cur["session"]["date"] != (before + timedelta(days=1)).isoformat() or set(stages) != {"prior-close"}):
        return False
    stage = stages["prior-close"]
    if (stage["job"] != "prior-close" or stage["status"] != "complete" or problem(stage)
            or stage["journal_pending"] is not False or any(map(problem, stage["steps"]))
            or not timely(stage, before + timedelta(days=1), 460, 500)
            or stage["paper_input"]["through"] != prior or stage["paper_input"]["target"] != prior
            or stage["paper_input"]["phase"] != "morning"
            or (cur["session"]["date"] == day.isoformat() and stage["paper_input"]["tree"] != tree)):
        return False
    if stage.get("reason") != "already_complete":
        if (stage["coverage_complete"] is not True or stage["coverage"]["missing"] != {}
                or stage["coverage"]["through"] != prior or stage["coverage"]["target"] != after.isoformat()):
            return False
    once = cur["once"]
    if (not _HEX.fullmatch(once["sha256"]) or not _HEX.fullmatch(once["base"])
            or once["key"] != _PREFIX+"events/"+once["sha256"]+".json.gz"
            or type(once["n"]) is not int or once["n"] < 1 or once["base"] != cur["parent"]):
        return False
    return all(state.head_object(Bucket=_STATE, Key=key)["ContentLength"] > 0 for key in (cur["key"], once["key"]))


def closure(market, state, day, session, clock, tree):
    """Read-only shortcut. Any uncertainty leaves normal validation and recovery in control."""
    pair = interval(day, session, clock)
    if not pair:
        return None
    versions = []
    try:
        if not _settled(state, day, *pair, tree, versions, clock):
            return None
        snapshot = _confirmed(market, day, session, clock, *pair, versions)
        if snapshot and all(tag and s.head_object(Bucket=b, Key=k)["ETag"] == tag for s,b,k,tag in versions):
            return snapshot
    except Exception:
        pass
    return None


def main():
    head, tree = verified()
    import boto3
    from datetime import date, datetime
    from zoneinfo import ZoneInfo
    day = date.fromisoformat(os.environ["PAPER_EVENING"])
    state = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"],
                         aws_access_key_id=os.environ["PAPER_STATE_ACCESS_KEY_ID"],
                         aws_secret_access_key=os.environ["PAPER_STATE_SECRET_ACCESS_KEY"])
    clock = datetime.now(ZoneInfo("Asia/Tokyo"))
    session = os.environ["PAPER_SESSION"]
    if os.environ["PAPER_MODE"] == "live" and interval(day, session, clock):
        market = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"])
        try:
            closed = closure(market, state, day, session, clock, tree)
        finally:
            market.close()
        if closed:
            print(json.dumps(dict(commit=head, tree=tree, closed=True)))
            return
    root = Path.home()
    stats = restore(root, state)
    print(json.dumps(dict(commit=head, tree=tree, preparation=stats)), flush=True)
    script = root / "japan-swing-ai-research/paper_cloud/overnight.py"
    env = dict(os.environ, PAPER_CODE_SHA=head, PAPER_TREE_SHA=tree, PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(script),
                             env["PAPER_MODE"], env["PAPER_EVENING"]], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode:
        raise RuntimeError("Isolated job failed")
    print("Paper processing completed")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Paper launch failed:", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
