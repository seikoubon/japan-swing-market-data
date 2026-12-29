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


def weekend(market, day, clock):
    """Saturday has no evening market job. Require positive proof of both closures."""
    from datetime import timedelta, datetime
    from tempfile import TemporaryDirectory
    from contextlib import closing
    sys.path.insert(0, str(ROOT / "paper/japan-swing-ai-research"))
    from research_workspace import temporary_duckdb

    def read(key):
        obj = market.get_object(Bucket="japan-swing-data", Key="japan-swing/v1/" + key)
        with closing(obj["Body"]) as stream:
            return stream.read()

    if day != clock.date() or day.weekday() != 5 or clock.hour < 20:
        raise ValueError("Unexpected closure check")
    raw = read("latest.json")
    metadata = json.loads(raw)
    stamp = datetime.fromisoformat(metadata["created_at"])
    if stamp.tzinfo is None or stamp > clock or stamp.astimezone(clock.tzinfo).date() != day:
        raise ValueError("Missing Saturday market receipt")
    adjacent = day + timedelta(days=1)
    friday = day - timedelta(days=1)
    with TemporaryDirectory() as tmp, temporary_duckdb(threads=1) as db:
        paths = []
        for ym in sorted({d.strftime("%Y-%m") for d in (friday, day, adjacent)}):
            if ym != friday.strftime("%Y-%m") and "clean/calendar/" + ym + ".parquet" not in metadata["files"]:
                continue
            h = metadata["files"]["clean/calendar/" + ym + ".parquet"]
            if not re.fullmatch("[0-9a-f]{64}", h):
                raise ValueError("Invalid calendar version")
            part = read("blobs/" + h)
            if hashlib.sha256(part).hexdigest() != h:
                raise ValueError("Calendar mismatch")
            dest = Path(tmp) / (ym + ".parquet")
            dest.write_bytes(part)
            paths.append(str(dest))
        rows = db.execute("select Date::date, HolDiv::varchar from read_parquet(?) "
                          "where Date::date between ? and ? order by 1", [paths, friday, adjacent]).fetchall()
    # The 04:00 job receives a calendar through Friday. For later dates apply
    # the same weekend exclusion as extended() in the paper session calendar.
    if (not rows or rows[0][0] != friday or rows[0][1] not in ("0", "1", "2", "3")
            or len(dict(rows)) != len(rows) or day.year > 2027
            or any(v not in ("0", "3") or d.weekday() < 5 for d, v in rows[1:])
            or adjacent.weekday() != 6):
        raise ValueError("Weekend closure unconfirmed")
    return hashlib.sha256(raw).hexdigest()


def main():
    head, tree = verified()
    import boto3
    from datetime import date, datetime
    from zoneinfo import ZoneInfo
    day = date.fromisoformat(os.environ["PAPER_EVENING"])
    if (os.environ["PAPER_MODE"] == "live" and os.environ["PAPER_SESSION"] == "overnight"
            and day.weekday() == 5):
        market = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"])
        closed = weekend(market, day, datetime.now(ZoneInfo("Asia/Tokyo")))
        print(json.dumps(dict(commit=head, tree=tree, closed=True, market=closed)))
        return
    state = boto3.client("s3", region_name="auto", endpoint_url=os.environ["SWING_S3_ENDPOINT"],
                         aws_access_key_id=os.environ["PAPER_STATE_ACCESS_KEY_ID"],
                         aws_secret_access_key=os.environ["PAPER_STATE_SECRET_ACCESS_KEY"])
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
