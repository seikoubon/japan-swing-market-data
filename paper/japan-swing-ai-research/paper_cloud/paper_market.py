"""Read-only paper projection of one sealed Japan market snapshot. Never mutate an R2 object."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from hashlib import sha256
import json, os, re
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from botocore.exceptions import BotoCoreError, ClientError
from r2 import MARKET_PREFIX, read_bytes
from snapshot import digest_file
from paper_requirements import required

BUCKET = "japan-swing-data"
JST = ZoneInfo("Asia/Tokyo")
SCHEMA = sha256(Path(__file__).with_name("schema.json").read_bytes()).hexdigest()
HEX = re.compile(r"[a-f0-9]{64}\Z")

# SHA of the public projection code. The input manifest and all data fingerprints remain private.
GENERATOR = "c4a92034c57189316db47e2eba2c4cfcae1e7bc3d9219c3911e987150e0ef473"
COLUMNS = {
    "prices": "AdjFactor C Code Date ExRT H L LL MktCap O UL Va Vo _observed_at".split(),
    "master": "CoName CoNameEn Code Date Mkt MktNm Mrgn MrgnNm ProdCat S17 S17Nm S33 S33Nm ScaleCat _observed_at".split(),
    "valuation": ["Date", "Code", "MktCap", "PBR"],
}


def physical_contract(selected, detail, snapshot):
    """An optional projection only changes transport. The exchange months and source pins are immutable."""
    proposed = detail.get("projection")
    if proposed is None:
        return {}, "original"
    if (not isinstance(proposed, dict) or type(proposed.get("version")) is not int
            or proposed["version"] != 1 or proposed.get("market_sha256") != snapshot
            or proposed.get("generator") != GENERATOR or not HEX.fullmatch(GENERATOR)
            or not isinstance(proposed.get("files"),dict) or not isinstance(detail.get("details"),dict)):
        return {}, "invalid"
    offered = proposed["files"]
    expected = {}
    for key, pin in detail["files"].items():
        match = re.fullmatch(r"clean/(master|prices|valuation)/(\d{4}-\d{2})\.parquet", key)
        if not match:
            continue
        group, month = match.groups()
        if group != "valuation" and month >= "2024-01":
            continue
        row = offered.get(key)
        original = detail["details"].get(key)
        allowed = [COLUMNS[group]]
        if group=="prices":
            allowed.append(COLUMNS[group][:-1]+["_mktcap_observed_at","_mktcap_row_hash","_observed_at"])
        if (not isinstance(row, dict) or set(row)!={"columns","rows","size","sha256","source_sha256"}
                or not isinstance(original, dict) or row.get("source_sha256") != pin
                or not isinstance(row.get("sha256"), str) or not HEX.fullmatch(row["sha256"])
                or row["sha256"] == pin or type(row.get("rows")) is not int or row["rows"] <= 0
                or type(original.get("rows")) is not int or original["rows"] != row["rows"]
                or type(row.get("size")) is not int or type(original.get("size")) is not int
                or not 0 < row["size"] < original["size"] or row.get("columns") not in allowed):
            return {}, "invalid"
        expected[key] = row
    if set(offered) != set(expected) or len({r["sha256"] for r in expected.values()}) != len(expected):
        return {}, "invalid"
    return {key: row for key,row in expected.items() if key in selected}, "verified"


def inspect_columns(db, path, row, month=None):
    schema = db.execute("describe select * from read_parquet(?)", [str(path)]).fetchall()
    numeric = {"AdjFactor","C","H","L","O","Va","Vo","PBR"}
    if "PBR" in row["columns"]:
        numeric.add("MktCap")
    types = ["DATE" if n=="Date" else "DOUBLE" if n in numeric else "VARCHAR" for n in row["columns"]]
    if [x[0] for x in schema] != row["columns"] or [x[1] for x in schema] != types:
        raise ValueError("Projected market columns are inconsistent")
    count, dated, first, last = db.execute(
        "select count(*), count(Date), min(Date), max(Date) from read_parquet(?)", [str(path)]).fetchone()
    if count != row["rows"] or count != dated or (month and not (str(first)[:7] == str(last)[:7] == month)):
        raise ValueError("Projected row count or month mismatch")


def code_version(*, live=False):
    code=os.getenv("PAPER_CODE_SHA","")
    tree=os.getenv("PAPER_TREE_SHA","")
    if live or code or tree:
        if not re.fullmatch("[a-f0-9]{40}",code) or not re.fullmatch("[a-f0-9]{40}",tree):
            raise ValueError("Missing verified paper revision")
    return {"code":code,"tree":tree}


def verify_same_day(current,day,*,live=True):
    identity=code_version(live=live)
    records=[]
    if current.get("evening")==day:
        records.append(current.get("schedule") or {})
    session=current.get("session") or {}
    if session.get("date")==day:
        records.extend(session.get("stages",{}).values())
    for record in records:
        if "paper_input" not in record:
            continue  # no code receipt in the pre-migration ledger
        old=record["paper_input"]
        if (not isinstance(old,dict) or not old.get("tree") or
                old["tree"]!=identity["tree"]):
            raise ValueError("Conflicting same-day paper revisions")
    return identity


def context(day, session, current):
    os.environ["PAPER_INPUT_DAY"] = date.fromisoformat(day).isoformat()
    os.environ["PAPER_INPUT_SESSION"] = session
    pins=set()
    phase="morning" if session=="morning" else "evening"
    if current.get("evening") == day and session in ("overnight", "late-close"):
        schedule=current.get("schedule") or {}
        for value in ((current.get("evening_verified") or {}).get("market"),
                      (schedule.get("coverage") or {}).get("market"),
                      (schedule.get("paper_input") or {}).get("snapshot")):
            if value:pins.add(value)
    prior=current.get("session") or {}
    if prior.get("date")==day:
        for stage in prior.get("stages",{}).values():
            row=stage.get("paper_input") or {}
            if row.get("phase")==phase and row.get("snapshot"):
                pins.add(row["snapshot"])
    if len(pins)>1 or any(not isinstance(pin,str) or not HEX.fullmatch(pin) for pin in pins):
        raise ValueError("Conflicting market receipts within the same phase")
    os.environ["PAPER_INPUT_PRIOR"] = next(iter(pins),"")


def narrow(day):
    """Only an already-confirmed next morning may omit signal warm-up history."""
    import paper_schedule as schedule
    calendar = schedule.paper.paper_inputs.local_calendar()
    if day not in calendar:
        return False
    return (schedule.record_ready(schedule.common_confirmed, day)
            and schedule.record_ready(schedule.shared_confirmed, day)
            and schedule.record_ready(schedule.catchup_complete, "prior-close", day, calendar))


def select(files, day, session, calendar_only):
    if calendar_only:
        return "calendar", {k:v for k,v in files.items() if k.startswith("clean/calendar/") or k=="state.json"}
    mode = "morning" if session == "morning" and narrow(day) else "overnight"
    from paper_requirements import active
    selected = required(files, mode, active=active(Path(__file__).resolve().parents[1]))
    from r2_cache import valid_paper_path
    if not selected or any(selected.get(k) != v for k,v in files.items() if valid_paper_path(k)):
        raise ValueError("Receipt inputs missing from paper specification")
    return mode, selected


def projection(market, snapshot, phase, target, files):
    """Compare PMD against the *exact* canonical manifest. Never trust a projected path."""
    expected = dict(version=1, target=target, phase=phase, market_sha256=snapshot, schema=SCHEMA)
    def get(key):
        return read_bytes(market, BUCKET, MARKET_PREFIX + "/" + key)[0]
    head = json.loads(get(f"paper-market/{phase}/latest.json"))
    if not isinstance(head,dict) or any(head.get(k)!=v for k,v in expected.items()):
        raise ValueError("Paper pointer does not describe current snapshot")
    h = head["sha256"]
    if not isinstance(h,str) or not HEX.fullmatch(h) or head["key"] != f"paper-market/manifests/{h}.json":
        raise ValueError("Paper projection reference is invalid")
    raw = get(head["key"])
    if sha256(raw).hexdigest() != h:
        raise ValueError("Paper projection hash mismatch")
    detail = json.loads(raw)
    if not isinstance(detail,dict) or any(detail.get(k)!=v for k,v in expected.items()):
        raise ValueError("Paper projection version mismatch")
    wanted = required(files, "overnight")
    if isinstance(detail.get("files"),dict) and "state.json" not in detail["files"]:
        wanted.pop("state.json")
    if detail.get("files") != wanted:
        raise ValueError("Incomplete or mixed paper projection")
    if detail.get("quality")!=files["reports/latest.json"] or head.get("session")!=detail.get("session"):
        raise ValueError("Paper market quality or trading date mismatch")
    return h, {**detail["files"],"state.json":files["state.json"]},detail


def check_date(stamp, day, phase):
    created = datetime.fromisoformat(stamp)
    if created.tzinfo is None:
        return False
    local = created.astimezone(JST)
    return (local.date().isoformat()==day and local<=datetime.now(JST) and
            (4<=local.hour<9 if phase=="morning" else local.hour>=19))


def direct_quality(market, files):
    pin = files["reports/latest.json"]
    raw = read_bytes(market, BUCKET, MARKET_PREFIX + "/blobs/" + pin)[0]
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Market quality record hash mismatch")
    report = json.loads(raw)
    if report["errors"] or not report["core_coverage_complete"] or report["freshness"]["delayed"]:
        raise ValueError("Incomplete canonical market quality")
    return report["inventory"]["prices"]["end"]


def checkpoint(path, target):
    data = json.loads(path.read_bytes())["incremental_update"]
    if data["end"] != target or not data.get("completed_at"):
        raise ValueError("Market update target mismatch or incomplete")


def stamp(work):
    path = work / "paper-input.json"
    return json.loads(path.read_bytes()) if path.exists() else None


def market_files(market, archive, work, *, calendar_only=False):
    from r2_cache import canonical, check_manifest
    session = os.environ["PAPER_INPUT_SESSION"]
    phase = "morning" if session == "morning" else "evening"
    day = os.environ["PAPER_INPUT_DAY"]
    target = (date.fromisoformat(day) - timedelta(days=int(phase == "morning"))).isoformat()
    old = stamp(work)
    fixed = os.getenv("PAPER_INPUT_PRIOR") or (old["snapshot"] if old else "")
    if fixed and not HEX.fullmatch(fixed):
        raise ValueError("Invalid market version in prior seal")
    key = "/snapshots/"+fixed+".json" if fixed else "/latest.json"
    raw, etag = read_bytes(market, BUCKET, MARKET_PREFIX + key)
    root = json.loads(raw)
    files = check_manifest(root)
    snapshot = sha256(raw).hexdigest()
    fresh = check_date(root["created_at"], day, phase)
    if (fixed and fixed != snapshot) or (old and old["snapshot"]!=snapshot):
        raise ValueError("A fixed market version changed within one paper session")
    mode, selected = select(files, day, session, calendar_only)
    try:
        logical, available, detail = projection(market,snapshot,phase,target,files)
        if not fresh and not (phase=="morning" and check_date(root["created_at"],target,"evening")
                              and check_date(detail["created_at"],day,phase)):
            raise ValueError("Unverified publication window")
        last_session = detail["session"]
        if any(available.get(k)!=v for k,v in selected.items()):
            raise ValueError("Undeclared projection input")
        source = "paper-market"
    except (ClientError,BotoCoreError,ValueError,KeyError,TypeError,OSError) as exc:
        # Canonical fallback only, same snapshot and same reduced projection. Never restore raw.
        if not fresh:
            raise ValueError("Missing proof of requested market update") from exc
        last_session = direct_quality(market, files)
        source = "canonical:" + type(exc).__name__
        logical = sha256(canonical(selected)).hexdigest()
        print("Paper projection unavailable. Using checked canonical subset.", source, flush=True)
    if not selected or "state.json" not in selected or any(files.get(k)!=v for k,v in selected.items()):
        raise ValueError("Projection includes unknown or changed objects")
    marker = archive / ".remote.json"
    prior = json.loads(marker.read_bytes()) if marker.exists() else {}
    previous = prior.get("materialized", {})
    if previous and not old:
        raise ValueError("Unpinned input cache")
    if set(previous) - set(selected):
        # A prior stage loaded a wider selection. Retain its still-pinned history.
        for key in previous:
            if key not in files or prior["files"].get(key)!=files[key]:
                raise ValueError("Unexpected stale market file")
            selected.setdefault(key,files[key])
    compact, transport = physical_contract(selected, detail if source=="paper-market" else {}, snapshot)
    if old and old.get("mode") != "calendar" and not old.get("projected_files"):
        compact, transport = {}, "original"
    physical = {key:compact[key]["sha256"] if key in compact else h for key,h in selected.items()}
    if any(physical.get(key)!=dig for key,dig in previous.items()):
        raise ValueError("Physical input version changed within the same paper session")
    columns = {row["sha256"]:row for row in compact.values()}
    if set(columns) & set(selected.values()):
        raise ValueError("Projected and original object names overlap")
    attempts = []
    local = {}
    with TemporaryDirectory(dir=archive.parent) as tmp:
        folder = Path(tmp)
        def transfer(objects):
            changed = {}
            for key,dig in objects.items():
                path = archive / key
                if previous.get(key)==dig and path.is_file() and digest_file(path)==dig:
                    local[dig]=path
                else:
                    changed[key]=dig
            def download(dig):
                path = folder/dig
                projected = dig in columns
                name = f"paper-market/columns/{dig}.parquet" if projected else f"blobs/{dig}"
                try:
                    market.download_file(BUCKET, f"{MARKET_PREFIX}/{name}", str(path))
                    if digest_file(path)!=dig or (projected and path.stat().st_size!=columns[dig]["size"]):
                        raise ValueError("Market input checksum or length mismatch")
                    local[dig]=path
                finally:
                    attempts.append(path.stat().st_size if path.is_file() else 0)
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(download, sorted(set(changed.values())-local.keys())))
            return changed
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        try:
            from research_workspace import temporary_duckdb
        finally:
            sys.path.pop(0)
        import duckdb
        with temporary_duckdb(threads=1) as db:
            changed = transfer({key:h for key,h in physical.items() if key not in compact})
            if compact:
                try:
                    pending = transfer({key:physical[key] for key in compact})
                    for key,row in compact.items():
                        inspect_columns(db,local[physical[key]],row,Path(key).stem)
                    changed.update(pending)
                except (OSError,ValueError,ClientError,BotoCoreError,duckdb.Error) as exc:
                    if old and old.get("projected_files"):
                        raise ValueError("Cannot replace already pinned projected data") from exc
                    changed.update(transfer({key:selected[key] for key in compact}))
                    physical = selected.copy()
                    compact, transport = {}, "recovered"
                    print("Reverted to original checked inputs.",type(exc).__name__,flush=True)
            state = files["state.json"]
            checkpoint(local[state], target)
            paths=[str(local[h]) for k,h in selected.items() if k.startswith("clean/calendar/")]
            through = db.execute("select max(Date) from read_parquet(?) where Date<=? and HolDiv in ('1','2')",
                                 [paths,target]).fetchone()[0]
        if str(through)!=last_session:
            raise ValueError("Market session differs from exchange calendar")
        required(files, "overnight", through=last_session)
        # Materialized files are immutable for the entire isolated runner.
        import shutil
        for key,dig in changed.items():
            path = archive/key
            path.parent.mkdir(parents=True,exist_ok=True)
            staged = folder/"materialized"
            source_path = local.get(dig,folder/dig)
            try:
                os.link(source_path, staged)
            except OSError:
                shutil.copyfile(source_path, staged)
            staged.replace(path)
    # Source receipts are never rewritten to a projected hash. Keep the checked local identity separately.
    marker.write_bytes(canonical({"etag":etag, "files":selected if calendar_only else files, "materialized":physical}))
    pin = work/"market.json"
    pin.write_bytes(raw)
    size = sum(attempts)
    info = dict(**code_version(),phase=phase, target=target, through=last_session, snapshot=snapshot, projection=logical, schema=SCHEMA,
                source=source, mode=mode, selected=sha256(canonical(selected)).hexdigest(),
                physical=sha256(canonical(physical)).hexdigest(),transport=transport,projected_files=len(compact),
                generator=GENERATOR if compact else None,paths=len(selected), fetches=len(attempts), bytes=size)
    (work/"paper-input.json").write_bytes(canonical(info))
    print("Paper market projection verified", mode, len(selected), "files", len(attempts), "reads", size, "bytes",flush=True)
    return pin
