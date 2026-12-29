"""Optional, bounded paper projections. A missing seed never triggers a full rebuild."""
import json
from concurrent.futures import ThreadPoolExecutor

from botocore.exceptions import ClientError
import pyarrow as pa
import pyarrow.parquet as pq

from . import paper_columns as col
from . import paper_market as pm
from .lake import digest

SEED = f"{col.ROOT}/{col.GENERATOR}/seed.json"
MAX_CHANGES = 4
MAX_INPUT = 32 * 1024**2


def _load(storage, pointer, prefix):
    sha = pm._sha(pointer["sha256"])
    key = f"{prefix}/{sha}.json"
    if pointer["key"] != key:
        raise ValueError("Unexpected immutable manifest location")
    raw = pm.get(storage, key)[1]
    if digest(raw) != sha:
        raise ValueError("Invalid immutable manifest checksum")
    return json.loads(raw)


def _approved(projection):
    return (isinstance(projection, dict) and type(projection.get("version")) is int and projection["version"] == 1
            and projection.get("generator") == col.GENERATOR
            and isinstance(projection.get("market_sha256"), str)
            and col.HEX.fullmatch(projection["market_sha256"])
            and isinstance(projection.get("files"), dict))


def _prior(storage, pointer, doc=None):
    if not pointer:
        return {}
    if doc is None:
        doc = _load(storage, pointer, f"{pm.ROOT}/manifests")
    derived = doc.get("projection")
    if not _approved(derived):
        return {}
    if (derived["market_sha256"] != doc["market_sha256"]
            or any(doc[k] != pointer[k] for k in ("market_sha256", "schema", "target", "phase", "session"))):
        raise ValueError("Crossed projection snapshot")
    return {path: entry for path, entry in derived["files"].items()
            if path in doc["files"] and col.valid(path, doc["files"][path], entry, doc["details"][path])}


def _attach(storage, manifest, prior, doc, info):
    pending = {p: sha for p, sha in manifest["files"].items() if col.eligible(p)}
    if not pending:
        return "disabled"
    try:
        seed_pointer = json.loads(pm.get(storage, SEED)[1])
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"NoSuchKey", "404"}:
            return "disabled"
        raise
    if seed_pointer["key"] != f"{col.ROOT}/seeds/{pm._sha(seed_pointer['sha256'])}.json":
        raise ValueError("Invalid seed reference")
    mapping = {}
    details = manifest["details"]
    if any(type(details[p]["rows"]) is not int or details[p]["rows"] <= 0
           or type(details[p]["size"]) is not int for p in pending):
        raise ValueError("Invalid original projection details")
    known = set()

    def reuse(previous):
        for path, sha in list(pending.items()):
            record = previous.get(path)
            if isinstance(record, dict) and isinstance(record.get("sha256"), str):
                known.add((path, record["sha256"]))
            if col.valid(path, sha, record, details[path]):
                mapping[path] = record
                del pending[path]

    reuse(_prior(storage, prior, doc))
    if pending:
        alternate = "morning" if manifest["phase"] == "evening" else "evening"
        _, other = pm._previous(storage, f"{pm.ROOT}/{alternate}/latest.json")
        reuse(_prior(storage, other))
    if pending:
        seed = _load(storage, seed_pointer, f"{col.ROOT}/seeds")
        if not _approved(seed):
            raise ValueError("Unknown projection seed")
        reuse(seed["files"])
    if len(pending) > MAX_CHANGES or sum(details[p]["size"] for p in pending) > MAX_INPUT:
        return "reseed"
    # Never fetch the historical source for an unchanged month. Changed files
    # are usually already present in the validated update staging directory.
    writes = {}
    for path, sha in pending.items():
        payload = pm._checked(storage, path, sha)
        record, body = col.project(path, sha, payload, details[path])
        mapping[path] = record
        if (path, record["sha256"]) not in known:
            writes[col.key(record["sha256"])] = body
    if len({entry["sha256"] for entry in mapping.values()}) != len(mapping):
        raise ValueError("Ambiguous projected partition")
    for key, body in writes.items():
        pm._confirm(storage, key, body, {"IfNoneMatch": "*"})
        info["copied_data_bytes"] += len(body)
    manifest["projection"] = col.manifest(manifest["market_sha256"], mapping)
    return "ready"


def attach(storage, manifest, prior, doc, info):
    """A rejected optimization leaves the canonical, same-epoch selection intact."""
    weekly = getattr(storage, "full_reason", None) == "weekly_integrity"
    try:
        info["column_status"] = _attach(storage, manifest, prior, doc, info)
        if "projection" in manifest:
            if weekly:
                proof = check_projection(storage, manifest, manifest["market_sha256"], manifest["files"])
                manifest["column_audit"] = dict(status="passed", **proof)
            elif doc and doc.get("projection") == manifest["projection"] and "column_audit" in doc:
                manifest["column_audit"] = doc["column_audit"]
    except Exception as exc:
        manifest.pop("projection", None)
        info["column_status"] = "fallback"
        info["column_error"] = type(exc).__name__
        if weekly:
            manifest["column_audit"] = {"status": "failed"}


def check_projection(storage, manifest, market_sha256, files):
    """Explicit full audit only. The caller verifies the PMD checksum and pins both manifests."""
    projection = manifest.get("projection")
    if (not _approved(projection) or projection["market_sha256"] != pm._sha(market_sha256)
            or manifest["market_sha256"] != market_sha256):
        raise ValueError("Missing or unbound projection")
    selection = manifest["files"]
    expected = {p for p in selection if col.eligible(p)}
    if not expected or set(projection["files"]) != expected:
        raise ValueError("Incomplete projection")
    if len({entry["sha256"] for entry in projection["files"].values()}) != len(expected):
        raise ValueError("Ambiguous projected partition")

    def verify(path):
        sha = selection[path]
        entry = projection["files"][path]
        detail = manifest["details"][path]
        if (files.get(path) != sha or type(detail.get("rows")) is not int or detail["rows"] <= 0
                or type(detail.get("size")) is not int or not col.valid(path, sha, entry, detail)):
            raise ValueError("Unbound projected member")
        raw = pm._checked(storage, path, sha)
        blob = pm.get(storage, col.key(entry["sha256"]))[1]
        if (len(raw) != detail["size"] or len(blob) != entry["size"]
                or digest(blob) != entry["sha256"]):
            raise ValueError("Projected member checksum mismatch")
        base = pq.read_table(pa.BufferReader(raw), use_threads=False)
        result = pq.read_table(pa.BufferReader(blob), use_threads=False)
        columns = entry["columns"]
        if not path.startswith("clean/valuation/") and (
            "_row_hash" not in base.column_names or [c for c in base.column_names if c != "_row_hash"] != columns
        ):
            raise ValueError("Projection omitted a required field")
        selected = base.select(columns).replace_schema_metadata(None)
        if result.num_rows != entry["rows"] or not result.equals(selected, check_metadata=True):
            raise ValueError("Projected member differs from source")
        return len(blob), result.num_rows

    # Use the existing client pool. Cap concurrency to bound decoded monthly table memory.
    workers = min(4, max(1, getattr(storage, "workers", 4)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(verify, sorted(expected)))
    size = sum(v[0] for v in values)
    rows = sum(v[1] for v in values)
    return dict(files=len(expected), bytes=size, rows=rows)
