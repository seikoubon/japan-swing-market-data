"""Publish immutable subsets of a validated snapshot without copying its data.

The schedule and private requirements are configured by the caller. Only the
phase pointer is mutable. A consumer must also verify the pinned market hash,
target and requirements before resolving any source blobs.
"""
from datetime import date
import gzip
import json
import os
from pathlib import Path
import re

from botocore.exceptions import ClientError

from .catalog import DATASETS
from .lake import canonical, digest, now
from .meter import get, put
from .partial_quality import CACHE

ROOT = "paper-market"
REPORT = "reports/latest.json"


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Missing or invalid snapshot digest")
    return value


def _checked(storage, path, sha):
    """Reuse the caller's verified local file, never accept a stale version."""
    local = storage.root / path
    data = local.read_bytes() if local.is_file() else get(storage, "blobs/" + _sha(sha))[1]
    if digest(data) != sha:
        raise ValueError("Snapshot member failed validation")
    return data


def _month(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}", value):
        raise ValueError("Expected calendar month")
    day = date.fromisoformat(value + "-01")
    return day.year * 12 + day.month


def select(files, inventory, spec, target):
    """Require all requested monthly files; preserve exact source byte identity."""
    jobs = spec.get("strategies")
    if (spec.get("version") != 1 or not isinstance(jobs, list) or not jobs
            or not all(isinstance(x, str) and x.strip() for x in jobs)
            or len(set(jobs)) != len(jobs) or not spec.get("datasets")):
        raise ValueError("Invalid or empty input contract")
    through = _month(target[:7])
    chosen = {}
    for name, rule in spec["datasets"].items():
        if name not in DATASETS or rule.get("columns") != "*" or type(rule.get("required")) is not bool:
            raise ValueError("Unrecognized dataset requirement")
        duration = rule["months"]
        if duration != "all" and (type(duration) is not int or duration <= 0):
            raise ValueError("Invalid history interval")
        if not inventory.get(name, {}).get("rows"):
            if rule["required"]:
                raise ValueError("Required source was not validated")
            continue
        first = _month(inventory[name]["start"][:7])
        last = min(through, _month(inventory[name]["end"][:7]))
        if "start" in rule:
            floor = _month(rule["start"])
        else:
            floor = first if duration == "all" else through - duration + 1
        if first > floor and rule["required"]:
            raise ValueError("Insufficient requested history")
        first = max(first, floor)
        if first > last and rule["required"]:
            raise ValueError("Missing target history")
        for month in range(first, last + 1):
            year, offset = divmod(month - 1, 12)
            path = f"clean/{name}/{year:04}-{offset + 1:02}.parquet"
            if path not in files:
                raise ValueError("Missing intermediate source partition")
            chosen[path] = _sha(files[path])
    if not chosen:
        raise ValueError("Empty input selection")
    return chosen


def _previous(storage, pointer):
    try:
        meta, data = get(storage, pointer)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"NoSuchKey", "404"}:
            return None, None
        raise
    prior = json.loads(data)
    if prior["key"] != f"{ROOT}/manifests/{_sha(prior['sha256'])}.json":
        raise ValueError("Invalid preceding manifest path")
    return meta["ETag"], prior


def _confirm(storage, key, raw, condition):
    """Recover a lost acknowledgement only if the exact bytes are readable."""
    try:
        put(storage, key, raw, **condition)
    except Exception as exc:
        if get(storage, key)[1] != raw:
            raise RuntimeError("Dataset publication conflict") from exc
    if get(storage, key)[1] != raw:
        raise ValueError("Dataset publication readback mismatch")


def _verify_source(storage, snapshot):
    meta, raw = get(storage, "latest.json")
    sha = _sha(snapshot["snapshot"])
    doc = json.loads(raw)
    if (digest(raw) != sha or meta["ETag"] != snapshot["etag"]
            or doc["files"] != snapshot["files"] or doc.get("history") != snapshot.get("history")):
        raise ValueError("Market epoch changed")
    return sha


def publish(storage, snapshot, target, phase, *, schema_sha=None, expected=None, columns=True):
    """Call only after market validation, including on unchanged eligible runs."""
    schema_sha = schema_sha or os.environ.get("PAPER_MARKET_SCHEMA_SHA256")
    if not schema_sha:
        return {"status": "disabled"}
    if phase not in ("evening", "morning") or date.fromisoformat(target).isoformat() != target:
        raise ValueError("Invalid publication boundary")
    raw = get(storage, f"{ROOT}/schema/{_sha(schema_sha)}.json")[1]
    if digest(raw) != schema_sha:
        raise ValueError("Input contract digest mismatch")
    spec = json.loads(raw)
    key = f"{ROOT}/{phase}/latest.json"
    etag, prior = _previous(storage, key)
    if prior and (prior["target"] > target or prior["phase"] != phase):
        raise ValueError("Stale publication or crossed phases")
    source = _verify_source(storage, snapshot)
    files = snapshot["files"]
    report = json.loads(_checked(storage, REPORT, files[REPORT]))
    if report["errors"] or not report["core_coverage_complete"] or report.get("freshness", {}).get("delayed"):
        raise ValueError("Incomplete source quality")
    # Only a calendar-verified session supplied by the updater permits a
    # difference between the civil reporting date and the final trading day.
    expected = target if expected is None else expected
    if (date.fromisoformat(expected).isoformat() != expected or expected > target
            or report["inventory"]["prices"]["end"] != expected):
        raise ValueError("Wrong market session for publication")
    chosen = select(files, report["inventory"], spec, target)
    parts = json.loads(gzip.decompress(_checked(storage, CACHE, files[CACHE])))["parts"]
    details = {}
    for path, sha in chosen.items():
        part = parts[path]
        if part["sha256"] != sha or part["errors"] or part["rows"] < 0 or part["size"] <= 0:
            raise ValueError("Unverified source partition")
        details[path] = {"rows": part["rows"], "size": part["size"]}
    stamp = dict(version=1, phase=phase, market_sha256=source, target=target, schema=schema_sha,
                 session=expected)
    generator = digest(Path(__file__).read_bytes())
    info = dict(files=len(chosen), data_bytes=sum(v["size"] for v in details.values()),
                rows=sum(v["rows"] for v in details.values()), copied_data_bytes=0)
    manifest = dict(**stamp, files=chosen, strategies=spec["strategies"], details=details, generator=generator,
                    quality=files[REPORT], checks=files[CACHE], history=snapshot.get("history"))
    doc = None
    if prior and all(prior.get(k) == v for k, v in stamp.items()):
        saved = get(storage, prior["key"])[1]
        if digest(saved) != prior["sha256"]:
            raise ValueError("Corrupt dataset manifest")
        doc = json.loads(saved)
        doc.pop("created_at")
    if columns:
        from .column_publish import attach

        attach(storage, manifest, prior, doc, info)
    if doc == manifest:
        return dict(status="unchanged", **info, bytes_written=info["copied_data_bytes"])
    encoded = canonical(dict(**manifest, created_at=now()))
    path = f"{ROOT}/manifests/{digest(encoded)}.json"
    _confirm(storage, path, encoded, {"IfNoneMatch": "*"})
    pointer = canonical(dict(**stamp, key=path, sha256=digest(encoded)))
    _verify_source(storage, snapshot)
    _confirm(storage, key, pointer, {"IfMatch": etag} if etag else {"IfNoneMatch": "*"})
    _verify_source(storage, snapshot)
    return dict(status="published", **info, bytes_written=len(encoded) + len(pointer) + info["copied_data_bytes"])
