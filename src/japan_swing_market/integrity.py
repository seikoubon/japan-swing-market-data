"""Pinned-market audits. Metadata is never proof of a successful byte check."""

from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date

from .lake import canonical, digest
from .meter import get

# Bump whenever target classification, byte checks or proof interpretation changes.
RULE = "market-sha256-size-v1"
CLEAN_DAYS = 7
RAW_DAYS = 28


@dataclass(frozen=True)
class Plan:
    today: date
    weekly: bool
    raw: bool
    reason: str
    sizes: dict
    clean_at: date | None = None
    raw_at: date | None = None

    @property
    def due(self):
        return self.weekly or self.raw


def evidence(files, sizes, weekly_date, raw_date):
    """Encode only sizes backed by full SHA checks. Dates are conservative JST lower bounds.

    The ordered size vector avoids repeating all SHA keys in every daily snapshot.
    The digest binds path, scope (raw/ or other), content version and all check parameters.
    """
    ordered = [sizes[key] for key in sorted(set(files.values()))]
    if not all(type(n) is int and n >= 0 for n in ordered) or raw_date > weekly_date:
        raise ValueError("Invalid audit evidence")
    proof = dict(rule=RULE, status="passed", files_sha256=digest(canonical(files)),
                 clean_days=CLEAN_DAYS, raw_days=RAW_DAYS, sizes=ordered,
                 clean_at=weekly_date.isoformat(), raw_at=raw_date.isoformat())
    proof["sha256"] = digest(canonical(proof))
    return proof


def plan(files, proof, today):
    """Fail closed for legacy manifests, edited proof, changed targets and clock rollback."""
    try:
        clean = date.fromisoformat(proof["clean_at"])
        raw = date.fromisoformat(proof["raw_at"])
        sizes = dict(zip(sorted(set(files.values())), proof["sizes"], strict=True))
        if clean > today or canonical(evidence(files, sizes, clean, raw)) != canonical(proof):
            raise ValueError("Unverified proof")
    except (KeyError, TypeError, ValueError):
        return Plan(today, True, True, "missing_or_invalid", {})
    raw_due = (today - raw).days >= RAW_DAYS
    weekly = raw_due or (today - clean).days >= CLEAN_DAYS
    reason = "raw_due" if raw_due else "weekly" if weekly else "current"
    return Plan(today, weekly, raw_due, reason, sizes, clean, raw)


def _inventory(storage, targets):
    """List all blob pages once. Count attempts separately from GET and bytes."""
    prefix = storage.key("blobs/")
    listed = {}
    tokens = set()
    kw = dict(Bucket=storage.bucket, Prefix=prefix)
    while True:
        with storage.meter.transfer("list") if storage.meter else nullcontext():
            response = storage.s3.list_objects_v2(**kw)
        for item in response.get("Contents", []):
            key = item["Key"]
            sha = key.removeprefix(prefix)
            if not key.startswith(prefix) or sha not in targets:
                continue
            n = item.get("Size")
            listed[sha] = n if sha not in listed and type(n) is int and n >= 0 else None
        if not response.get("IsTruncated"):
            return listed, len(tokens) + 1
        token = response.get("NextContinuationToken")
        if not token or token in tokens:
            raise ValueError("Invalid blob listing pagination")
        tokens.add(token)
        kw["ContinuationToken"] = token


def verify(storage, audit):
    """Verify the pinned parent before changing files. No completion is stored on failure."""
    storage.audit_ready = None
    parent = storage._marker()
    files = parent["files"]
    if audit != plan(files, parent.get("integrity"), audit.today):
        raise ValueError("Audit plan no longer matches pinned scope")
    result = dict(reason=audit.reason, weekly=audit.weekly, raw=audit.raw, list_pages=0,
                  references=len(files), objects=len(set(files.values())), metadata_only=0,
                  checked=0, rechecked=0, remote_reused=0)
    sizes = dict(audit.sizes)
    if audit.due:
        snapshot = parent["snapshot"]
        if digest(get(storage, f"snapshots/{snapshot}.json")[1]) != snapshot:
            raise ValueError("Immutable snapshot differs from pinned manifest")
        targets = set(files.values())
        listed, result["list_pages"] = _inventory(storage, targets)
        suspect = {s for s in targets if listed.get(s) is None or (s in sizes and sizes[s] != listed[s])}
        # A just-observed inventory anomaly must be challenged even after preflight.
        for sha in suspect:
            storage.remote_verified.pop(sha, None)
        required = {sha for p, sha in files.items() if audit.raw or not p.startswith("raw/")} | suspect
        result.update(checked=len(required), rechecked=len(suspect),
                      metadata_only=len(targets - required),
                      remote_reused=len(required & storage.remote_verified.keys()))
        storage.restore([p for p, sha in files.items() if sha in required], audit=True)
        for sha in required:
            sizes[sha] = storage.remote_verified[sha]
        # The GET may diagnose an inventory inconsistency, but cannot erase it.
        if listed != sizes:
            raise ValueError("Blob inventory inconsistent after mandatory SHA recheck")
    clean = audit.today if audit.weekly else audit.clean_at
    raw = audit.today if audit.raw else audit.raw_at
    storage.audit_ready = (parent["snapshot"], clean, raw, sizes)
    return result


def publication(storage, manifest):
    """Only extend coverage to changes with a verified readback in this publication."""
    if not storage.incremental or storage.audit_ready is None:
        return None
    parent, clean, raw, sizes = storage.audit_ready
    if storage._marker()["snapshot"] != parent:
        raise ValueError("Audit parent changed")
    for path, sha in manifest.items():
        if sha != storage._original.get(path) and sha not in storage.remote_verified:
            raise ValueError("Changed member lacks SHA verification")
    return evidence(manifest, sizes | storage.remote_verified, clean, raw)
