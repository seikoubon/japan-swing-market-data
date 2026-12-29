"""Acquisition evidence for the existing market snapshot. No extra provider calls.

Only latest.json commits data. A staged history blob becomes visible with
the exact same conditional PUT as its Clean and Raw files. No second pointer.
"""

import gzip
import json
import os
import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .lake import canonical, digest, now
from .meter import get, put

_HASH = re.compile("[0-9a-f]{64}")


def new_journal():
    return uuid4().hex


def journal_path(root, code):
    if code is not None and not re.fullmatch("[0-9a-f]{32}", code):
        raise ValueError("Invalid acquisition batch")
    return root / f".receipts-{code or 'initial'}.tmp"


def _date(value):
    if value is None:
        return None
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError("Receipt time needs an offset")
    return dt


def _code():
    sha = os.environ.get("GITHUB_SHA", "")
    if not re.fullmatch("[0-9a-f]{40,64}", sha):
        sha = None
    parts = {p.name: digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))}
    return {"git": sha, "python_sha256": digest(canonical(parts))}


class Receipt:
    """One scoped response, initially failed until all pages and validation complete."""

    def __init__(self, lake, name, method, started_at, *, scope=None, codes=None, file=None):
        self.path = journal_path(lake.root, lake.journal)
        self.key = uuid4().hex
        self.info = dict(
            dataset=name,
            method=method,
            started_at=started_at,
            received_at=None,
            saved_at=None,
            status="failed",
            raw=[],
            pages=[],
            file=file,
            scope=sorted(map(str, scope or [])),
            codes=None if codes is None else sorted(codes),
            normalized_sha256=None,
            missing_keys=0,
            grade="D",
        )
        self._append()

    def _append(self):
        with self.path.open("ab") as out:
            out.write(canonical({"id": self.key, "info": self.info}) + b"\n")

    def page(self, path, received_at, body_sha256=None):
        mark = self.info
        if received_at is not None and _date(received_at) < _date(mark["started_at"]):
            raise ValueError("Receipt before request")
        mark["raw"].append(path)
        mark["pages"].append(
            dict(
                raw=path,
                received_at=received_at,
                payload_sha256=Path(path).name.split(".")[0],
                body_sha256=body_sha256,
            )
        )
        mark.update(received_at=received_at, saved_at=now(), grade="A" if received_at else "D")
        self._append()

    def complete(self, rows, scope, missing_keys, *, status="applied"):
        from .delta import semantic_hash

        mark = self.info
        if not mark["raw"]:
            raise ValueError("No response pages")
        mark.update(
            scope=sorted(map(str, scope)),
            missing_keys=missing_keys,
            count=len(rows),
            saved_at=now(),
            status=status,
            normalized_sha256=semantic_hash(mark["dataset"], rows),
        )
        self._append()

    def identical(self):
        self.info.update(status="identical", saved_at=now())
        self._append()

    def reference(self):
        self.info.update(status="reference", saved_at=now())
        self._append()


def _receipts(storage, manifest, code):
    source = journal_path(storage.root, code)
    if not source.exists():
        return []
    batch = {}
    with source.open("rb") as f:
        for line in f:
            entry = json.loads(line)
            batch[entry["id"]] = entry["info"]
    for row in batch.values():
        row["raw_sha256"] = [manifest[p] for p in row["raw"]]
        if row["received_at"] and _date(row["received_at"]) > _date(row["saved_at"]):
            raise ValueError("Receipt after local save")
    return list(batch.values())


def _get(storage, key):
    return get(storage, key)[1]


def blob(storage, sha):
    """Read an immutable snapshot blob, checking its actual bytes."""
    if not isinstance(sha, str) or not _HASH.fullmatch(sha):
        raise ValueError("Invalid blob ID")
    data = _get(storage, "blobs/" + sha)
    if digest(data) != sha:
        raise ValueError("History blob checksum mismatch")
    return data


def create_checked(storage, key, data):
    # A duplicate, concurrent winner or lost acknowledgement is accepted
    # only on a byte-for-byte match. An unreachable object is never success.
    try:
        put(storage, key, data, IfNoneMatch="*")
    except Exception:
        if _get(storage, key) != data:
            raise ValueError("Conflicting immutable object") from None
    else:
        if _get(storage, key) != data:
            raise ValueError("Immutable object readback mismatch")


def _write(storage, *, parent, baseline, changes, receipts, state, clean_sha, source, pinned_at=None):
    payload = dict(
        schema=1,
        recorded_at=pinned_at or now(),
        parent=parent,
        baseline=baseline,
        state=state,
        changes=changes,
        receipts=receipts,
        clean_sha256=clean_sha,
        previous_snapshot=source,
        code=_code(),
    )
    data = gzip.compress(canonical(payload), mtime=0)
    sha = digest(data)
    meter = getattr(storage, "meter", None)
    if meter:
        # Exact total. Attribute the extra gzip bytes, keeping the same dictionary,
        # to the receipt list; the remainder stores the partition revision index.
        index_size = len(gzip.compress(canonical(dict(payload, receipts=[])), mtime=0))
        meter.history["blobs/" + sha] = dict(
            receipt_bytes=len(data) - index_size,
            baseline_bytes=index_size if baseline else 0,
            correction_index_bytes=0 if baseline else index_size,
        )
    create_checked(storage, "blobs/" + sha, data)
    return sha


def _clean(files):
    return {k: v for k, v in files.items() if k.startswith("clean/") and k.endswith(".parquet")}


def _read(storage, sha):
    record = json.loads(gzip.decompress(blob(storage, sha)))
    if record["schema"] != 1 or not _date(record["recorded_at"]):
        raise ValueError("Unknown history schema")
    return dict(record, version=sha)


def stage(storage, old, manifest):
    """After payload uploads, before snapshot publication. Baseline has no receipt timestamp."""
    receipts = _receipts(storage, manifest, old.get("journal"))
    before, after = _clean(old["files"]), _clean(manifest)
    parent = old.get("history")
    source = old.get("snapshot")
    if not receipts and not parent:
        return None
    if not before.keys() <= after.keys():
        raise ValueError("Lost entire Clean partition")
    prior_sha = digest(canonical(before))
    prior_state = None
    if parent:
        previous = _read(storage, parent)
        prior_state = previous["state"]
        if previous["clean_sha256"] != prior_sha:
            raise ValueError("History does not match previous Clean snapshot")
    else:
        parent = _write(
            storage,
            parent=None,
            baseline=True,
            changes={p: {"before": None, "after": sha} for p, sha in before.items()},
            receipts=[],
            state="baseline",
            clean_sha=prior_sha,
            source=source,
            pinned_at=old.get("pinned_at") or (receipts[0]["started_at"] if receipts else None),
        )
    changes = {p: {"before": before.get(p), "after": sha} for p, sha in after.items() if before.get(p) != sha}
    state_path = storage.root / "state.json"
    pending = state_path.exists() and json.loads(state_path.read_bytes()).get("incremental_pending")
    if pending and not changes:
        for receipt in receipts:
            if receipt["status"] in {"applied", "reused", "identical"}:
                receipt["status"] = "deferred"
    if not changes and not receipts and (prior_state == "pending") == bool(pending):
        return parent
    return _write(
        storage,
        parent=parent,
        baseline=False,
        changes=changes,
        receipts=receipts,
        state="pending" if pending else "published",
        clean_sha=digest(canonical(after)),
        source=source,
    )


def revisions(storage, *, version=None):
    """Newest first. Without an explicit recovery pin only the committed chain is visible."""
    if version is None:
        snapshot = json.loads(_get(storage, "latest.json"))
        version = snapshot.get("history")
        if not version:
            raise ValueError("No history in this market snapshot")
        clean = _clean(snapshot["files"])
    else:
        clean = None
    last = None
    while version:
        rec = _read(storage, version)
        if last is not None and _date(rec["recorded_at"]) > last:
            raise ValueError("History times run backwards")
        last = _date(rec["recorded_at"])
        if clean is not None:
            if digest(canonical(clean)) != rec["clean_sha256"]:
                raise ValueError("History does not match Clean snapshot")
            for path, pair in rec["changes"].items():
                if clean.get(path) != pair["after"]:
                    raise ValueError("Unexpected history transition")
                if pair["before"] is None:
                    del clean[path]
                else:
                    clean[path] = pair["before"]
        if rec["baseline"] != (rec["parent"] is None):
            raise ValueError("Missing initial snapshot")
        yield rec
        version = rec["parent"]


def repeat_evidence(storage, snapshot, receipts):
    """No mutation of latest.json for verified byte-equivalent reissues."""
    body = canonical(dict(schema=1, snapshot=snapshot, recorded_at=now(), code=_code(), receipts=receipts))
    create_checked(storage, "history/repeats/" + digest(body) + ".json", body)
