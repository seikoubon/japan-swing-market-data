"""Read-only monthly revision replay. No network calls except storage reads.

Inputs are Lake.normalize rows, never values from an unverified API response.
Raw evidence and market values are deliberately distinct.
"""

import csv
import gzip
import hashlib
import io
import json
import re
from datetime import UTC, date, datetime

import pyarrow.parquet as pq

from .catalog import DATASETS, is_numeric
from .lake import digest, normalize, preserve_listed_caps

_TRANSPORT = {"_observed_at", "_row_hash", "_mktcap_row_hash", "_mktcap_observed_at"}
_PUBLISHED = {"DiscDate", "DiscTime", "PubDate", "PubTime", "PublishedAt", "CorrectedAt"}


def _values(name, row):
    return {k: v for k, v in row.items() if k not in _TRANSPORT or k in DATASETS[name].keys}


def semantic_hash(name, rows):
    """Format v1. Multiset, preserving missing key vs explicit null. Input already normalized."""

    def encode(row):
        return json.dumps(
            _values(name, row),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=date.isoformat,
        ).encode()

    h = hashlib.sha256(f"v1/{name}\n".encode())
    for part in sorted(hashlib.sha256(encode(r)).digest() for r in rows):
        h.update(part)
    return h.hexdigest()


def _index(name, rows):
    index = {}
    for row in rows:
        key = tuple(row[k] for k in DATASETS[name].keys)
        if None in key or "" in key or (key in index and _values(name, index[key]) != _values(name, row)):
            raise ValueError("missing or conflicting key")
        index[key] = row
    return index


def changes(name, before, after, *, deletions=(), stage=None):
    """Compare equal scopes. Only separately evidenced deletions may be confirmed.

    stage is a provider-supported stage tag, not an inference from release hour.
    """
    if stage not in {None, "preliminary", "final"}:
        raise ValueError("unknown stage")
    old, new = _index(name, before), _index(name, after)
    deletions = set(deletions)
    if not deletions.issubset(old.keys() - new.keys()):
        raise ValueError("invalid deletion scope")
    result = []
    for key in sorted(old.keys() | new.keys()):
        left, right = old.get(key), new.get(key)
        a, b = _values(name, left or {}), _values(name, right or {})
        kinds = set()
        if left is None:
            kinds.add("new")
        elif right is None:
            kinds.add("deleted" if key in deletions else "missing_unconfirmed")
        elif a == b:
            if stage is None:
                continue
            kinds.add("identical")
        else:
            if a.keys() - b.keys():
                kinds.add("column_removed")
            if b.keys() - a.keys():
                kinds.add("column_added")
            for k in a.keys() & b.keys():
                if a[k] == b[k]:
                    continue
                if b[k] is None:
                    kinds.add("became_null")
                elif a[k] is None:
                    kinds.add("filled")
                elif is_numeric(name, k) or k == "MktCap":
                    kinds.add("numeric")
                if k in _PUBLISHED:
                    kinds.add("publication")
                if k == "AdjFactor":
                    kinds.add("factor")
                elif k.startswith("Adj"):
                    kinds.add("adjusted")
            if name == "master":
                kinds.add("master")
        if stage and right is not None:
            kinds.add(stage)
        fields = sorted((a.keys() ^ b.keys()) | {k for k in a.keys() & b.keys() if a[k] != b[k]})
        result.append(
            dict(key=key, kinds=sorted(kinds or {"changed"}), columns=fields, before=left, after=right)
        )
    return result


def delivery(before, after):
    """Contrast unmodified gzip CSV bytes of two full source payloads (not Lake envelope)."""

    def parse(data):
        body = gzip.decompress(data)
        reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig"), newline=""))
        fields = reader.fieldnames
        rows = list(reader)
        if (
            not fields
            or len(set(fields)) != len(fields)
            or any(None in r or None in r.values() for r in rows)
        ):
            raise ValueError("invalid CSV")
        return body, fields, rows

    a, x, r = parse(before)
    b, y, s = parse(after)
    if before == after:
        return "identical"
    if a == b:
        return "compression_only"
    if x != y and set(x) == set(y) and r == s:
        return "column_order"
    if not s:
        return "empty"
    return "compare_values"


def _at(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("aware timestamp required")
    return value.astimezone(UTC)


def _check(name, month):
    if name not in DATASETS or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError("expected catalog dataset and YYYY-MM")
    return f"clean/{name}/{month}.parquet"


def _monthly(storage, name, month, sha):
    from .vintage import blob

    rows = pq.ParquetFile(io.BytesIO(blob(storage, sha))).read().to_pylist()
    if any(str(r[DATASETS[name].date])[:7] != month for r in rows):
        raise ValueError("rows outside monthly scope")
    return rows


def _records(storage, receipt):
    """Reapply normalization, not current query logic. Stop if quarantine or code changed."""
    from .vintage import blob

    name = receipt["dataset"]
    raw = []
    for ref, sha in zip(receipt["raw"], receipt["raw_sha256"], strict=True):
        payload = gzip.decompress(blob(storage, sha))
        prefix = f"raw/{name}/{digest(payload)}"
        if ref == prefix + ".json.gz":
            raw.extend(json.loads(payload)["data"])
        elif ref == prefix + ".csv-gzip.gz":
            csv_rows = csv.DictReader(io.StringIO(gzip.decompress(payload).decode("utf-8-sig"), newline=""))
            if not csv_rows.fieldnames or len(set(csv_rows.fieldnames)) != len(csv_rows.fieldnames):
                raise ValueError("invalid CSV header")
            raw.extend(csv_rows)
        else:
            raise ValueError("Raw archive identity mismatch")
    if receipt["status"] == "identical":
        return []
    rows = normalize(name, raw, receipt["started_at"])
    days = set(receipt["scope"])
    rows = [r for r in rows if str(r[DATASETS[name].date]) in days]
    if receipt.get("codes") is not None and any(r.get("Code") not in receipt["codes"] for r in rows):
        raise ValueError("Raw security outside scope")
    if semantic_hash(name, rows) != receipt["normalized_sha256"]:
        # These two tables can have quarantined rows. Repeat only the deterministic exclusion,
        # without writing a second quarantine or trusting arbitrary records from Raw.
        if name == "financials":
            from .quality import check_rows

            rows = [
                r
                for r in rows
                if {i["check"] for i in check_rows(name, [r]) if i["severity"] == "error"}
                != {"financial_period_after_disclosure"}
            ]
        elif name == "earnings_dates":
            hashes = {}
            for r in rows:
                k = tuple(r[col] for col in DATASETS[name].keys)
                hashes.setdefault(k, set()).add(r["_row_hash"])
            rows = [r for r in rows if len(hashes[tuple(r[col] for col in DATASETS[name].keys)]) == 1]
        if semantic_hash(name, rows) != receipt["normalized_sha256"]:
            raise ValueError("normalized hash mismatch: inspect original code and exclusions")
    return rows


def _for_month(rev, name, month):
    for r in rev["receipts"]:
        if r["dataset"] == name and (not r["scope"] or any(d[:7] == month for d in r["scope"])):
            yield r


def _chain(storage, name, month):
    from .vintage import revisions

    path = _check(name, month)
    # Do not retain unrelated long-term partition and request metadata.
    chain = []
    accepted = None
    for rev in revisions(storage):
        brief = {k: v for k, v in rev.items() if k not in {"changes", "receipts"}}
        if rev["state"] == "published":
            accepted = rev["recorded_at"]
        elif rev["state"] == "pending":
            brief["recovered_at"] = accepted
        elif rev["state"] != "baseline":
            raise ValueError("unrecognized revision state")
        brief["receipts"] = list(_for_month(rev, name, month))
        brief["partition"] = rev["changes"].get(path)
        if brief["partition"] or brief["receipts"] or rev["baseline"]:
            chain.append(brief)
    if not chain or not chain[-1]["baseline"]:
        raise ValueError("missing baseline")
    return reversed(chain)


def history(storage, name, month):
    """Chronological monthly changes, including unconfirmed disappearances and failed attempts."""
    previous = []
    for rev in _chain(storage, name, month):
        if rev["partition"]:
            current = _monthly(storage, name, month, rev["partition"]["after"])
            diff = changes(name, previous, current)
            previous = current
        else:
            diff = []
        yield {**rev, "changes": diff}


def _events(storage, name, month, cutoff):
    for rev in _chain(storage, name, month):
        if rev["baseline"]:
            stamp = _at(rev["recorded_at"])
            if cutoff is None or stamp < cutoff:
                rows = _monthly(storage, name, month, rev["partition"]["after"]) if rev["partition"] else []
                yield rev, None, stamp, rows
            continue
        for r in rev["receipts"]:
            if r["status"] in {"failed", "deferred"} or (
                r["status"] == "identical" and r.get("received_at") is None
            ):
                continue
            if r["status"] not in {"applied", "reused", "identical"}:
                raise ValueError("unexpected receipt status")
            stamp = _at(r["saved_at"] if r["status"] == "reused" else r["received_at"])
            if cutoff is not None and stamp >= cutoff:
                continue
            if not _at(r["started_at"]) <= stamp <= _at(r["saved_at"]) <= _at(rev["recorded_at"]):
                raise ValueError("invalid receipt chronology")
            rows = [row for row in _records(storage, r) if str(row[DATASETS[name].date])[:7] == month]
            yield {**rev, "receipts": [r]}, r, stamp, rows


def observations(storage, name, month, *, cutoff=None):
    """Raw scoped observations, in application order. Never use failed responses as corrections."""
    seen = {}
    when = _at(cutoff) if cutoff is not None else None
    for rev, r, stamp, rows in _events(storage, name, month, when):
        if r is None:
            seen = _index(name, rows)
            yield {**rev, "receipt": None, "changes": changes(name, [], rows)}
            continue
        days = set(r["scope"])
        codes = r.get("codes")
        scoped = [
            row
            for row in seen.values()
            if str(row[DATASETS[name].date]) in days and (codes is None or row.get("Code") in codes)
        ]
        identical = r["status"] == "identical"
        diff = [] if identical else changes(name, scoped, rows, stage=r.get("stage"))
        seen.update(_index(name, rows))
        yield {**rev, "receipt": r, "changes": diff, "observed_at": stamp}


def _snapshot(storage, name, month, version):
    from .vintage import revisions

    path = _check(name, month)
    found = False
    for rev in revisions(storage):
        if not found:
            if version is not None and rev["version"] != version:
                continue
            if rev["state"] == "pending":
                if version is not None:
                    raise ValueError("unpublished checkpoint")
                continue
            found = True
        if any(r.get("missing_keys") for r in _for_month(rev, name, month)):
            raise ValueError("missing keys require confirmation")
        if path in rev["changes"]:
            return _monthly(storage, name, month, rev["changes"][path]["after"])
    raise LookupError("no such version or partition")


def restore(storage, name, month, *, mode="latest", cutoff=None, version=None, public=None):
    """Restore a Clean version OR received values. Never infer publication time from an old date.

    'receipt' uses complete scoped inputs (not per-page fragments), plus baseline from
    installation and cache from local save. 'first' excludes both. 'public' accepts a
    callback(name, row, revision) -> aware exact publication time for THIS revision
    or None to exclude. The revision contains 'receipt'; old DiscTime alone is insufficient.
    """
    if mode not in {"version", "latest", "first", "public", "receipt"}:
        raise ValueError("unknown mode")
    if (mode == "version") != (version is not None) or (mode == "public") != (public is not None):
        raise ValueError("expected version or publication resolver")
    if (mode in {"public", "receipt"}) != (cutoff is not None):
        raise ValueError("cutoff required only for public/receipt")
    if mode in {"version", "latest"}:
        return _snapshot(storage, name, month, version)
    when = _at(cutoff) if cutoff is not None else None
    selected, clocks = {}, {}
    for rev, r, stamp, rows in _events(storage, name, month, when if mode == "receipt" else None):
        if mode == "first" and (r is None or r["status"] == "reused"):
            continue
        if r is not None and r.get("missing_keys"):
            raise ValueError("partial scope or unconfirmed disappearance")
        if rev["state"] == "pending" and rows:
            accepted = rev.get("recovered_at")
            if not accepted or (when is not None and _at(accepted) >= when):
                raise ValueError("verify checkpoint before restoring")
        if name == "prices" and mode == "receipt" and r is not None and rows:
            days = {date.fromisoformat(d) for d in r["scope"] if d[:7] == month}
            rows = preserve_listed_caps(rows, list(selected.values()), days, r.get("codes"), month)
        for k, row in _index(name, rows).items():
            clock = stamp
            if mode == "public":
                publication = public(name, row, {**rev, "receipt": r})
                if publication is None:
                    continue
                clock = _at(publication)
                if clock >= when:
                    continue
            previous = clocks.get(k)
            if previous is not None:
                if previous == clock and _values(name, selected[k]) != _values(name, row):
                    raise ValueError("ambiguous revision timestamp")
                if (mode == "first" and clock >= previous) or (mode != "first" and clock < previous):
                    continue
            if mode != "receipt" or r is not None:
                clocks[k] = clock
            selected[k] = row
    if not selected:
        raise LookupError("no supported observations at requested cutoff")
    return [selected[k] for k in sorted(selected)]
