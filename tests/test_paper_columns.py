"""Synthetic, process-local paper inputs, no external calls."""
import copy
import gzip
import json
from types import SimpleNamespace

from botocore.exceptions import ClientError
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from japan_swing_market import column_publish as cp
from japan_swing_market import paper_columns as col
from japan_swing_market import paper_market as pm
from japan_swing_market.lake import canonical, digest


PRICE = "clean/prices/2023-12.parquet"
OLD = "clean/prices/2023-11.parquet"
VALUE = "clean/valuation/2023-12.parquet"
TARGET = "2023-12-15"


def synthetic(path=PRICE, revision="A", delta=0):
    columns = col.COLUMNS[path.split("/")[1]][0]
    values = {c: [None, 7, 1, 5 + delta] * 10 for c in columns}
    values["_row_hash"] = [digest(f"{revision}{i}".encode()) for i in range(40)]
    sink = pa.BufferOutputStream()
    pq.write_table(pa.table(values), sink)
    return sink.getvalue().to_pybytes()


def part(raw):
    return dict(rows=40, size=len(raw), sha256=digest(raw), errors=0)


def marker(x, bodies):
    parts = {path: part(blob) for path, blob in bodies.items()}
    inventory = {path.split("/")[1]: dict(start="2023-12-01", end=TARGET, rows=40) for path in parts}
    report = dict(inventory=inventory, errors=0, core_coverage_complete=True)
    raw = {**bodies, pm.REPORT: canonical(report), pm.CACHE: gzip.compress(canonical(dict(parts=parts)), mtime=0)}
    files = {k: digest(v) for k, v in raw.items()}
    x.store.update({"blobs/" + digest(v): v for v in raw.values()})
    x.store["latest.json"] = canonical(dict(files=files))
    sha = digest(x.store["latest.json"])
    x.marker = dict(files=files, etag=sha, snapshot=sha)


def seed(x, bodies):
    entries = {}
    for path, data in bodies.items():
        entry, raw = col.project(path, digest(data), data, part(data))
        x.store[col.key(entry["sha256"])] = raw
        entries[path] = entry
    raw = canonical(col.manifest(x.marker["snapshot"], entries))
    key = f"{col.ROOT}/seeds/{digest(raw)}.json"
    x.store[cp.SEED] = canonical(dict(key=key, sha256=digest(raw)))
    x.store[key] = raw
    return entries


@pytest.fixture
def sample(tmp_path, monkeypatch):
    rule = dict(months=1, required=True, columns="*")
    contract = canonical(dict(version=1, strategies=["example"], datasets=dict(prices=rule, valuation=rule)))
    schema = digest(contract)
    x = SimpleNamespace(root=tmp_path, reads=[], writes=[], store={}, schema=schema)
    x.store[f"paper-market/schema/{schema}.json"] = contract
    x.bodies = {p: synthetic(p) for p in (PRICE, VALUE)}
    marker(x, x.bodies)

    def get(storage, key):
        x.reads.append(key)
        if key not in x.store:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GET")
        return {"ETag": digest(x.store[key])}, x.store[key]

    def put(storage, key, raw, **conditions):
        assert key.startswith("paper-market/")
        if key in x.store:
            if conditions.get("IfMatch") != digest(x.store[key]):
                raise ValueError("precondition")
        else:
            assert conditions == {"IfNoneMatch": "*"}
        x.store[key] = raw
        x.writes.append(key)

    monkeypatch.setattr(pm, "get", get)
    monkeypatch.setattr(pm, "put", put)
    return x


def publish(x, phase="morning", **kwargs):
    out = pm.publish(x, x.marker, TARGET, phase, schema_sha=x.schema, **kwargs)
    head = json.loads(x.store[f"paper-market/{phase}/latest.json"])
    raw = x.store[head["key"]]
    assert digest(raw) == head["sha256"]
    body = json.loads(raw)
    assert body["market_sha256"] == x.marker["snapshot"]
    assert body["files"] == {p: x.marker["files"][p] for p in x.bodies}
    return out, body


def test_exact_scope():
    assert all(col.eligible(p) for p in (OLD, PRICE, "clean/master/2023-12.parquet", "clean/valuation/2026-01.parquet"))
    for path in ("clean/prices/2024-01.parquet", "clean/master/2024-01.parquet",
                 "clean/valuation/2026-13.parquet", "clean/margin/2023-12.parquet", "../" + PRICE):
        assert not col.eligible(path)
    raw = synthetic()
    for rows in (part(raw) | {"rows": 39}, part(raw) | {"size": 1}):
        with pytest.raises(ValueError):
            col.project(PRICE, digest(raw), raw, rows)
    with pytest.raises(ValueError):
        col.project(PRICE, digest(b"other"), raw, part(raw))
    with pytest.raises(ValueError):
        col.project(VALUE, digest(raw), raw, part(raw))
    with pytest.raises(ValueError):
        col.key("../invalid")


def test_unseeded_legacy_and_rollback(sample):
    x = sample
    _, legacy = publish(x, columns=False)
    assert "projection" not in legacy
    original = x.store["paper-market/morning/latest.json"]
    assert publish(x)[0]["status"] == "unchanged"
    entries = seed(x, x.bodies)
    out, body = publish(x)
    assert body["projection"]["files"] == entries
    assert out["copied_data_bytes"] == 0
    assert not any("blobs/" + digest(b) in x.reads for b in x.bodies.values())
    before = len(x.writes)
    assert publish(x)[0]["status"] == "unchanged" and before == len(x.writes)
    key = "paper-market/morning/latest.json"
    current = x.store[key]
    pm._confirm(x, key, original, {"IfMatch": digest(current)})
    assert x.store[key] == original
    with pytest.raises(RuntimeError, match="conflict"):
        pm._confirm(x, key, current, {"IfMatch": digest(current)})
    assert publish(x, columns=False)[1] == legacy


def test_changed_and_reused(sample):
    x = sample
    seed(x, x.bodies)
    _, base = publish(x, "evening")
    marker(x, {**x.bodies, PRICE: synthetic(revision="B")})
    out, next_day = publish(x)
    first = base["projection"]["files"][PRICE]
    other = next_day["projection"]["files"][PRICE]
    assert first["source_sha256"] != other["source_sha256"] and first["sha256"] == other["sha256"]
    assert out["copied_data_bytes"] == 0
    marker(x, {**x.bodies, PRICE: synthetic(delta=1)})
    out, updated = publish(x, "evening")
    assert first["sha256"] != updated["projection"]["files"][PRICE]["sha256"]
    assert next_day["projection"]["files"][VALUE] == updated["projection"]["files"][VALUE]
    assert out["copied_data_bytes"] == updated["projection"]["files"][PRICE]["size"]
    x.reads.clear()
    out, carried = publish(x)
    assert carried["projection"] == updated["projection"]
    assert not any("blobs/" + x.marker["files"][p] in x.reads for p in x.bodies)


def test_full_audit_unavailable_projection(sample):
    x = sample
    entries = seed(x, x.bodies)
    x.full_reason = "weekly_integrity"
    out, body = publish(x)
    assert body["column_audit"]["files"] == 2
    assert body["column_audit"]["rows"] == 80
    assert publish(x)[0]["status"] == "unchanged"
    x.store[col.key(entries[PRICE]["sha256"])] += b"corrupt"
    out, fallback = publish(x)
    assert out["column_status"] == "fallback"
    assert "projection" not in fallback and fallback["column_audit"] == {"status": "failed"}
    assert fallback["files"] == body["files"]


def test_wrong_values_missing_or_invalid_descriptor(sample):
    x = sample
    seed(x, x.bodies)
    _, body = publish(x)
    changed = synthetic(delta=1)
    forged, data = col.project(PRICE, digest(changed), changed, part(changed))
    x.store[col.key(forged["sha256"])] = data
    wrong = dict(forged, source_sha256=x.marker["files"][PRICE])
    original = body["projection"]["files"][PRICE]
    for bad in [wrong, dict(original, columns=[]), dict(original, rows=4), dict(original, source_sha256=digest(b"!"))]:
        doc = copy.deepcopy(body)
        doc["projection"]["files"][PRICE] = bad
        with pytest.raises(ValueError):
            cp.check_projection(x, doc, x.marker["snapshot"], x.marker["files"])
    with pytest.raises(ValueError, match="unbound"):
        cp.check_projection(x, body, digest(b"!"), x.marker["files"])
    for invalid in (True, 1.0, "1"):
        doc = copy.deepcopy(body)
        doc["projection"]["version"] = invalid
        with pytest.raises(ValueError, match="unbound"):
            cp.check_projection(x, doc, x.marker["snapshot"], x.marker["files"])


def test_corrupt_seed_or_oversized_rebuild(sample, monkeypatch):
    x = sample
    seed(x, x.bodies)
    original = x.store[cp.SEED]
    x.store[cp.SEED] = b"!"
    assert publish(x)[0]["column_status"] == "fallback"
    x.store[cp.SEED] = original
    marker(x, {**x.bodies, PRICE: synthetic(delta=1)})
    monkeypatch.setattr(cp, "MAX_CHANGES", 0)
    assert publish(x)[0]["column_status"] == "reseed"
    assert "blobs/" + x.marker["files"][PRICE] not in x.reads
