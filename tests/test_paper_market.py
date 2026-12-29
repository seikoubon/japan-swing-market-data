"""Synthetic private manifests. Do not touch provider endpoints or production buckets."""
import gzip
import json
from types import SimpleNamespace

from botocore.exceptions import ClientError
import pytest

from japan_swing_market import paper_market as pm
from japan_swing_market.lake import canonical, digest

P1 = "clean/prices/2024-12.parquet"
P2 = "clean/prices/2025-01.parquet"
TARGET = "2025-01-07"


@pytest.fixture
def example(tmp_path, monkeypatch):
    objects = {}
    writes = []
    reads = []
    spec = dict(version=1, strategies=["example"], datasets={
        "prices": dict(months=2, columns="*", required=True),
    })
    contract = canonical(spec)
    schema = digest(contract)
    objects[f"paper-market/schema/{schema}.json"] = contract
    parts = {k: dict(size=50, rows=6, sha256=digest(k.encode()), errors=0) for k in [P1, P2]}
    files = {k: r["sha256"] for k, r in parts.items()}
    report = dict(errors=0, core_coverage_complete=True, inventory={
        "prices": dict(start="2024-12-01", end=TARGET, rows=12),
    })
    for path, body in (
        (pm.REPORT, canonical(report)),
        (pm.CACHE, gzip.compress(canonical({"parts": parts}))),
    ):
        files[path] = digest(body)
        objects["blobs/" + digest(body)] = body
    objects["latest.json"] = canonical({"files": files})
    pinned = digest(objects["latest.json"])
    marker = dict(files=files, snapshot=pinned, etag=pinned)

    def get(storage, key):
        reads.append(key)
        if key not in objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "get")
        return {"ETag": digest(objects[key])}, objects[key]

    def put(storage, key, data, **condition):
        writes.append(key)
        assert key.startswith("paper-market/")
        if key in objects:
            assert condition["IfMatch"] == digest(objects[key])
        else:
            assert condition["IfNoneMatch"] == "*"
        objects[key] = data

    monkeypatch.setattr(pm, "get", get)
    monkeypatch.setattr(pm, "put", put)
    monkeypatch.delenv("PAPER_MARKET_SCHEMA_SHA256", raising=False)
    return SimpleNamespace(p=marker, s=SimpleNamespace(root=tmp_path), objects=objects, spec=spec,
                           report=report, schema=schema, writes=writes, reads=reads, put=put)


def run(x, phase="evening"):
    return pm.publish(x.s, x.p, TARGET, phase, schema_sha=x.schema)


def test_no_configuration(example):
    x = example
    assert pm.publish(x.s, x.p, TARGET, "morning") == {"status": "disabled"}
    assert not x.writes and not x.reads


def test_snapshot_reuse_and_separate_phases(example):
    x = example
    assert run(x)["copied_data_bytes"] == 0
    assert run(x)["status"] == "unchanged" and len(x.writes) == 2
    assert run(x, "morning")["status"] == "published" and len(x.writes) == 4
    for phase in ("evening", "morning"):
        pointer = json.loads(x.objects[f"paper-market/{phase}/latest.json"])
        doc = json.loads(x.objects[pointer["key"]])
        assert doc["phase"] == phase and doc["market_sha256"] == digest(x.objects["latest.json"])
        assert doc["files"] == {p: x.p["files"][p] for p in (P1, P2)}
        assert all("blobs/" + sha not in x.reads for sha in doc["files"].values())


def test_missing_partition_and_input_contract(example):
    x = example
    files = x.p["files"].copy()
    files.pop(P1)
    with pytest.raises(ValueError, match="intermediate"):
        pm.select(files, x.report["inventory"], x.spec, TARGET)
    x.spec["datasets"]["prices"]["months"] = 3
    with pytest.raises(ValueError, match="Insufficient"):
        pm.select(files, x.report["inventory"], x.spec, TARGET)
    x.spec["datasets"]["prices"]["start"] = "2025-01"
    assert pm.select(files, x.report["inventory"], x.spec, TARGET) == {P2: files[P2]}
    x.spec["datasets"]["unregistered"] = dict(months=1, columns="*", required=True)
    with pytest.raises(ValueError, match="Unrecognized"):
        pm.select(files, x.report["inventory"], x.spec, TARGET)


def test_bad_market_or_partition_checksum(example):
    x = example
    x.objects["blobs/" + x.p["files"][pm.CACHE]] += b"!"
    with pytest.raises(ValueError, match="failed validation"):
        run(x)
    x.objects["latest.json"] += b" "
    with pytest.raises(ValueError, match="epoch"):
        run(x)
    assert not x.writes


def test_corrupt_and_failed_pointer_never_changes_source(example, monkeypatch):
    x = example
    origin = x.objects["latest.json"]

    def put(storage, key, data, **conditions):
        if key.endswith("/latest.json"):
            raise OSError("offline")
        return x.put(storage, key, data, **conditions)

    monkeypatch.setattr(pm, "put", put)
    with pytest.raises(ClientError):
        run(x)
    assert "paper-market/evening/latest.json" not in x.objects
    monkeypatch.setattr(pm, "put", x.put)
    run(x)
    x.objects[x.writes[-2]] += b"!"
    with pytest.raises(ValueError, match="Corrupt"):
        run(x)
    assert x.objects["latest.json"] == origin


def test_response_loss_and_stale_writer(example, monkeypatch):
    x = example

    def lost(storage, key, data, **conditions):
        x.put(storage, key, data, **conditions)
        raise OSError("response lost")

    monkeypatch.setattr(pm, "put", lost)
    assert run(x)["status"] == "published"
    with pytest.raises(ValueError, match="Stale"):
        pm.publish(x.s, x.p, "2025-01-06", "evening", schema_sha=x.schema)


def test_only_calendar_checked_non_session_and_matching_history(example):
    x = example
    with pytest.raises(ValueError, match="Wrong market session"):
        pm.publish(x.s, x.p, "2025-01-31", "evening", schema_sha=x.schema)
    x.p["history"] = {"generation": "other"}
    with pytest.raises(ValueError, match="epoch"):
        run(x)
    assert not x.writes
    x.p.pop("history")
    result = pm.publish(x.s, x.p, "2025-01-08", "morning", schema_sha=x.schema, expected=TARGET)
    assert result["status"] == "published"
    assert json.loads(x.objects[x.writes[-1]])["session"] == TARGET
