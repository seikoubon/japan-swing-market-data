"""Audit deadlines, proof binding and content-addressed storage in an isolated S3 bucket."""

from collections import Counter
from datetime import date, timedelta
import json

import boto3
from botocore.exceptions import ClientError
from moto import mock_aws
import pytest

from japan_swing_market.integrity import evidence, plan, verify
from japan_swing_market.lake import canonical, digest
from japan_swing_market.storage import Storage


DAY = date(2026, 1, 1)
RAW = "raw/sample/input.csv.gz"
SIDE = "raw/sample/input.parquet"
CLEAN = "clean/prices/2025-12.parquet"
ALIAS = "raw/extra/alias.parquet"
CONTENT = {RAW: b"original", SIDE: b"companion", ALIAS: b"companion",
           CLEAN: b"processed", "state.json": b"{}", "reports/latest.json": b"report"}


@pytest.fixture
def remote(tmp_path, monkeypatch):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="integrity-test")
        s = Storage(tmp_path / "work", client=s3, bucket="integrity-test")
        s.pull(allow_empty=True)
        for rel, body in CONTENT.items():
            path = s.safe_path(rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        s.push()
        original, listing, calls = s3.get_object, s3.list_objects_v2, Counter()

        def count(**kwargs):
            if "/blobs/" in kwargs["Key"]:
                calls[kwargs["Key"].split("/")[-1]] += 1
            return original(**kwargs)

        monkeypatch.setattr(s3, "get_object", count)
        monkeypatch.setattr(s3, "list_objects_v2", lambda **kw: listing(MaxKeys=2, **kw))
        yield s, calls


def cycle(s, day):
    mark = s.open_snapshot()
    return verify(s, plan(mark["files"], mark.get("integrity"), DAY + timedelta(days=day)))


def commit(s):
    s.begin_update()
    s.push()
    return s._marker()["integrity"]


def put(s, path, body):
    s.s3.put_object(Bucket=s.bucket, Key=s.key("blobs/" + digest(CONTENT[path])), Body=body)


def test_legacy_boundaries_and_rolling_updates_do_not_extend_deadlines(remote):
    s, calls = remote
    ids = {digest(v) for v in CONTENT.values()}
    for day in (0, 1, 6, 7, 13, 14, 20, 21, 27, 28):
        calls.clear()
        result = cycle(s, day)
        assert result["raw"] == (day in (0, 28))
        assert result["weekly"] == (day % 7 == 0)
        if day in (0, 28):
            assert calls == Counter(ids)  # Every physical ID, even with warm local files.
        elif day % 7 == 0:
            assert calls == Counter(digest(v) for p, v in CONTENT.items() if not p.startswith("raw/"))
            assert result["metadata_only"] == 2
        else:
            assert not calls
        assert result["list_pages"] == (3 if day % 7 == 0 else 0)
        proof = commit(s)
        assert proof["raw_at"] == str(DAY + timedelta(days=day // 28 * 28))
        assert proof["clean_at"] == str(DAY + timedelta(days=day // 7 * 7))


def test_preflight_alias_and_normal_publication_share_sha_only_within_one_pin(remote):
    s, calls = remote
    mark = s.open_snapshot()
    s.safe_path(SIDE).unlink()
    s.safe_path(ALIAS).unlink()
    s.restore([SIDE])
    assert calls[digest(CONTENT[SIDE])] == 1
    result = verify(s, plan(mark["files"], None, DAY))
    assert result["remote_reused"] == 1
    assert calls[digest(CONTENT[SIDE])] == 1 and s.safe_path(ALIAS).read_bytes() == CONTENT[SIDE]
    commit(s)
    cycle(s, 6)
    s.ensure([CLEAN])
    s.safe_path(CLEAN).write_bytes(b"changed")
    s.safe_path("raw/sample/new.gz").write_bytes(b"added")
    proof = commit(s)
    assert calls[digest(b"changed")] == calls[digest(b"added")] == 1
    assert proof["raw_at"] == proof["clean_at"] == str(DAY)
    assert not cycle(s, 6)["weekly"]
    assert cycle(s, 7)["weekly"]


@pytest.mark.parametrize("field,value", [("rule", "old"), ("status", "failed"), ("clean_at", "9999-12-31"),
                                          ("sizes", [0]), ("raw_days", 29), ("sha256", "0" * 64)])
def test_proof_edits_force_recheck(field, value):
    files = {CLEAN: digest(b"a")}
    proof = evidence(files, {digest(b"a"): 1}, DAY, DAY)
    assert plan(files, {**proof, field: value}, DAY).raw
    assert plan({RAW: digest(b"a")}, proof, DAY).raw
    assert plan({CLEAN: digest(b"b")}, proof, DAY).raw
    assert plan(files, proof, DAY - timedelta(days=1)).raw
    assert plan(files, {"full_integrity_at": str(DAY)}, DAY).raw


@pytest.mark.parametrize("path,day", [(RAW, 28), (SIDE, 28), (CLEAN, 7)])
def test_same_size_corruption_and_retry_even_with_local_cache(remote, path, day):
    s, calls = remote
    cycle(s, 0)
    prior = commit(s)
    put(s, path, b"x" * len(CONTENT[path]))
    if day == 28:
        assert cycle(s, 7)["metadata_only"] == 2
        assert commit(s)["raw_at"] == prior["raw_at"]
    with pytest.raises(ValueError, match="checksum mismatch"):
        cycle(s, day)
    assert s.audit_ready is None and s._marker()["integrity"]["raw_at"] == prior["raw_at"]
    put(s, path, CONTENT[path])
    calls.clear()
    assert cycle(s, day + 1)["weekly"]
    assert calls[digest(CONTENT[path])] == 1
    commit(s)


@pytest.mark.parametrize("missing", [True, False])
def test_weekly_bad_raw_inventory_rechecks_before_deadline(remote, missing):
    s, calls = remote
    cycle(s, 0)
    commit(s)
    calls.clear()
    if missing:
        s.s3.delete_object(Bucket=s.bucket, Key=s.key("blobs/" + digest(CONTENT[SIDE])))
    else:
        put(s, SIDE, b"bad")
    with pytest.raises((ValueError, ClientError)):
        cycle(s, 7)
    assert calls[digest(CONTENT[SIDE])] == 1
    assert s.audit_ready is None
    put(s, SIDE, CONTENT[SIDE])
    assert cycle(s, 7)["weekly"]


def test_wrong_inventory_and_broken_snapshot_fail_closed(remote, monkeypatch):
    s, calls = remote
    cycle(s, 0)
    commit(s)
    calls.clear()
    with monkeypatch.context() as ctx:
        ctx.setattr(s.s3, "list_objects_v2", lambda **kw: {"Contents": []})
        with pytest.raises(ValueError, match="inventory"):
            cycle(s, 7)
        assert calls[digest(CONTENT[RAW])] == 1
    marker = s.open_snapshot()
    s.s3.put_object(Bucket=s.bucket, Key=s.key(f"snapshots/{marker['snapshot']}.json"), Body=b"{}")
    with pytest.raises(ValueError, match="snapshot"):
        cycle(s, 7)
    assert s.audit_ready is None


def test_unbound_manifest_or_different_plan_cannot_reuse_proof(remote):
    s, _ = remote
    cycle(s, 0)
    previous = commit(s)
    mark = s.open_snapshot()
    stale = plan(mark["files"], previous, DAY)
    latest = s.s3.get_object(Bucket=s.bucket, Key=s.key("latest.json"))["Body"].read()
    doc = json.loads(latest)
    doc["files"]["raw/sample/moved.csv.gz"] = doc["files"].pop(RAW)
    newer = canonical(doc)
    s.s3.put_object(Bucket=s.bucket, Key=s.key("latest.json"), Body=newer)
    s.s3.put_object(Bucket=s.bucket, Key=s.key(f"snapshots/{digest(newer)}.json"), Body=newer)
    s.open_snapshot()
    with pytest.raises(ValueError, match="plan"):
        verify(s, stale)
    assert cycle(s, 1)["raw"]
