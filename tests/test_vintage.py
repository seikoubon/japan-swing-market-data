"""Production entry points, private fixture bucket only. No live credentials or provider."""

import gzip
import json
from datetime import date, datetime, timedelta

import boto3
import httpx
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from japan_swing_market.client import APIError, Client
from japan_swing_market.delta import restore
from japan_swing_market.lake import Lake, canonical, digest, normalize, now
from japan_swing_market.pipeline import Pipeline
from japan_swing_market.storage import Storage
from japan_swing_market.vintage import blob, revisions

DAY = "2026-10-01"
SCOPE = {date.fromisoformat(DAY)}


@pytest.fixture
def store(tmp_path):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="market-test")
        one = Storage(tmp_path / "one", client=s3, bucket="market-test")
        one.pull(allow_empty=True)
        yield one


def again(store, name="another"):
    x = Storage(store.root.parent / name, client=store.s3, bucket=store.bucket)
    x.pull(defer_raw=True)
    return x


def row(cap, code="72030"):
    return dict(Date=DAY, Code=code, MktCap=cap)


def acquire(store, *caps):
    class Source:
        def pages(self, endpoint, params):
            for i, cap in enumerate(caps):
                yield {"data": [row(cap, str(10000 + i * 10))]}

    return Pipeline(Source(), Lake(store.root)).fetch("valuation", dict(date=DAY), dates=SCOPE, refresh=True)


def head(store):
    return json.loads(store.s3.get_object(Bucket=store.bucket, Key=store.key("latest.json"))["Body"].read())


def test_first_observation_distinct_from_legacy_and_page_clocks(store):
    legacy = Lake(store.root)
    legacy.replace("valuation", normalize("valuation", [row(90, "10000")], now()))
    legacy.save()
    store.push()
    before = head(store)
    assert "history" not in before
    worker = again(store)
    acquire(worker, 100, 101)
    worker.push()
    values = restore(worker, "valuation", "2026-10", mode="first")
    assert [v["MktCap"] for v in values] == [100, 101]
    current, base = list(revisions(worker))
    assert base["baseline"] and not base["receipts"]
    assert current["parent"] == base["version"]
    assert (
        current["changes"]["clean/valuation/2026-10.parquet"]["before"]
        == before["files"]["clean/valuation/2026-10.parquet"]
    )
    r = current["receipts"][0]
    assert len(r["pages"]) == len(r["raw"]) == len(r["raw_sha256"]) == 2
    assert (
        base["recorded_at"]
        <= r["started_at"]
        <= r["pages"][0]["received_at"]
        <= r["received_at"]
        <= r["saved_at"]
        <= current["recorded_at"]
    )
    assert r["grade"] == "A" and r["scope"] == [DAY]
    acquired = datetime.fromisoformat(r["received_at"])
    past = restore(worker, "valuation", "2026-10", mode="receipt", cutoff=acquired)
    later = restore(
        worker, "valuation", "2026-10", mode="receipt", cutoff=acquired + timedelta(microseconds=1)
    )
    assert [v["MktCap"] for v in past] == [90]
    assert [v["MktCap"] for v in later] == [100, 101]
    assert past[0]["_row_hash"] == digest(canonical(row(90, "10000")))


def test_json_response_and_transport_are_distinct(store):
    body = b'{ "data" : [{"Date":"2026-10-01","Code":"72030","MktCap":100}] }'
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    client = Client("synthetic", transport=transport, interval=0)
    try:
        Pipeline(client, Lake(store.root)).fetch("valuation", dict(date=DAY), dates=SCOPE)
    finally:
        client.close()
    store.push()
    r = next(revisions(store))["receipts"][0]
    assert r["pages"][0]["body_sha256"] == digest(body)
    assert r["pages"][0]["payload_sha256"] == digest(canonical(json.loads(body)))
    assert gzip.decompress(blob(store, r["raw_sha256"][0])) == canonical(json.loads(body))


def test_no_authoritative_delete_from_empty_or_failed_page(store):
    acquire(store, 100)
    store.push()
    old = head(store)

    class Source:
        def pages(self, endpoint, params):
            yield {"data": []}

    with pytest.raises(ValueError, match="Empty response"):
        Pipeline(Source(), Lake(store.root)).fetch("valuation", dict(date=DAY), dates=SCOPE, refresh=True)

    class Interrupted:
        def pages(self, endpoint, params):
            yield {"data": [row(250)]}
            raise APIError("incomplete")

    with pytest.raises(APIError):
        Pipeline(Interrupted(), Lake(store.root)).fetch(
            "valuation", dict(date=DAY), dates=SCOPE, refresh=True
        )
    store.push()
    updated = head(store)
    assert (
        updated["files"]["clean/valuation/2026-10.parquet"] == old["files"]["clean/valuation/2026-10.parquet"]
    )
    r = next(revisions(store))
    assert len(r["receipts"]) == 2 and all(o["status"] == "failed" for o in r["receipts"])
    assert not r["changes"]


def test_lost_keys_are_not_confirmed_deletions(store):
    acquire(store, 100, 101)
    store.push()
    old = head(store)
    with pytest.raises(ValueError, match="Incomplete response"):
        acquire(store, 102)
    store.push()
    r = next(revisions(store))
    assert (
        old["files"]["clean/valuation/2026-10.parquet"]
        == head(store)["files"]["clean/valuation/2026-10.parquet"]
    )
    assert r["receipts"][0]["missing_keys"] == 1
    assert r["receipts"][0]["status"] == "failed"


@pytest.mark.parametrize("fault", ["before_history", "after_history", "after_latest"])
def test_fault_and_recovery(store, monkeypatch, fault):
    acquire(store, 100)
    store.push()
    initial = head(store)
    acquire(store, 101)
    orig = store.s3.put_object

    def put(**kwargs):
        is_meta = "/blobs/" in kwargs["Key"] and kwargs.get("IfNoneMatch") == "*"
        is_pointer = kwargs["Key"].endswith("/latest.json")
        if fault == "before_history" and is_meta:
            raise TimeoutError
        result = orig(**kwargs)
        if (fault == "after_history" and is_meta) or (fault == "after_latest" and is_pointer):
            raise TimeoutError
        return result

    monkeypatch.setattr(store.s3, "put_object", put)
    if fault == "before_history":
        with pytest.raises(ClientError):
            store.push()
        assert head(store) == initial
        monkeypatch.setattr(store.s3, "put_object", orig)
        # Restart in the same directory, as the public retry wrapper does.
        retry = Storage(store.root, client=store.s3, bucket=store.bucket)
        retry.pull(defer_raw=True)
        acquire(retry, 101)
        retry.push()
    else:
        store.push()
    history = list(revisions(store))
    assert len(history) == 3 and len(history[0]["receipts"]) == 1
    assert history[0]["parent"] == initial["history"]
    assert restore(store, "valuation", "2026-10")[0]["MktCap"] == 101


def test_stale_writer_and_corrupt_history(store):
    acquire(store, 100)
    store.push()
    other = again(store)
    acquire(store, 101)
    store.push()
    winner = head(store)
    acquire(other, 102)
    with pytest.raises(RuntimeError, match="concurrent"):
        other.push()
    assert head(store) == winner
    assert len(list(revisions(store))) == 3
    store.s3.put_object(Bucket=store.bucket, Key=store.key("blobs/" + winner["history"]), Body=b"bad")
    with pytest.raises(ValueError, match="checksum"):
        list(revisions(store))


def test_bulk_prefetch_raw_cache_and_checkpoint(store):
    payload = gzip.compress(b"Date,Code,MktCap\n2026-10-01,72030,100\n2026-10-02,72030,110\n", mtime=0)
    item = dict(Key="valuation_202610.csv.gz", LastModified="2026-10-02T22:00:00+09:00", Size=len(payload))
    key = ("valuation", item["Key"])
    stamp = now()
    pipe = Pipeline(None, Lake(store.root))
    pipe.bulk(
        ["valuation"],
        DAY,
        DAY,
        catalog={"valuation": [item]},
        payloads={key: payload},
        prefetch_times={key: (stamp, stamp)},
    )
    store.push()
    one = next(revisions(store))["receipts"][0]
    assert one["received_at"] == stamp and one["scope"] == [DAY] and one["count"] == 1
    worker = again(store)
    pipe = Pipeline(None, Lake(worker.root))
    pipe.bulk(
        ["valuation"], DAY, "2026-10-02", catalog={"valuation": [item]}, restore_raw=worker.restore_file
    )
    pipe.lake.state["incremental_pending"] = True
    pipe.lake.save()
    worker.push()
    rev = next(revisions(worker))
    two = rev["receipts"][0]
    assert rev["state"] == "pending" and two["status"] == "reused"
    assert two["received_at"] is None and two["raw"] == one["raw"] and two["grade"] == "D"
    assert len(restore(worker, "valuation", "2026-10")) == 1
