"""A local, private fixture. No external data, network or credential reads."""

from datetime import date
from types import SimpleNamespace
import json
import boto3
import httpx
import pytest
from moto import mock_aws
from japan_swing_market.client import Client
from japan_swing_market.lake import Lake, canonical, digest, normalize, now
from japan_swing_market.meter import Meter, read_metric
from japan_swing_market.pipeline import Pipeline
from japan_swing_market.storage import Storage

MONTH = "clean/valuation/2026-12.parquet"
OLD = "clean/valuation/2025-11.parquet"
DAY = "2026-12-01"


def rows(day, value=55):
    return normalize("valuation", [{"Date": day, "Code": "91000", "MktCap": value}], now())


@pytest.fixture
def pair(tmp_path):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="market-fixture")
        initial = Storage(tmp_path / "initial", client=s3, bucket="market-fixture")
        initial.pull(allow_empty=True)
        lake = Lake(initial.root)
        lake.replace("valuation", rows("2025-11-01") + rows(DAY))
        lake.raw("valuation", canonical({"data": []}), [], now())
        lake.save()
        initial.push()
        worker = Storage(tmp_path / "worker", client=s3, bucket=initial.bucket)
        worker.meter = Meter()
        marker = worker.open_snapshot()
        worker.begin_update()
        yield worker, marker


def latest(worker):
    return json.loads(
        worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read()
    )


def test_on_demand_join_and_meter_without_touching_archive(pair, monkeypatch):
    w, marker = pair
    old = marker["files"]
    original = w.s3.get_object
    calls = []

    def guard(**kwargs):
        calls.append(kwargs["Key"])
        assert not kwargs["Key"].endswith(old[OLD])
        return original(**kwargs)

    monkeypatch.setattr(w.s3, "get_object", guard)
    w.restore(["state.json"])
    lake = Lake(w.root, storage=w)
    body = canonical(dict(data=[{"Date": DAY, "Code": "91000", "MktCap": 67}]))
    feed = Client(
        "dummy", transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body)), interval=0
    )
    try:
        pipe = Pipeline(feed, lake)
        pipe.meter = w.meter
        pipe.fetch("valuation", {"date": DAY}, dates={date.fromisoformat(DAY)})
    finally:
        feed.close()
    lake.replace("valuation", rows("2026-12-07"))
    assert lake.touched == {MONTH}
    assert w.restored == {"state.json", MONTH}
    assert sum(p.endswith(old[MONTH]) for p in calls) == 1
    merged = w.files()
    assert merged[OLD] == old[OLD] and merged[MONTH] != old[MONTH]
    assert not (w.root / OLD).exists()
    assert set(old) <= set(merged)
    w.push()
    remote = latest(w)
    assert Lake(w.root).partial_clean
    assert remote["files"] == merged and remote["parent"] == marker["snapshot"]
    assert MONTH in w.changed and OLD not in w.changed
    meter, w.meter = w.meter, None
    job = SimpleNamespace(
        end=DAY,
        storage=w,
        baseline=marker,
        client=feed,
        result=dict(
            started_at=now(),
            status="succeeded",
            total_seconds=1,
            timings={},
            quality_reuse={"files": 1},
            recomputed=[MONTH],
        ),
    )
    meter.save(job)
    listed = w.s3.list_objects_v2(Bucket=w.bucket, Prefix=w.key("history/metrics/"))["Contents"]
    assert len(listed) == 1
    key = listed[0]["Key"].split(w.prefix + "/", 1)[1]
    details = read_metric(w, key)
    assert details["provider"]["api_bytes"] == len(body)
    assert details["updated_datasets"] == ["valuation"]
    assert details["requested_months"] == {"valuation": ["2026-12"]}
    assert details["restore_mode"] == "partial" and details["quality_reuse"]["files"] == 1
    assert details["durations"]["transform_s"] > 0
    assert details["metadata"]["receipt_bytes"] > 0
    assert details["metadata"]["correction_index_bytes"] > 0
    assert details["r2"]["write_bytes"] == sum(details["change_bytes"].values())
    assert (
        details["r2"]["read_files"] == len(calls) - 2
    )  # Exclude telemetry write/readback and metric retrieval.
    assert "dummy" not in str(details)
    w.s3.put_object(Bucket=w.bucket, Key=w.key(key), Body=b"bad")
    with pytest.raises(ValueError, match="checksum"):
        read_metric(w, key)


@pytest.mark.parametrize("fault", ["lost_local", "unrestored", "tamper", "wrong_upload", "wrong_manifest"])
def test_prepublication_rejections(pair, monkeypatch, fault):
    w, marker = pair
    before = latest(w)
    w.ensure([MONTH])
    (w.root / MONTH).write_bytes(b"next")
    if fault == "lost_local":
        (w.root / MONTH).unlink()
    elif fault == "unrestored":
        (w.root / OLD).write_bytes(b"stale")
    elif fault == "tamper":
        marker["files"].pop(OLD)
        w.marker.write_bytes(canonical(marker))
    else:
        original = w.s3.put_object

        def wrong(**kwargs):
            if (fault == "wrong_upload" and kwargs["Key"].endswith(digest(b"next"))) or (
                fault == "wrong_manifest" and "/snapshots/" in kwargs["Key"]
            ):
                kwargs["Body"] = b"invalid"
            return original(**kwargs)

        monkeypatch.setattr(w.s3, "put_object", wrong)
    with pytest.raises((RuntimeError, ValueError)):
        w.push()
    assert latest(w) == before


@pytest.mark.parametrize("fault", ["missing", "changed"])
def test_even_full_restore_does_not_authorize_mutating_raw(pair, fault):
    w, marker = pair
    w.pull()
    path = w.root / next(k for k in marker["files"] if k.startswith("raw/"))
    if fault == "missing":
        path.unlink()
    else:
        path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Immutable Raw"):
        w.push()


def test_conflict_rejected_and_generation_not_mixed(pair):
    w, marker = pair
    second = Storage(w.root.parent / "other", client=w.s3, bucket=w.bucket)
    second.open_snapshot()
    second.begin_update()
    second.ensure([MONTH])
    second.replace_files(["state.json"])
    (second.root / "state.json").write_bytes(canonical({"info": 1}))
    second.push()
    published = latest(second)
    assert published["parent"] == marker["snapshot"]
    with pytest.raises(ValueError, match="source"):
        w.replace_files([MONTH])
    w.ensure([MONTH])
    with pytest.raises(RuntimeError, match="concurrent"):
        w.push()
    assert latest(w) == published


def test_bulk_error_responses_do_not_count_as_files():
    failed = []

    def serve(request):
        if request.url.host == "synthetic.example":
            if not failed:
                failed.append(1)
                return httpx.Response(503, content=b"error")
            return httpx.Response(200, content=b"abcd")
        return httpx.Response(200, json=dict(url="https://synthetic.example/data?private"))

    feed = Client("dummy", transport=httpx.MockTransport(serve), interval=0, sleep=lambda _: None)
    try:
        feed.download("daily")
        assert feed.traffic["bulk_bytes"] == 4 and feed.traffic["bulk_files"] == 1
        assert feed.traffic["api_responses"] == 2 and feed.traffic["api_bytes"] > 0
        assert feed.traffic["error_bytes"] == 5
        assert "private" not in str(feed.traffic)
    finally:
        feed.close()


def test_only_new_content_ids_are_created_and_lost_ack_is_verified(pair, monkeypatch):
    w, marker = pair
    old = marker["files"]
    w.ensure(["state.json"])
    copy = w.root / "same-bytes.json"
    copy.write_bytes((w.root / "state.json").read_bytes())
    payload = b"new-bytes"
    (w.root / "additional.json").write_bytes(payload)
    original = w.s3.put_object
    puts = []

    def lost(**params):
        key = params["Key"]
        puts.append(key)
        response = original(**params)
        if key.endswith(digest(payload)):
            assert params["IfNoneMatch"] == "*"
            raise TimeoutError
        return response

    monkeypatch.setattr(w.s3, "put_object", lost)
    w.push()
    assert all(not key.endswith(old["state.json"]) for key in puts)
    assert sum(key.endswith(digest(payload)) for key in puts) == 1
    snapshot = latest(w)
    assert snapshot["files"]["same-bytes.json"] == old["state.json"]
    assert snapshot["files"]["additional.json"] == digest(payload)


def test_checkpoint_only_adds_raw_and_retry_index(pair):
    from japan_swing_market.vintage import revisions

    w, marker = pair
    w.ensure(["state.json"])
    lake = Lake(w.root, storage=w)

    class Feed:
        def pages(self, *args):
            yield {"data": [dict(Date=DAY, Code="91000", MktCap=88)]}

    Pipeline(Feed(), lake).fetch("valuation", dict(date=DAY), dates={date.fromisoformat(DAY)})
    lake.state["unverified"] = True
    lake.save()
    assert digest((w.root / MONTH).read_bytes()) != marker["files"][MONTH]
    w.checkpoint()
    written = latest(w)
    assert written["checkpoint"] == "raw_only"
    assert all(p == "state.json" or p.startswith("raw/") for p in w.changed)
    assert written["files"][MONTH] == marker["files"][MONTH]
    pending = next(revisions(w))
    assert pending["state"] == "pending" and pending["receipts"][0]["status"] == "deferred"
    other = Storage(w.root.parent / "retry", client=w.s3, bucket=w.bucket)
    other.open_snapshot()
    other.begin_update()
    other.ensure(["state.json"])
    clean = Lake(other.root, storage=other)
    assert clean.state.pop("incremental_pending") is True
    assert "unverified" not in clean.state
    clean.save()
    other.push()
    accepted = next(revisions(other))
    assert accepted["state"] == "published" and accepted["parent"] == pending["version"]


def test_calendar_cross_year_reuses_verified_old_day_but_corrects_on_change(pair):
    w, marker = pair
    w.ensure(["state.json"])
    day = "2025-12-31"
    first = dict(Date=day, HolDiv="0")
    lake = Lake(w.root, storage=w)
    lake.replace("calendar", normalize("calendar", [first], now()))
    w.push()
    other = Storage(w.root.parent / "calendar", client=w.s3, bucket=w.bucket)
    other.open_snapshot()
    other.begin_update()
    other.ensure(["state.json"])
    lake = Lake(other.root, storage=other)
    old = "clean/calendar/2025-12.parquet"
    lake._quality_index = dict(
        parts={
            old: dict(calendar={day: "0"}, calendar_fields=["Date", "HolDiv", "_row_hash", "_observed_at"])
        }
    )

    class Feed:
        def pages(self, *args):
            yield {"data": [first, dict(Date="2026-01-01", HolDiv="0")]}

    pipe = Pipeline(Feed(), lake)
    assert pipe.calendar(day, "2026-01-01", refresh=True) == []
    assert lake.touched == {"clean/calendar/2026-01.parquet"} and old not in other.restored
    first["HolDiv"] = "1"
    assert pipe.calendar(day, "2026-01-01", refresh=True) == [date.fromisoformat(day)]
    assert old in lake.touched and old in other.restored
