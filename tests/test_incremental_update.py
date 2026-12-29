import csv
import gzip
import io
import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from moto import mock_aws

from japan_swing_market import daily_update, integrity
from japan_swing_market.catalog import DATASETS, DEFAULT_DATASETS, OPTIONS_225, OPTIONS_225_COLUMNS
from japan_swing_market.client import APIError
from japan_swing_market.daily_update import DailyUpdate, compare_clean, data_signature, retain_december_archives
from japan_swing_market.lake import Lake, canonical, digest, normalize, table, write_parquet
from japan_swing_market.pipeline import Pipeline, days
from japan_swing_market.quality_cache import CACHE_PATH
from japan_swing_market.report import report
from japan_swing_market.research import build, connect
from japan_swing_market.storage import Storage


DAY = "2026-11-13"


@pytest.mark.parametrize("name,month,batch", [
    ("prices", "202611", "2026-12-28T03:26:38+00:00"),
    ("margin", "202609", "2026-12-28T02:36:31+00:00"),
])
def test_reissue_preserves_only_existing_covered_inputs(tmp_path, monkeypatch, name, month, batch):
    lake = Lake(tmp_path)
    key = f"{name}_{month}.csv.gz"
    first = f"{month[:4]}-{month[4:]}-01"
    last = first[:-2] + "30"
    original = dict(Key=key, LastModified="2026-12-01T01:00:00+00:00", Size=99)
    old = dict(file=original, raw="raw/old", start=first, end=last)
    lake.state["bulk"][digest(canonical({"dataset": name, "key": key}))] = old
    files = {"raw/old", f"clean/{name}/{first[:7]}.parquet"}
    start, end = "2016-12-28", "2026-12-28"
    reissue = dict(original, LastModified=batch, Size=88)
    monkeypatch.setattr(daily_update, "REISSUES", {daily_update.reissue_fingerprint(reissue)})
    new = dict(reissue, Key=f"{name}_20261228.csv.gz")
    catalog = {name: [reissue, new]}
    assert retain_december_archives(catalog, lake, files, start, end) == {name: 1}
    assert Pipeline(None, lake).bulk_pending(catalog, start, end) == [dict(new, dataset=name)]
    correction = dict(reissue, LastModified="2026-12-28T04:00:00+00:00")
    assert not retain_december_archives({name: [correction]}, lake, files, start, end)
    assert not retain_december_archives({name: [dict(reissue, Size=90)]}, lake, files, start, end)
    for missing in files:
        assert not retain_december_archives({name: [reissue]}, lake, files - {missing}, start, end)
    old["end"] = first
    assert not retain_december_archives({name: [reissue]}, lake, files, start, end)
    assert old["file"] == original


def test_rights_correction_requires_exact_bytes_and_release(tmp_path):
    lake = Lake(tmp_path)
    key = "prices_201705.csv.gz"
    item = dict(Key=key, LastModified="2026-12-28T03:26:40+00:00")
    fingerprint = next(iter(daily_update.RIGHTS_CORRECTIONS))
    entry = {"raw": f"raw/prices/{fingerprint}.csv-gzip.gz"}
    lake.state["bulk"][digest(canonical({"dataset": "prices", "key": key}))] = entry
    assert daily_update.price_reference_work(lake, [item]) == ([], [("87370", "2017-05-18")])
    later = dict(item, LastModified="2026-12-29T03:26:40+00:00")
    assert daily_update.price_reference_work(lake, [later])[1] == []
    entry["raw"] = "raw/prices/changed.csv-gzip.gz"
    assert daily_update.price_reference_work(lake, [item])[1] == []


def price(code="86970", close=100):
    return {"Date": DAY, "Code": code, "O": 100, "H": 110, "L": 90, "C": close,
            "Vo": 1000, "Va": close * 1000, "AdjFactor": 1}


class Feed:
    def __init__(self):
        self.rows = {
            "prices": [price(), price("72030")],
            "master": [{"Date": DAY, "Code": c, "Mkt": "0111", "ProdCat": "011", "CoName": "fixture"}
                       for c in ("86970", "72030")],
            "indices": [{"Date": DAY, "Code": "0000", "C": 100}],
            "valuation": [{"Date": DAY, "Code": "86970", "MktCap": 100}],
            "short_ratio": [{"Date": DAY, "S33": "0001"}],
            OPTIONS_225: [{**dict.fromkeys(sorted(OPTIONS_225_COLUMNS), ""), "Date": DAY,
                           "Code": "130060018", "EmMrgnTrgDiv": "002", "IV": "20"}],
        }
        self.versions = {name: "v1" for name in self.rows}
        self.downloads = []
        self.api_calls = []

    def payload(self, name):
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(self.rows[name][0]))
        writer.writeheader()
        writer.writerows(self.rows[name])
        return gzip.compress(out.getvalue().encode(), mtime=0)

    def pages(self, endpoint, params):
        self.api_calls.append((endpoint, params))
        if endpoint == "/markets/calendar":
            yield {"data": [{"Date": str(d), "HolDiv": "1" if str(d) == DAY else "0"}
                            for d in days(params["from"], params["to"])]}
        elif endpoint == "/bulk/list":
            name = next(n for n, spec in DATASETS.items() if spec.endpoint == params["endpoint"])
            yield {"data": [{"Key": f"{name}_20261113.csv.gz", "LastModified": self.versions[name],
                             "Size": len(self.payload(name))}] if name in self.rows else []}
        elif endpoint == "/equities/bars/daily" and "code" in params:
            yield {"data": [{**r, "AdjC": r["C"]} for r in self.rows["prices"]
                            if r["Code"] == params["code"]]}
        elif endpoint == "/fins/summary" and set(params) == {"date"}:
            yield {"data": []}
        else:
            raise AssertionError(f"Unexpected broad API acquisition {endpoint}: {params}")

    def download(self, key):
        self.downloads.append(key)
        name = key.rsplit("_", 1)[0]
        return self.payload(name)


def certify_seed(storage):
    """Make the fixture's simulated audit date carry real verified object evidence."""
    stamp = Lake(storage.root).state["incremental_update"]["full_integrity_at"]
    day = datetime.fromisoformat(stamp).astimezone(ZoneInfo("Asia/Tokyo")).date()
    parent = storage.open_snapshot()
    integrity.verify(storage, integrity.plan(parent["files"], parent.get("integrity"), day))
    storage.begin_update("weekly_integrity")
    storage.push()
    storage.open_snapshot()


def seed(tmp_path, s3, feed):
    storage = Storage(tmp_path / "seed", client=s3, bucket="market-test")
    storage.pull(allow_empty=True)
    lake = Lake(storage.root)
    pipe = Pipeline(feed, lake)
    pipe.bulk((*DEFAULT_DATASETS, OPTIONS_225), DAY, DAY, max_files=100)
    lake.state.update({"smoke_passed": "fixture", "planned_scope": {
        "mode": "daily", "start": DAY, "end": DAY, "datasets": list(DEFAULT_DATASETS)}})
    build(lake)
    refs = [{"Code": r["Code"], "Date": date.fromisoformat(DAY), "C": r["C"], "AdjC": r["C"]}
            for r in feed.rows["prices"]]
    write_parquet(storage.root / "references/prices-api.parquet", pa.Table.from_pylist(refs))
    result = report(lake)
    assert result["errors"] == 0 and result["coverage_complete"]
    files = {p.relative_to(storage.root).as_posix(): digest(p.read_bytes())
             for p in storage.root.rglob("*") if p.is_file()}
    lake.state["incremental_update"] = {
        "version": 1,
        "data_signature": data_signature(files),
        "quality_sha": digest((storage.root / "reports/latest.json").read_bytes()),
        "full_integrity_at": "2026-11-13T23:00:00+00:00"}
    lake.save()
    storage.push()
    certify_seed(storage)
    feed.downloads.clear()
    feed.api_calls.clear()
    return storage


@pytest.fixture
def remote(tmp_path):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="market-test")
        feed = Feed()
        seeded = seed(tmp_path, s3, feed)
        worker = Storage(tmp_path / "worker", client=s3, bucket="market-test")
        yield seeded, worker, feed


def test_no_change_reads_only_metadata_and_never_republishes(remote):
    seeded, worker, feed = remote
    before = worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read()
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    after = worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read()
    assert result["status"] == "unchanged" and before == after
    assert feed.downloads == []
    assert worker.metrics["files"] == 2
    assert not (worker.root / "raw").exists()
    assert not (worker.root / "clean").exists()
    assert len(feed.api_calls) == 13  # One calendar query, twelve small catalogs.


@pytest.mark.parametrize(("today", "closed_days"), [
    ("2026-11-16", ["2026-11-14", "2026-11-15"]),
    ("2026-11-17", ["2026-11-14", "2026-11-15", "2026-11-16"]),
])
def test_closed_financials_published_with_or_without_disclosures(remote, monkeypatch, today, closed_days):
    seeded, worker, feed = remote
    pages = feed.pages
    disclosed = {"DiscDate": closed_days[-1], "Code": "86970", "DiscNo": "1", "DiscTime": "15:00"}
    received = []

    def financial_pages(endpoint, params):
        if endpoint == "/fins/summary":
            received.append(params["date"])
            yield {"data": [disclosed] if params["date"] == disclosed["DiscDate"] else []}
        else:
            yield from pages(endpoint, params)

    monkeypatch.setattr(feed, "pages", financial_pages)
    before = json.loads(seeded.marker.read_text())["files"]
    result = DailyUpdate(worker, feed, today).run()
    after = json.loads(worker.marker.read_text())["files"]
    assert result["published_snapshot"] == "passed"
    assert received == closed_days
    state = json.loads((worker.root / "state.json").read_text())
    assert sorted(state["incremental_update"]["closed_financials"]) == closed_days
    assert all(after[path] == blob for path, blob in before.items() if path.startswith("raw/"))
    requests = {r["params"]["date"]: r for r in state["requests"].values() if r["dataset"] == "financials"}
    assert [requests[d]["count"] for d in closed_days] == [0] * (len(closed_days) - 1) + [1]
    with connect(Lake(worker.root)) as db:
        assert db.execute("SELECT DiscDate, Code FROM financials").fetchall() == [
            (date.fromisoformat(closed_days[-1]), "86970")]

    retry = Storage(worker.root.parent / "retry", client=worker.s3, bucket=worker.bucket)
    assert DailyUpdate(retry, feed, today).run()["status"] == "unchanged"
    assert received == closed_days


def test_closed_evening_disclosures_are_refreshed_after_final_release(remote, monkeypatch):
    _, worker, feed = remote
    with monkeypatch.context() as clock:
        clock.setattr("japan_swing_market.daily_update.now", lambda: "2026-11-15T19:35:00+09:00")
        assert DailyUpdate(worker, feed, "2026-11-15", end="2026-11-15", jst_hour=19).run()["status"] == "succeeded"
    evening = json.loads((worker.root / "state.json").read_text())["incremental_update"]["closed_financials"]
    assert evening == dict.fromkeys(("2026-11-14", "2026-11-15"), "2026-11-15T19:35:00+09:00")

    feed.api_calls.clear()
    retry = Storage(worker.root.parent / "retry", client=worker.s3, bucket=worker.bucket)
    with monkeypatch.context() as clock:
        clock.setattr("japan_swing_market.daily_update.now", lambda: "2026-11-16T04:05:00+09:00")
        assert DailyUpdate(retry, feed, "2026-11-16").run()["status"] == "succeeded"
    assert [params["date"] for path, params in feed.api_calls if path == "/fins/summary"] == ["2026-11-15"]
    final = json.loads((retry.root / "state.json").read_text())["incremental_update"]["closed_financials"]
    assert final == {**evening, "2026-11-15": "2026-11-16T04:05:00+09:00"}


@pytest.mark.parametrize(("today", "earliest"), [
    ("2026-11-30", "2016-11-30"),
    ("2028-02-29", "2018-02-28"),
])
def test_refresh_calendar_stays_within_rolling_entitlement(remote, monkeypatch, today, earliest):
    _, worker, feed = remote
    pages = feed.pages

    def enforce_entitlement(endpoint, params):
        if endpoint == "/markets/calendar" and params["from"] < earliest:
            raise APIError("HTTP 400 at /markets/calendar")
        yield from pages(endpoint, params)

    monkeypatch.setattr(feed, "pages", enforce_entitlement)
    feed.versions["prices"] = "v2"
    result = DailyUpdate(worker, feed, today, end=DAY).run()

    assert ("/markets/calendar", {"from": earliest, "to": DAY}) in feed.api_calls
    assert result["published_snapshot"] == "passed"


@mock_aws
def test_bulk_correction_without_mktcap_publishes_without_losing_listed_caps(tmp_path):
    s3 = boto3.client("s3", region_name="us-east-1")
    s3.create_bucket(Bucket="market-test")
    feed = Feed()
    feed.rows["prices"] = [{**row, "MktCap": 12_000_000} for row in feed.rows["prices"]]
    seeded = seed(tmp_path, s3, feed)
    old = pq.read_table(seeded.root / "clean/prices/2026-11.parquet").to_pylist()
    feed.rows["prices"] = [price(close=101), price("72030")]
    feed.versions["prices"] = "v2"
    worker = Storage(tmp_path / "worker", client=s3, bucket="market-test")
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    assert result["status"] == "succeeded" and result["published_snapshot"] == "passed"
    new = pq.read_table(worker.root / "clean/prices/2026-11.parquet").to_pylist()
    assert [r["MktCap"] for r in new] == ["12000000", "12000000"]
    assert [r["_mktcap_row_hash"] for r in new] == [r["_row_hash"] for r in old]
    assert [r["_mktcap_observed_at"] for r in new] == [r["_observed_at"] for r in old]
    assert [r["C"] for r in new] == [100, 101]
    lake = Lake(worker.root)
    entry = next(item for item in lake.state["bulk"].values() if item["dataset"] == "prices")
    assert "MktCap" not in gzip.decompress(gzip.decompress((worker.root / entry["raw"]).read_bytes())).decode().splitlines()[0]
    with connect(lake) as db:
        assert db.execute("SELECT market_cap_listed_yen,market_cap_net_yen FROM market_caps WHERE Code='86970'").fetchone() == (
            12_000_000_000_000, 100_000_000,
        )
    previous_manifest = json.loads(seeded.marker.read_bytes())["files"]
    published_manifest = json.loads(worker.marker.read_bytes())["files"]
    assert all(published_manifest[key] == value for key, value in previous_manifest.items() if key.startswith("raw/"))


def test_incremental_api_without_key_accepts_new_day_and_defers_unavailable_valuation(remote, monkeypatch):
    _, worker, feed = remote
    next_day = "2026-11-16"
    originals = feed.pages
    download = feed.download
    feed.versions["valuation"] = "v2"
    request = {"outage": True}

    def requested(key):
        if request["outage"] and key.startswith("valuation_"):
            raise APIError("mock transport outage")
        return download(key)

    def pages(endpoint, params):
        if endpoint == "/markets/calendar":
            yield {"data": [{"Date": str(day), "HolDiv": "1" if str(day) in (DAY, next_day) else "0"}
                            for day in days(params["from"], params["to"])]}
        elif params.get("date") == next_day:
            dataset = next(name for name, spec in DATASETS.items() if endpoint == spec.endpoint)
            if dataset == "valuation" and request["outage"]:
                yield {"data": []}
                return
            yield {"data": [{**r, "Date": next_day} for r in feed.rows[dataset]]}
        else:
            yield from originals(endpoint, params)

    monkeypatch.setattr(feed, "download", requested)
    monkeypatch.setattr(feed, "pages", pages)
    result = DailyUpdate(worker, feed, "2026-11-17").run()
    lake = Lake(worker.root)
    assert result["status"] == "succeeded" and result["published_snapshot"] == "passed"
    assert result["valuation_bulk_deferred"] and result["valuation_degraded"]
    assert list(result["valuation_daily_failures"]) == [next_day]
    assert lake.state["incremental_update"]["end"] == next_day
    report_data = json.loads((worker.root / "reports/latest.json").read_bytes())
    assert report_data["core_coverage_complete"] and not report_data["coverage_complete"]
    with connect(lake) as db:
        assert db.execute("SELECT count(*) FROM market_caps WHERE Date=? AND market_cap_listed_yen IS NULL "
                          "AND market_cap_net_yen IS NULL", [next_day]).fetchone() == (2,)
    request["outage"] = False
    repaired = DailyUpdate(worker, feed, "2026-11-17").run()
    assert repaired["status"] == "succeeded" and not repaired["valuation_daily_failures"]
    assert json.loads((worker.root / "reports/latest.json").read_bytes())["coverage_complete"]
    assert feed.downloads == ["valuation_20261113.csv.gz"]


def test_metadata_regeneration_does_not_overwrite_raw_or_observation_times(remote):
    seeded, worker, feed = remote
    before = json.loads(seeded.marker.read_text())["files"]
    feed.versions["prices"] = "v2"
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    assert result["status"] == "unchanged"
    assert feed.downloads == ["prices_20261113.csv.gz"]
    after = json.loads(worker.marker.read_text())["files"]
    assert all(after[p] == h for p, h in before.items() if p.startswith("raw/"))
    assert after["clean/prices/2026-11.parquet"] == before["clean/prices/2026-11.parquet"]
    assert result["content_probe"]["unchanged"]
    assert worker.metrics["files"] == 2
    assert not (worker.root / "clean").exists()
    assert result["validation"] == "reused_verified_snapshot"
    second = Storage(worker.root.parent / "second", client=worker.s3, bucket=worker.bucket)
    assert DailyUpdate(second, feed, "2026-11-14").run()["status"] == "unchanged"


def test_correction_changes_only_its_query_scope_and_retains_old_raw(remote):
    seeded, worker, feed = remote
    before = json.loads(seeded.marker.read_text())["files"]
    feed.rows["prices"][0] = price(close=101)
    feed.versions["prices"] = "v2"
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    assert result["status"] == "succeeded" and result["quality_errors"] == 0
    assert feed.downloads == ["prices_20261113.csv.gz"]
    after = json.loads(worker.marker.read_text())["files"]
    assert after["clean/prices/2026-11.parquet"] != before["clean/prices/2026-11.parquet"]
    assert all(after[p] == h for p, h in before.items() if p.startswith("raw/"))
    restored = Storage(worker.root.parent / "restored", client=worker.s3, bucket=worker.bucket)
    restored.pull()
    assert report(Lake(restored.root))["errors"] == 0


def test_next_daily_run_reuses_published_row_checks(remote):
    _, worker, feed = remote
    feed.rows["prices"][0] = price(close=101)
    feed.versions["prices"] = "v2"
    cold = DailyUpdate(worker, feed, "2026-11-14").run()
    assert cold["quality_profile"]["files_reused"] == 0
    assert cold["reference_rebuild"] == "audit" and cold["reference_months_checked"] > 0
    assert not cold["reference_reused"] and cold["measurement_saved"]
    assert CACHE_PATH in json.loads(worker.marker.read_text())["files"]

    next_worker = Storage(worker.root.parent / "next-worker", client=worker.s3, bucket=worker.bucket)
    feed.rows["prices"][0] = price(close=102)
    feed.versions["prices"] = "v3"
    warm = DailyUpdate(next_worker, feed, "2026-11-14").run()
    assert warm["reference_rebuild"] == "incremental" and warm["reference_months_checked"] == 1
    assert not warm["reference_reused"] and warm["measurement_saved"]
    assert warm["quality_profile"]["files_reused"] > 0
    assert warm["quality_profile"]["files_scanned"] > 0
    saved = json.loads((next_worker.root / "reports/latest.json").read_text())
    checked = report(Lake(next_worker.root))
    del saved["generated_at"], checked["generated_at"]
    assert saved == checked


def test_repacked_identical_csv_reads_only_one_verified_raw_without_publication(remote):
    seeded, worker, feed = remote
    original = worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read()
    payload = feed.payload
    feed.payload = lambda name: (gzip.compress(gzip.decompress(payload(name)), mtime=1)
                                 if name == "prices" else payload(name))
    feed.versions["prices"] = "repacked"
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    assert result["status"] == "unchanged" and result["content_probe"]["unchanged"]
    assert worker.metrics["files"] == 3  # State, quality and one SHA-verified Raw blob.
    assert not (worker.root / "clean").exists()
    assert worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read() == original


def test_options_corrected_bulk_preserves_string_keys_and_reports_iv(remote):
    seeded, worker, feed = remote
    key = f"{OPTIONS_225}_20261113.csv.gz"
    feed.rows[OPTIONS_225].append({**feed.rows[OPTIONS_225][0], "EmMrgnTrgDiv": "001", "IV": ""})
    feed.versions[OPTIONS_225] = "options-correction"
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    assert result["status"] == "succeeded"
    assert feed.downloads == [key]
    quality = result[OPTIONS_225]
    assert quality["rows"] == 2 and quality["sessions"] == quality["expected_sessions"] == 1
    assert not quality["missing_sessions"] and quality["duplicate_keys"] == 0 and quality["iv_missing"] == 1
    path = "clean/options_225/2026-11.parquet"
    assert result["published_parquet_rows"][path] == 2
    assert seeded.marker.exists()
    feed.downloads.clear()
    retry = Storage(worker.root.parent / "options-retry", client=worker.s3, bucket=worker.bucket)
    assert DailyUpdate(retry, feed, "2026-11-14").run()["status"] == "unchanged"
    assert feed.downloads == []


def test_options_pending_after_publication_time_allow_retry_on_next_run(remote):
    _, worker, feed = remote
    pages = feed.pages

    def next_session(endpoint, params):
        for page in pages(endpoint, params):
            if endpoint == "/markets/calendar":
                for row in page["data"]:
                    if row["Date"] == "2026-11-16":
                        row["HolDiv"] = "2"
            yield page

    feed.pages = next_session
    result = DailyUpdate(worker, feed, "2026-11-17").run()
    assert result["status"] == "succeeded"
    assert result[OPTIONS_225]["publication_due_through"] == "2026-11-16"
    assert result[OPTIONS_225]["pending_sessions"] == ["2026-11-16"]
    assert feed.downloads == []


def test_options_reject_identical_duplicate_keys(remote):
    _, worker, feed = remote
    feed.rows[OPTIONS_225].append(dict(feed.rows[OPTIONS_225][0]))
    feed.versions[OPTIONS_225] = "duplicate"
    with pytest.raises(ValueError, match="options_225: 1 quality errors"):
        DailyUpdate(worker, feed, "2026-11-14").run()


def test_shadow_accepts_source_scoped_corrections_but_rejects_changes_elsewhere(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    original = [price(), {**price(), "Date": "2026-11-12"}]
    corrected = [{**price(), "C": 101}, original[1]]
    for root, rows in ((before, original), (after, corrected)):
        write_parquet(root / "prices/2026-11.parquet", table("prices", normalize("prices", rows, "t")))
    with pytest.raises(ValueError, match="Shadow business rows differ: prices"):
        compare_clean(before, after)
    result = compare_clean(before, after, {"prices": [DAY]})
    assert not result["prices"]["equal"] and result["prices"]["untouched_equal"]
    corrected[1] = {**corrected[1], "C": 102}
    write_parquet(after / "prices/2026-11.parquet", table("prices", normalize("prices", corrected, "t")))
    with pytest.raises(ValueError, match="Shadow business rows differ: prices"):
        compare_clean(before, after, {"prices": [DAY]})


def test_initial_publication_compares_untouched_rows_before_writing(remote):
    seeded, worker, feed = remote
    lake = Lake(seeded.root)
    lake.state.pop("incremental_update")
    lake.save()
    seeded.push()
    feed.rows["prices"][0] = price(close=101)
    feed.versions["prices"] = "corrected"
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    assert result["semantic_comparison"]["prices"]["untouched_equal"]
    assert result["published_snapshot"] == "passed"


def test_failed_initial_comparison_never_publishes_a_checkpoint(remote, monkeypatch):
    seeded, worker, feed = remote
    lake = Lake(seeded.root)
    lake.state.pop("incremental_update")
    lake.save()
    seeded.push()
    old = worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read()

    def unexpected_change(lake):
        build(lake)
        rows = [{"Date": DAY, "Code": c, "Mkt": "0111", "ProdCat": "011", "CoName": "wrong"}
                for c in ("86970", "72030")]
        lake.replace("master", normalize("master", rows, "t"), dates={date.fromisoformat(DAY)})

    monkeypatch.setattr("japan_swing_market.daily_update.build", unexpected_change)
    with pytest.raises(ValueError, match="Shadow business rows differ: master"):
        DailyUpdate(worker, feed, "2026-11-14").run()
    assert worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read() == old


def test_failed_source_is_checkpointed_without_marking_success(remote):
    seeded, worker, feed = remote
    original = json.loads(seeded.marker.read_text())["files"]
    feed.rows["prices"][0] = price(close=200)
    feed.versions["prices"] = "bad-correction"
    with pytest.raises(ValueError, match="quality errors"):
        DailyUpdate(worker, feed, "2026-11-14").run()
    after = json.loads(worker.marker.read_text())["files"]
    assert after["clean/prices/2026-11.parquet"] == original["clean/prices/2026-11.parquet"]
    assert json.loads((worker.root / "state.json").read_text())["incremental_pending"] is True
    assert len([p for p in after if p.startswith("raw/")]) > len(
        [p for p in original if p.startswith("raw/")])
    other = Storage(worker.root.parent / "retry", client=worker.s3, bucket=worker.bucket)
    feed.downloads.clear()
    with pytest.raises(ValueError, match="quality errors"):
        DailyUpdate(other, feed, "2026-11-14").run()
    assert feed.downloads == []  # Invalid original was retained and reused.


def test_partial_publication_refuses_non_raw_loss_and_raw_changes(remote):
    seeded, worker, _ = remote
    marker = worker.open_snapshot()
    worker.restore(p for p in marker["files"] if not p.startswith("raw/"))
    path = worker.root / "clean/prices/2026-11.parquet"
    content = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match="missing non-Raw"):
        worker.push()
    path.write_bytes(content)
    raw = next(p for p in marker["files"] if p.startswith("raw/") and p.endswith(".gz"))
    worker.restore_file(raw).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Immutable Raw"):
        worker.push()


def test_probe_and_shadow_do_not_write_r2(remote):
    seeded, worker, feed = remote
    original = worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read()
    feed.versions["prices"] = "v2"
    assert DailyUpdate(worker, feed, "2026-11-14", mode="probe").run()["status"] == "probed"
    shadow = Storage(worker.root.parent / "shadow", client=worker.s3, bucket=worker.bucket)
    assert DailyUpdate(shadow, feed, "2026-11-14", mode="shadow").run()["status"] == "shadow_passed"
    assert worker.s3.get_object(Bucket=worker.bucket, Key=worker.key("latest.json"))["Body"].read() == original


def test_raw_audit_catches_up_after_missing_its_due_day(remote):
    seeded, worker, feed = remote
    lake = Lake(seeded.root)
    lake.state["incremental_update"]["full_integrity_at"] = "2026-11-01T00:00:00+00:00"
    lake.save()
    seeded.push()
    result = DailyUpdate(worker, feed, "2026-11-14").run()
    assert result["integrity_audit_due"] and result["status"] == "succeeded"
    assert (worker.root / "raw").exists()
    assert feed.downloads == []


@pytest.mark.parametrize("today,status", [("2026-11-14", "unchanged"), ("2026-11-15", "succeeded")])
def test_integrity_interval_uses_japanese_calendar_day(remote, today, status):
    seeded, worker, feed = remote
    lake = Lake(seeded.root)
    # 06:17 JST on Nov 8 is still Nov 7 in UTC; do not audit a day early.
    lake.state["incremental_update"]["full_integrity_at"] = "2026-11-07T21:17:00+00:00"
    lake.save()
    seeded.push()
    certify_seed(seeded)
    assert DailyUpdate(worker, feed, today).run()["status"] == status


def test_unavailable_calendar_is_not_assumed_to_be_a_holiday(remote):
    _, worker, feed = remote
    pages = feed.pages

    def broken(endpoint, params):
        if endpoint == "/markets/calendar":
            yield {"data": []}
        else:
            yield from pages(endpoint, params)

    feed.pages = broken
    with pytest.raises(ValueError, match="Calendar range is incomplete"):
        DailyUpdate(worker, feed, "2026-11-14").run()


def test_seventh_day_and_legacy_full_audit_produce_same_business_result(remote):
    seeded, worker, feed = remote
    before = seeded._marker()["files"]
    historical = {p for p in before if p.startswith("raw/")}
    weekly = DailyUpdate(worker, feed, "2026-11-21", end=DAY, mode="shadow").run()
    assert weekly["audit"]["weekly"] and not weekly["audit"]["raw"]
    # New receipts may create raw/ on either run. Compare restored historical paths only.
    assert historical and historical.isdisjoint(worker.restored)
    # An older publisher carries identical inputs, but no byte-proof for Raw.
    seeded.push()
    assert seeded._marker()["files"] == before
    other = Storage(worker.root.parent / "full", client=worker.s3, bucket=worker.bucket)
    full = DailyUpdate(other, feed, "2026-11-21", end=DAY, mode="shadow").run()
    assert full["audit"]["raw"] and historical <= other.restored
    for key in ("status", "inventory", "quality_errors", "semantic_comparison", "expected_session"):
        assert weekly[key] == full[key]
    def business_rows(storage):
        result = {}
        for path in (storage.root / "clean").rglob("*.parquet"):
            table = pq.read_table(path)
            # The same feed is acquired at different wall-clock times.
            result[path.relative_to(storage.root)] = table.select(
                [name for name in table.column_names if name != "_observed_at"])
        return result

    left, right = business_rows(worker), business_rows(other)
    assert left and left.keys() == right.keys()
    assert all(left[path].equals(right[path]) for path in left)
