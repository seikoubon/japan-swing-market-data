"""Isolated price controls, including a historical factor between two sparse reference dates."""
from datetime import date
import json

import pyarrow as pa
import pytest

from japan_swing_market.lake import Lake, canonical, digest, write_parquet
from japan_swing_market.reference_delta import CACHE, REFERENCE, reconcile_prices, refresh_references
from japan_swing_market.research import build

FIRST = "2024-12-30"
EVENT = "2025-01-07"
LAST = "2025-02-03"


def price(lake, day, close, factor=1.):
    row = {"Code": "11110", "Date": date.fromisoformat(day), "C": close, "AdjFactor": factor}
    write_parquet(lake.root / f"clean/prices/{day[:7]}.parquet", pa.Table.from_pylist([row]))


def refs(lake):
    data = [
        {"Code": "11110", "Date": date.fromisoformat(day), "C": value, "AdjC": 300.}
        for day, value in [(FIRST, 600.), (LAST, 300.)]
    ]
    write_parquet(lake.root / REFERENCE, pa.Table.from_pylist(data))


def manifest(lake):
    return {path.relative_to(lake.root).as_posix(): digest(path.read_bytes())
            for path in [*lake.files("prices"), lake.root / REFERENCE, lake.root / CACHE] if path.is_file()}


def archive(lake):
    price(lake, FIRST, 600.)
    price(lake, EVENT, 300., .5)
    price(lake, LAST, 300.)
    refs(lake)
    build(lake)
    partial = dict(files=manifest(lake), restore=None, dirty=set(), audit=True)
    result = reconcile_prices(lake, lake.root / REFERENCE, partial=partial)
    assert result["checked"] == 2 and result["mismatches"] == 0
    return manifest(lake)


def setup(tmp_path):
    original = Lake(tmp_path / "prior")
    files = archive(original)
    worker = Lake(tmp_path / "current")
    restored = []

    def restore(paths):
        for p in paths:
            restored.append(p)
            target = worker.root / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((original.root / p).read_bytes())

    return worker, dict(files=files, restore=restore, dirty=set(), audit=False), restored


def test_reuse_no_data_io(tmp_path):
    lake, p, fetched = setup(tmp_path)
    assert reconcile_prices(lake, lake.root / REFERENCE, partial=p)["checked"] == 2
    assert p["reference_reused"] and fetched == [CACHE]
    assert not lake.files("prices") and not (lake.root / REFERENCE).exists()


def test_correction_between_sample_dates(tmp_path):
    lake, p, fetched = setup(tmp_path)
    price(lake, EVENT, 300., .3)
    p["dirty"].add(EVENT[:7])
    with pytest.raises(ValueError, match="reconciliation failed"):
        reconcile_prices(lake, lake.root / REFERENCE, partial=p)
    assert f"clean/prices/{EVENT[:7]}.parquet" not in fetched
    assert digest((lake.root / CACHE).read_bytes()) == p["files"][CACHE]


def test_partial_refresh_excludes_intermediate_and_prior_months(tmp_path):
    lake, p, fetched = setup(tmp_path)
    price(lake, LAST, 300.)
    p["dirty"].add(LAST[:7])
    called = []

    class Client:
        def pages(self, endpoint, params):
            called.append(params["code"])
            yield {"data": [{"Date": LAST, "Code": params["code"], "C": 300., "AdjC": 300.}]}

    out = refresh_references(Client(), lake, LAST, LAST, partial=p)
    assert set(called) == {"72030", "86970"}
    assert fetched == [CACHE] and out.is_file()
    # This fixture has no matching benchmark prices. Reject rather than silently report success.
    with pytest.raises(ValueError, match="No usable"):
        reconcile_prices(lake, out, partial=p)
    assert fetched == [CACHE]


def test_normal_monthly_append(tmp_path):
    lake, p, fetched = setup(tmp_path)
    price(lake, LAST, 300., .5)
    p["dirty"].add(LAST[:7])

    class Client:
        def pages(self, endpoint, params):
            yield {"data": [{"Date": LAST, "Code": params["code"], "C": 300., "AdjC": 300.}]}

    out = refresh_references(Client(), lake, LAST, LAST, partial=p)
    result = reconcile_prices(lake, out, partial=p)
    assert result["checked"] == 1 and fetched == [CACHE]
    assert p["reference_months_reused"] == 2 and p["reference_months_checked"] == 1


def test_foreign_index_rejected(tmp_path):
    lake, p, fetched = setup(tmp_path)
    p["restore"]([CACHE])
    doc = json.loads((lake.root / CACHE).read_bytes())
    doc["prices"].pop(EVENT[:7])
    (lake.root / CACHE).write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="Unverified"):
        reconcile_prices(lake, lake.root / REFERENCE, partial=p)
    p["files"][CACHE] = digest((lake.root / CACHE).read_bytes())
    with pytest.raises(ValueError, match="does not cover"):
        reconcile_prices(lake, lake.root / REFERENCE, partial=p)


def test_unlisted_dirty_and_missing_inputs(tmp_path):
    lake, p, fetched = setup(tmp_path)
    p["dirty"].add("2024-12")
    with pytest.raises(ValueError, match="was not materialized"):
        reconcile_prices(lake, lake.root / REFERENCE, partial=p)
    p["dirty"].clear()
    price(lake, FIRST, 610.)
    with pytest.raises(ValueError, match="Unregistered"):
        reconcile_prices(lake, lake.root / REFERENCE, partial=p)
