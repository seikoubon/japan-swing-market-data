"""Synthetic month-boundary differential report tests."""

import json
import shutil

import pytest

from japan_swing_market import partial_quality as qc
from japan_swing_market.lake import Lake, digest, normalize, table, write_parquet
from japan_swing_market.report import report


def save(lake, name, day, **values):
    rows = normalize(name, [dict(Date=day, **values)], day + "T18:00:00Z")
    write_parquet(lake.root / f"clean/{name}/{day[:7]}.parquet", table(name, rows))


def manifest(lake):
    return {
        p.relative_to(lake.root).as_posix(): digest(p.read_bytes())
        for p in lake.root.rglob("*")
        if p.is_file()
    }


def seed(root):
    lake = Lake(root)
    begin, end = "2024-12-31", "2025-01-01"
    for index, d in enumerate((begin, end)):
        save(lake, "master", d, Code="11110", Mkt="0111", ProdCat="011", CoName="ABC" + str(index))
        save(lake, "prices", d, Code="11110", O=1, H=1, L=1, C=1, Vo=1, Va=1, AdjFactor=1)
        save(lake, "calendar", d, HolDiv="1")
        save(lake, "valuation", d, Code="11110", MktCap=123)
        save(lake, "options_225", d, Code="123456789", EmMrgnTrgDiv="0", IV=0.5 if index else None)
        save(lake, "margin", d, Code="11110", PubDate=d, LongVol=1)
        for name in ("prices", "master"):
            lake.state["requests"][name + d] = dict(dataset=name, params={"date": d})
    lake.state["planned_scope"] = dict(
        mode="daily",
        datasets=["prices", "master", "valuation"],
        start=begin,
        end=end,
        options_225=dict(start=begin, end=end, listed_through=end),
    )
    lake.save()
    result = qc.check(lake, {}, full=True)
    assert result["membership_changes"] == 1 and result["inventory"]["master"]["codes"] == 1
    assert result["options_225"]["iv_missing"] == 1
    return lake, manifest(lake)


@pytest.mark.parametrize("name", ["master", "prices", "valuation", "calendar", "margin", "options_225"])
def test_sparse_old_correction_full_equivalence(tmp_path, name):
    full, files = seed(tmp_path / "full")
    target = f"clean/{name}/2024-12.parquet"
    sparse = tmp_path / "sparse"
    for p in {qc.CACHE, "state.json", target} | qc.dependencies(files, [target]):
        (sparse / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(full.root / p, sparse / p)
    lake = Lake(sparse)
    assert qc.valid(lake, files)
    assert qc.days(lake)["valuation"] == {"2024-12-31", "2025-01-01"}
    assert not list(sparse.rglob("2025-01.parquet"))
    cols = dict(
        master=dict(Code="11110", Mkt="0111", ProdCat="011", CoName="ABC1"),
        prices=dict(Code="11110", O=2, H=2, L=2, C=2, Vo=1, Va=2, AdjFactor=0.5, ExRT="1"),
        valuation=dict(Code="11110", MktCap=None),
        calendar=dict(HolDiv="2"),
        margin=dict(Code="11110", LongVol=1, PubDate="2025-01-01"),
        options_225=dict(Code="123456789", EmMrgnTrgDiv="0", IV=0.1),
    )[name]
    for case in (lake, full):
        save(case, name, "2024-12-31", **cols)
    timings = {}
    partial = qc.check(lake, files, timings=timings)
    complete = report(full)
    assert timings["files_scanned"] == 1 and timings["files_reused"] == 11
    partial.pop("generated_at")
    complete.pop("generated_at")
    assert partial == complete
    assert not list(sparse.rglob("2025-01.parquet"))


def test_bad_cache_stale_rules_and_wrong_pin(tmp_path, monkeypatch):
    lake, files = seed(tmp_path)
    assert qc.valid(lake, files)
    with pytest.raises(ValueError):
        qc.valid(lake, {**files, "clean/master/2024-12.parquet": "a" * 64})
    with monkeypatch.context() as m:
        m.setattr(qc, "_rules", lambda: "updated")
        assert not qc.valid(lake, files)
        with pytest.raises(ValueError):
            qc.check(lake, files)
    (lake.root / qc.CACHE).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        qc.valid(lake, files)


def test_cross_missing_and_unexpected_incomplete_full(tmp_path):
    lake, files = seed(tmp_path)
    save(lake, "master", "2024-12-31", Code="22220", Mkt="0111", ProdCat="011", CoName="ABC")
    (lake.root / "clean/prices/2024-12.parquet").unlink()
    with pytest.raises(ValueError, match="dependency"):
        qc.check(lake, files)
    with pytest.raises(ValueError, match="Missing historical"):
        qc.check(lake, files, full=True)


def test_weekly_detects_cached_count_error(tmp_path):
    lake, files = seed(tmp_path)
    import gzip

    path = lake.root / qc.CACHE
    body = json.loads(gzip.decompress(path.read_bytes()))
    body["parts"]["clean/master/2024-12.parquet"]["rows"] += 1
    path.write_bytes(gzip.compress(json.dumps(body).encode()))
    files[qc.CACHE] = digest(path.read_bytes())
    with pytest.raises(ValueError, match="row audit"):
        qc.check(lake, files, full=True)
