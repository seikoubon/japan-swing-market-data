"""Describe concentration and concurrent TOPIX moves for the already saved candidate orders."""
from itertools import combinations

import duckdb
import pandas as pd

from audit import completed, nearly, read
from disclosures import DATA, OUT, engine


def topix():
    prices = sorted(p for p in (DATA / "clean/indices").glob("*.parquet")
                    if "2021-12" <= p.stem <= "2023-12")
    hashes = {p.relative_to(DATA).as_posix(): engine.sha(p) for p in prices}
    master = read(DATA / ".remote.json")["files"]
    assert all(master.get(p) == h for p, h in hashes.items())
    with duckdb.connect(config={"threads": 2}) as con:
        indices = con.read_parquet(list(map(str, prices)), union_by_name=True)
        index = indices.filter("Code='0000'").project('Date,"O","C"').order("Date").df()
    assert not index.Date.duplicated().any() and index.O.gt(0).all() and index.C.gt(0).all()
    index["opening_return"] = index.O.div(index.C.shift()) - 1
    index["intraday_return"] = index.C.div(index.O) - 1
    return index, hashes


def main():
    index, hashes = topix()
    rows = completed()
    output = {}
    used = {}
    for key, (folder, _, r) in rows.items():
        if not all(y["pnl_yen"] > 0 for y in r["annual"].values()):
            continue
        orders = pd.read_csv(folder / "orders.csv.gz", parse_dates=["day"],
                             dtype={"code": str, "release_id": str})
        fills = orders[orders.filled.gt(0)].copy()
        joined = fills.merge(index, left_on="day", right_on="Date", validate="many_to_one", how="left")
        assert joined.intraday_return.notna().all() and joined.opening_return.notna().all()
        used[key] = set(zip(fills.day.dt.strftime("%Y-%m-%d"), fills.code))
        detail = {}
        for label, z in [("all", joined), *((str(k), g) for k, g in joined.groupby(joined.day.dt.year))]:
            open_cap = z.entry_yen.sum()
            close_cap = (z.reference_close * z.filled).sum()
            idx_open = (z.intraday_return * z.entry_yen).sum()
            idx_gap = (z.opening_return * z.reference_close * z.filled).sum()
            events = z.groupby("release_id").pnl.sum()
            biggest = events[events.gt(0)].max()
            detail[label] = {
                "trades": len(z), "days": z.day.nunique(), "stock_intraday_yen": z.pnl.sum(),
                "stock_intraday_pct_weighted": 100 * z.pnl.sum() / open_cap,
                "topix_intraday_pct_weighted": 100 * idx_open / open_cap,
                "stock_gap_pct_weighted": 100 * z.gap_pnl_yen.sum() / close_cap,
                "topix_gap_pct_weighted": 100 * idx_gap / close_cap,
                "stock_minus_topix_intraday_pct": 100 * (z.pnl.sum() - idx_open) / open_cap,
                "after_largest_positive_event_yen": z.pnl.sum() - biggest if pd.notna(biggest) else None,
            }
        sample = pd.read_csv(folder / "signals.csv", dtype={"code": str, "DiscNo": str})
        valid = sample.merge(fills, left_on=["code", "DiscNo"], right_on=["code", "release_id"],
                             validate="one_to_one")
        assert len(valid) == len(fills)
        bydoc = valid.groupby("DocType").pnl.agg(["count", "sum"]).to_dict("index")
        grouped = fills.groupby("release_id").pnl.sum()
        tied = grouped.eq(grouped.max())
        result = {
            "timing_comparison": detail, "by_disclosure_type": bydoc,
            "securities": fills.code.nunique(), "best_cohort_count": int(tied.sum()),
            "best_cohort_ids": grouped[tied].index.to_list(),
            "without_all_tied_best_yen": grouped.sum() - grouped[tied].sum(),
        }
        if key == "IDR01":
            left = pd.to_datetime(valid.CurFYEn) - pd.to_datetime(valid.stamp).dt.normalize()
            result["days_to_fy_end"] = {"min": int(left.dt.days.min()), "median": float(left.dt.days.median()),
                                        "max": int(left.dt.days.max()), "within_30d": int(left.dt.days.le(30).sum())}
        nearly(detail["all"]["stock_intraday_yen"], r["total_yen"])
        output[key] = result
    engine.save(OUT / "promising-diagnostics.json", {
        "method": "同日に約定した銘柄の金額でTOPIXの同じ区間の騰落率を加重した参考比較。"
                  "約定・登録条件や費用は変更しない。",
        "topix": hashes, "cases": output,
        "common_day_security": {f"{a}-{b}": len(used[a] & used[b]) for a, b in combinations(used, 2)},
    })
    for key, bits in output.items():
        print(key, bits["timing_comparison"]["all"], bits["by_disclosure_type"], flush=True)


if __name__ == "__main__":
    main()
