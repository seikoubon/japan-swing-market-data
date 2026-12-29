"""Check saved trades, material attribution and balances independently of the signal calculations."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import json

import numpy as np
import pandas as pd

from disclosures import OUT, engine

CAPITAL = 2_000_000
SLOTS = 5


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def completed():
    results = {}
    policy_hash = engine.sha(OUT / "protocol.json")
    code_hashes = {engine.sha(path) for path in OUT.glob("*.py")}
    session = read(OUT / "session.json")
    cutoff = datetime.fromisoformat(session["stop_starting_jst"])
    for batch in sorted(OUT.glob("batch-*")):
        f = read(batch / "freeze.json")
        assert f["protocol_sha256"] == policy_hash
        assert datetime.fromisoformat(f["fixed_jst"]) < cutoff
        for field in ("signal_code_sha256", "replay_code_sha256", "provenance_code_sha256"):
            assert f[field] in code_hashes, (batch, field)
        assert f["existing_engine_sha256"] == engine.sha(engine.__file__)
        for name, digest in f.get("additional_input_sha256", {}).items():
            assert engine.sha(OUT / name) == digest
        for r in read(batch / "results.json"):
            sid = r["id"]
            assert sid not in results
            plan = next(p for p in f["plans"] if p["id"] == sid)
            results[sid] = (batch / sid, plan, r)
    patch = OUT / "correction-core"
    if patch.exists():
        freeze = read(patch / "freeze.json")
        assert datetime.fromisoformat(freeze["fixed_jst"]) < cutoff
        assert engine.sha(OUT / "batch-core/freeze.json") == freeze["original_rules_sha256"]
        for r in read(patch / "results.json"):
            sid = r["id"]
            _, plan, _ = results[sid]
            assert plan in freeze["plans"]
            results[sid] = (patch / sid, plan, r)
    return results


def nearly(left, right):
    np.testing.assert_allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float), atol=1e-6, rtol=1e-10)


def check_case(folder, summary, dates):
    d = pd.read_csv(folder / "daily.csv", parse_dates=["day"])
    o = pd.read_csv(folder / "orders.csv.gz", parse_dates=["day", "decision", "release_stamp"],
                    dtype={"code": str, "release_id": str, "release_issuer": str})
    e = pd.read_csv(folder / "signals.csv", parse_dates=["entry", "stamp"],
                    dtype={"code": str, "DiscNo": str, "release_issuer": str})
    p = pd.read_csv(folder / "releases.csv", dtype={"release_id": str, "release_issuer": str})
    assert d.day.dt.strftime("%Y-%m-%d").tolist() == list(dates[dates >= "2022-01-04"])
    assert len(d) == 490 and not d.day.duplicated().any()
    nearly(d.start, np.r_[CAPITAL, d.nav.to_numpy()[:-1]])
    nearly(d.budget, np.minimum(CAPITAL, d.start))
    nearly(d.nav, d.start + d.pnl)
    assert d.buy.between(0, SLOTS).all()
    assert o.side.eq("buy").all()
    assert o.shares.gt(0).all() and o.shares.mod(100).eq(0).all()
    assert o.filled.eq(0).where(o.filled.ne(o.shares), True).all()
    assert (o.decision < o.day).all()
    assert not o.duplicated(["day", "code"]).any()
    assert o.fee_per_share.eq(0).all() and o.special_fee.eq(0).all()
    nearly(o.reserved_yen, o.shares * o.max_open_yen)
    planned = o.merge(d[["day", "budget"]], on="day", validate="many_to_one")
    if len(o):
        assert (o.release_stamp < o.day + pd.Timedelta(hours=8, minutes=30)).all()
        nearly(planned.shares, (planned.budget / SLOTS // (planned.max_open_yen * 100)) * 100)
        expected_ceiling = [engine.base.upper(price) for price in o.reference_close]
        nearly(o.max_open_yen, expected_ceiling)
        bound = e.rename(columns={"entry": "day", "DiscNo": "release_id", "stamp": "release_stamp"})
        m = o.merge(bound[["day", "code", "release_id", "release_stamp", "score"]],
                    on=["day", "code", "release_id", "release_stamp"], validate="one_to_one", how="left")
        assert m.score.notna().all()
        nearly(m.score, m.signal_score)
        if "measured_response_day" in e.columns:
            assert (pd.to_datetime(e.measured_response_day) < e.entry).all()
    assert (d.reserved_yen <= d.budget + 1e-6).all()
    assert (d.entry_yen <= d.budget + 1e-6).all()
    filled = o.loc[o.filled.gt(0)]
    nearly(filled.pnl, (filled.close_yen - filled.open_yen) * filled.filled)
    nearly(filled.gap_pnl_yen, (filled.open_yen - filled.reference_close) * filled.filled)
    nearly(filled.entry_yen, filled.open_yen * filled.filled)
    daily_order = o.groupby("day")[["pnl", "reserved_yen", "entry_yen", "gap_pnl_yen", "locked_exit", "bound_exception"]].sum()
    daily_order = daily_order.reindex(d.day).fillna(0)
    for field, original in (("pnl", "pnl"), ("reserved_yen", "reserved_yen"), ("entry_yen", "entry_yen"),
                            ("gap_pnl_yen", "gap_pnl_yen"), ("locked_exit", "locks"), ("bound_exception", "bounds")):
        nearly(daily_order[field].to_numpy(dtype=float), d[original])
    daily_fills = filled.groupby("day").filled.count().reindex(d.day).fillna(0)
    nearly(daily_fills, d.buy)
    grouped = filled.groupby("release_id").pnl.sum().sort_index()
    nearly(grouped, p.set_index("release_id").pnl_yen.sort_index())
    nearly(p.pnl_yen.sum(), summary["total_yen"])
    nearly(d.nav.iat[-1] - CAPITAL, summary["total_yen"])
    if summary["without_best_yen"] is not None:
        nearly(summary["total_yen"] - p.pnl_yen.max(), summary["without_best_yen"])
    for year, g in d.groupby(d.day.dt.year):
        source = summary["annual"][str(year)]
        nearly(g.pnl.sum(), source["pnl_yen"])
        nearly(100 * (g.nav.iat[-1] / g.start.iat[0] - 1), source["pct"])
    assert len(filled) == summary["fills"] and filled.day.nunique() == summary["days"]
    assert len(p) == summary["traded_releases"] and int(p.pnl_yen.gt(0).sum()) == summary["winning_releases"]
    nav = np.r_[CAPITAL, d.nav]
    nearly(100 * (nav / np.maximum.accumulate(nav) - 1).min(), summary["max_dd_pct"])
    nearly(d.gap_pnl_yen.sum(), summary["opening_gap_yen_illustrative"])
    if len(filled):
        prior_cost = (filled.reference_close * filled.filled).sum()
        nearly(100 * summary["opening_gap_yen_illustrative"] / prior_cost, summary["gap_return_pct_weighted"])
        nearly(100 * summary["total_yen"] / filled.entry_yen.sum(), summary["intraday_return_pct_weighted"])
    conditions = (min(x["pnl_yen"] for x in summary["annual"].values()) > 0 and summary["days"] >= 100
                  and summary["fills"] >= 250 and summary["max_dd_pct"] >= -15 and not (summary["locked"] or summary["bounds"]))
    assert conditions == (summary["status"] == "仮登録")
    return {"orders": len(o), "filled": len(filled), "release_count": len(p), "signals": len(e),
            "final_nav": float(d.nav.iat[-1]), "files": {name: engine.sha(folder / name) for name in
                ("daily.csv", "orders.csv.gz", "signals.csv", "releases.csv", "summary.json")}}


def main(output):
    dates = np.load(engine.base.FLAGS, allow_pickle=False)["dates"]
    verified = {}
    results = completed()
    for sid, (folder, _, summary) in sorted(results.items()):
        verified[sid] = check_case(folder, summary, dates)
    counts = Counter(r["status"] for _, _, r in results.values())
    report_time = datetime.now().astimezone().isoformat()
    engine.save(output, {"as_of_jst": report_time, "cases": len(verified), "counts": counts,
                         "all_balances_and_orders_match": True, "checks": verified})
    print(len(verified), dict(counts), report_time, flush=True)


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "audit.json"
    main(target)
