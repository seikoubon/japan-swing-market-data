"""Run only the pre-registered swing holdout conditions."""

import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import traceback
from types import ModuleType

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
REPORTS = OUT.parent
FULL = REPORTS / "swing-transfer-20261120/full"
PRIOR = REPORTS / "holdout-90min-20261120-1145"
ISSUER = REPORTS / "issuer-disclosure-20261120-1408"
TOPIX = REPORTS / "topix-trade-comparison-20261120/topix-input.csv"
YEARS = ("2024", "2025")
CAPITAL = 2_000_000
sys.path.insert(0, str(FULL))
import account
from restore import RankBook, rank_day


def now():
    return datetime.now().astimezone().isoformat()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save(path, payload):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
                       encoding="utf-8")
    scratch.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class Unavailable(ValueError):
    pass


class Topix(account.Topix):
    def __init__(self, market):
        dates = [str(market.dates[t]) for t in market.sessions]
        data = pd.read_csv(TOPIX, dtype={"date": str}).set_index("date")
        assert data.index.is_unique
        data = data.reindex(dates)
        assert np.isfinite(data.to_numpy()).all() and (data.to_numpy() > 0).all()
        self.day = {date: i for i, date in enumerate(dates)}
        opening, closing = data[["open", "close"]].to_numpy().T
        self.holding_return = closing[None, :] / opening[:, None] - 1
        self.last = {year: max(i for day, i in self.day.items() if day.startswith(year)) for year in YEARS}
        self.end_date = {year: dates[i] for year, i in self.last.items()}


def reuse_account():
    path = FULL / "account.py"
    source = path.read_text(encoding="utf-8")
    for old, new in (
        ('YEARS = ("2022", "2023")', 'YEARS = ("2024", "2025")'),
        ('index.last["2023"]', 'index.last[YEARS[-1]]'),
        ('eoy["2023"]', 'eoy[YEARS[-1]]'),
    ):
        assert source.count(old) == 1
        source = source.replace(old, new)
    adapter = ModuleType("account_holdout")
    adapter.__file__ = str(path)
    exec(compile(source, str(path), "exec"), adapter.__dict__)
    return adapter


def prepare_issuer(key, market, prior, dest):
    saved = next(r for r in load(ISSUER / "registry.json")["all_results"] if r["id"] == key)
    if key == "IDR26":
        path = ISSUER / "disclosures.py"
        mod = prior.read_module("disclosures", path, dest, [
            ('"2023-12"', '"2025-12"'),
            # The SQL bound occurs twice and the documentation bound once.
            ("and {raw_value(\"DiscDate\")} between '2020-01-01' and '2023-12-31'\n            \"\"\",",
             "and {raw_value(\"DiscDate\")} between '2020-01-01' and '2025-12-31'\n            \"\"\","),
            ("'2023-12-31'\n            group by", "'2025-12-31'\n            group by"),
            ("through 2023-12-31", "through 2025-12-31"),
            ("[2022, 2023]", "[2024, 2025]"),
            ('"rows_2022_2023"', '"rows_2024_2025"'),
            ('"matched_2022_2023"', '"matched_2024_2025"'),
            ('"share-actions-through-2023.parquet"', '"share-actions-through-2025.parquet"'),
        ])
        mod.OUT = dest
        with np.load(PRIOR / "preparation/extended-calendar.npz", allow_pickle=False) as calendar:
            dates = calendar["dates"]
        dates = dates[dates <= market.dates[-1]]
        features, actions = mod.prepare(dates)
        # Feature construction above needs earlier releases. Yield calculation below
        # needs only forward event dates and the matching, contemporaneous close.
        features = features.loc[features.entry.between("2024-01-04", "2025-12-30")].copy()
        with prior.context(ISSUER, dest, True):
            score_module = module("issuer_expectations_oos", ISSUER / "signals_expectations.py")
            records = score_module.select(features, actions, market)[key]
        evidence = load(dest / "source-audit-v2.json")
        evidence["score_module_sha256"] = sha(ISSUER / "signals_expectations.py")
        evidence["dividend_helpers_sha256"] = sha(ISSUER / "signals_core.py")
        if not evidence["matched_2024_2025"]:
            raise Unavailable("2024〜2025年の財務開示を保存生データに照合できない")
    else:
        # The source contains just the designated issuers, with verified dates
        # and eligibility decisions for each release. The score code stays fixed.
        source = dest / "cancellation-source.json"
        if not source.is_file():
            raise Unavailable("丸紅・三井物産・住友商事の2024〜2025年の公表履歴を照合中")
        original = load(ISSUER / "cancellation-source.json")
        evidence = load(source)
        assert evidence["cohort"] == original["cohort"]
        if not evidence["coverage_complete"]:
            raise Unavailable(evidence["blocking_reason"])
        sys.modules["disclosures"] = mod = ModuleType("disclosures")
        mod.OUT, mod.engine = dest, account.pilot.intraday
        with prior.context(ISSUER, dest, True):
            score_module = module("issuer_cancellation_oos", ISSUER / "signals_cancellation.py")
            records = score_module.select(None, None)[key]
        evidence["score_module_sha256"] = sha(ISSUER / "signals_cancellation.py")
    raw_path = (ISSUER / saved["summary_file"]).with_name("signals.csv")
    evidence["original_signal_sha256"] = sha(raw_path)
    if records.empty:
        return lambda day: np.full(day.ids.shape, np.nan), evidence
    assert not records.duplicated(["entry", "code"]).any()
    assert (pd.to_datetime(records.stamp) < pd.to_datetime(records.entry + " 08:30")).all()
    records.to_csv(dest / "signals.csv", encoding="utf-8-sig", index=False)
    scored = {day: frame.set_index("code").score for day, frame in records.groupby("entry")}
    return lambda day: scored.get(day.entry, pd.Series(dtype=float)).reindex(day.codes).to_numpy(), evidence


def restore_scores(key, market, prior, dest):
    if key.startswith("IDR"):
        scorer, proof = prepare_issuer(key, market, prior, dest)
        return scorer, {"material": proof}
    if key == "NZ001":
        import holdout_financial as financial
        financial.OUT = dest
        scorer, proof = financial.build_signal(key, market)
        return scorer, {"material": proof, "adapter_sha256": sha(Path(financial.__file__))}
    fixed, spec = prior.protocol_for(key)
    scorer, material = prior.make_model(key, spec, market, dest, True)
    return scorer, {
        "prior_spec": str(fixed), "prior_spec_sha256": sha(fixed), "registration": spec,
        "material": material["provenance"] if material else None,
    }


def annual(curve, year, start_equity):
    daily = curve.loc[curve.date.str.startswith(year), "equity"].to_numpy(dtype=float)
    assert daily.size and np.isfinite(daily).all() and start_equity > 0
    equity = np.insert(daily, 0, start_equity)
    dd = float(min(equity / np.maximum.accumulate(equity) - 1) * 100)
    return {"opening_equity": start_equity, "ending_equity": daily[-1],
            "return_pct": (daily[-1] / start_equity - 1) * 100, "max_dd_pct": dd}


def apply_year_stats(metrics, raw, notes):
    curve = pd.DataFrame(raw["curve"])
    trades = pd.DataFrame(raw["trades"])
    orders = pd.DataFrame(raw["orders"])
    if trades.empty:
        trades = pd.DataFrame(columns=["position_id", "entry_date", "exit_date"])
    if orders.empty:
        orders = pd.DataFrame(columns=["state", "execution_date"])
    filled = orders.loc[orders.state.eq("filled")]
    open_ids = {p["id"] for p in raw["open_positions"]}
    final = [t["exit_date"] for t in raw["closed_trades"]]
    start_equity = CAPITAL
    for year in YEARS:
        column = annual(curve, year, start_equity)
        for name, value in column.items():
            metrics[f"{year}_{name}"] = float(value)
        assert math.isclose(metrics[f"{year}_pnl"], column["ending_equity"] - start_equity, abs_tol=1e-5)
        metrics[f"{year}_topix_pct"] = metrics[f"{year}_topix"] / start_equity * 100
        metrics[f"{year}_excess_pct"] = metrics[f"{year}_excess"] / start_equity * 100
        metrics[f"{year}_trades"] = sum(day.startswith(year) for day in final)
        entries = filled.execution_date.str.startswith(year)
        carry = (trades.entry_date.lt(year) & trades.exit_date.ge(year)).any()
        carry |= any(p["entry_date"] < year for p in raw["open_positions"])
        metrics[f"{year}_entries"] = int(entries.sum())
        unavailable = []
        if not entries.any() and not carry:
            unavailable.append("買付・持越しなし")
        if year == "2025" and open_ids:
            unavailable.append(f"期末未決済{len(open_ids)}件")
        if year == "2025" and raw["unresolved_valuation"]["event_count"]:
            unavailable.append(f"企業行動の未確認{raw['unresolved_valuation']['event_count']}件")
        if unavailable:
            notes.append(year + "年 " + "、".join(unavailable))
        metrics[f"{year}_pass"] = None if unavailable else bool(
            metrics[f"{year}_pnl"] > 0 and metrics[f"{year}_excess"] > 0)
        start_equity = column["ending_equity"]
    return curve, trades, orders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    protocol = load(OUT / "fixed-protocol.json")
    roster = OUT / "fixed-candidates.csv"
    assert sha(roster) == protocol["roster_sha256"]
    with roster.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    ids = list(dict.fromkeys(row["id"] for row in rows))
    if args.ids:
        assert set(args.ids) <= set(ids)
        ids = [key for key in ids if key in args.ids]
    t0 = perf_counter()
    sys.path.insert(0, str(PRIOR))
    prior = module("runner", PRIOR / "runner.py")
    prior.set_arithmetic_threads()
    market = prior.HeldoutMarket()
    market.code_index = {str(code): i for i, code in enumerate(market.codes)}
    assert [str(market.dates[t]) for t in (market.sessions[0], market.sessions[-1])] == protocol["evaluation_period"]
    prior.engine.panels = lambda data: data.sectors
    index = Topix(market)
    adapted = reuse_account()
    simulate, engine_sha = adapted.simulator()
    print(f"Market + TOPIX ready: {len(market.sessions)} sessions in {perf_counter()-t0:.1f}s", flush=True)
    for key in ids:
        start = perf_counter()
        parameters = [row for row in rows if row["id"] == key]
        base = OUT / "cases" / key
        dest = base / "inputs"
        dest.mkdir(parents=True, exist_ok=True)
        for row in parameters:
            assert sha(Path(row["baseline_source"])) == row["source_sha256"], key
        holds = sorted(int(r["hold_days"]) for r in parameters)
        slots = (int(parameters[0]["buy_slots"]), int(parameters[0]["short_slots"]))
        assert slots[0] > 0 and slots[1] == 0
        try:
            scorer, evidence = restore_scores(key, market, prior, dest)
            book = RankBook(market)
            for t in market.sessions:
                day = prior.engine.Day(market, t, market.sectors)
                ranked = rank_day(day, scorer(day), False)
                if ranked.size:
                    book.days[t] = ranked
            save(dest / "evidence.json", {
                **evidence, "frozen_roster_sha256": protocol["roster_sha256"],
                "fixed_at_jst": now(), "slots": slots, "hold_days": holds, "market": market.source_info,
                "topix_input": str(TOPIX), "topix_sha256": sha(TOPIX),
                "account_sha256": sha(FULL / "account.py"), "pilot_sha256": sha(FULL.parent / "pilot.py"),
                "execution_engine_sha256": engine_sha, "prepared_signal_days": len(book.days),
                "prepared_rank_rows": sum(len(r) for r in book.days.values()),
                "rank_signature": account.signature(book, slots, 1., None),
                "input_files": {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*"))
                                if p.is_file() and p.name != "evidence.json"},
            })
            (base / "blocked.json").unlink(missing_ok=True)
        except Exception as error:
            explanation = str(error) if isinstance(error, Unavailable) else f"{type(error).__name__}: {error}"
            save(base / "blocked.json", {"id": key, "holds": holds, "reason": explanation,
                                         "traceback": traceback.format_exc(), "at_jst": now()})
            print(f"{key}: {explanation}", flush=True)
            continue

        for hold in holds:
            folder = base / str(hold)
            folder.mkdir(exist_ok=True)
            notes = []
            try:
                metrics, raw = adapted.run_hold(simulate, market, index, book, slots, 1., None, hold)
                curve, trades, orders = apply_year_stats(metrics, raw, notes)
                values = [metrics[f"{y}_pass"] for y in YEARS]
                verdict = "判定不能" if None in values else ("両年未通過", "片年のみ通過", "両年通過")[sum(values)]
                curve.to_csv(folder / "daily.csv", index=False)
                trades.to_csv(folder / "trades.csv.gz", index=False)
                orders.to_csv(folder / "orders.csv.gz", index=False)
                save(folder / "positions-at-end.json", raw["open_positions"])
                save(folder / "execution-events.json", raw["corporate_event_history"])
                save(folder / "summary.json", {"status": "成功", "id": key, "hold_days": hold,
                    "verdict": verdict, "notes": notes, "inputs": str(dest / "evidence.json"),
                    "completed_at_jst": now(), **metrics})
                print(f"{key} / {hold}d saved in {perf_counter()-start:.1f}s", flush=True)
            except Exception as error:
                save(folder / "summary.json", {"status": "実行例外", "verdict": "判定不能",
                    "notes": [f"{type(error).__name__}: {error}"], "traceback": traceback.format_exc()})
                print(f"{key} / {hold}d: {error}", flush=True)
    print(f"Worker ended in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
