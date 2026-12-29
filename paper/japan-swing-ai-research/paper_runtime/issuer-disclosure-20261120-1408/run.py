"""Run one frozen primary batch with the existing lot sizing and execution engine."""
import argparse
from datetime import datetime
import importlib
import json
import warnings

import numpy as np
import pandas as pd

import disclosures
from disclosures import OUT, REPORTS, engine

YEN = 2_000_000
SLOTS = 5
MARKET_PRIOR = REPORTS / "hour-2m-20261119-2213"
ACCOUNT_PRIOR = REPORTS / "hour-2m-20261120-0041"
STUDIES = ("hour-2m-20261119", "hour-2m-20261119-2213", "hour-2m-20261119-2318", "hour-2m-20261120-0041")
ORDER_COLS = [
    "day", "decision", "code", "side", "shares", "reference_close", "max_open_yen", "rank", "reserved_yen",
    "fee_per_share", "plan_status", "open_yen", "close_yen", "filled", "entry_yen", "trading_pnl",
    "special_fee", "pnl", "locked_exit", "bound_exception", "status", "release_id", "release_stamp",
    "signal_score", "release_issuer", "gap_pnl_yen",
]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def protocol():
    path = OUT / "protocol.json"
    previous = load(ACCOUNT_PRIOR / "protocol.json")
    policy = {
        "session": load(OUT / "session.json"),
        "period": ["2022-01-04", "2023-12-29"], "account": "買い単独", "initial_yen": YEN,
        "lots": 100, "slots": SLOTS, "roundtrip_bp": 0,
        "universe": previous["selection"], "capital": previous["capital"],
        "execution": "2026-11-20朝探索と同じengine.plan・base.settle・core.execute。現行価格は約定にだけ使用。",
        "event_window": "発注締切は08:30 JSTに固定。原則、前市場日15:00以降から当日08:30未満の開示を、最初の1取引日だけ採用。"
                        "IDR05/06の配当比較は公表間の既発効分割のある銘柄を除く。"
                        "各案の異なる適用タイミングがある場合は、バッチの凍結条件に明記。",
        "vintage": "対象の2020～2023年ファイルを読み、元の公表日時があるJ-Quants開示番号付き数値のうち、"
                   "上書き仕様変更前のローカル生データとの一致を確認。会計方針等の比較を難しくする明示フラグはシグナルから除外。",
        "registration": previous["registration"].split("。併用")[0] + "。",
        "screening": "同一の登録基準。主な条件未達を理由に記録。両年黒字でもサンプル不足や約定例外で未登録の案、"
                     "未取引年がある案、一次資料不足の案は保留。単元不足や執行異常により賭けた損益は注記。",
        "event_and_gap": "開示番号別に、費用0円で寄りから引けまでの損益を合計。最大の黒字公表回を引いた累積を併記。"
                         "同じ約定銘柄・株数で前日終値→寄値の参考金額も算出し、口座損益には加えない。",
        "input_indexes": {f"{s}/results.csv": engine.sha(REPORTS / s / "results.csv") for s in STUDIES},
        "reference_specs": [
            "https://jpx-jquants.com/ja/spec/fin-summary",
            "https://www.jpx.co.jp/corporate/news/news-releases/1030/20230920-01.html",
        ],
    }
    if path.exists():
        assert load(path) == policy
    else:
        engine.save(path, policy)
    return policy


def date_fence(policy):
    cutoff = datetime.fromisoformat(policy["session"]["stop_starting_jst"])
    assert engine.now() < cutoff, "50分の探索締切を経過しました"


def freeze(batch, module, plans, policy):
    folder = OUT / batch
    folder.mkdir()
    assert all(p["what"] and p["why_intraday"] and p["related"] and p["rule"] for p in plans)
    prior = set()
    for study in STUDIES:
        prior.update(pd.read_csv(REPORTS / study / "results.csv", usecols=["id"]).id)
    for previous in sorted(OUT.glob("batch-*/freeze.json")):
        prior.update(p["id"] for p in load(previous)["plans"])
    ids = [p["id"] for p in plans]
    assert len(set(ids)) == len(ids) and not prior.intersection(ids)
    engine.save(folder / "freeze.json", {
        "fixed_jst": engine.now().isoformat(), "plans": plans,
        "protocol_sha256": engine.sha(OUT / "protocol.json"),
        "signal_code_sha256": engine.sha(module.__file__),
        "replay_code_sha256": engine.sha(__file__),
        "provenance_code_sha256": engine.sha(disclosures.__file__),
        "existing_engine_sha256": engine.sha(engine.__file__),
        "original_data_source_fence": policy["period"][-1],
        "additional_input_sha256": {name: engine.sha(OUT / name) for name in getattr(module, "INPUTS", ())},
    })
    return folder


def prepare_market():
    engine.OUT = OUT
    engine.base.OUT = OUT
    market = engine.base.Market()
    restored = load(OUT / "inputs.json")
    baseline = load(MARKET_PRIOR / "inputs.json")
    assert all(restored[key] == baseline[key] for key in ("flags", "labels", "meta", "mapped_slices", "first", "last", "sessions"))
    return market


def indexed_groups(frame):
    f = frame.copy()
    if "release_issuer" not in f:
        f["release_issuer"] = f.code
    assert f.score.gt(0).all() and f.score.notna().all()
    assert f.duplicated(["entry", "code"]).sum() == 0, "同一日の同一銘柄に異なる材料が紐づいています"
    return {d: g.set_index("code") for d, g in f.groupby("entry")}


def execute(market, events, rank_in_yen=False, days=None):
    groups = indexed_groups(events)
    daily, orders = [], []
    sectors = engine.panels(market)
    nav = YEN
    sessions = market.sessions if days is None else days
    for t in sessions:
        entry = str(market.dates[t])
        budget = min(YEN, nav)
        selected, skipped = [], 0
        g = groups.get(entry)
        if g is not None:
            day = engine.Day(market, t, sectors)
            scores = g.score.reindex(day.codes).to_numpy()
            if rank_in_yen:
                scores = scores / day.c[-1]
            selected, skipped = engine.plan(day, scores, budget, "buy", SLOTS)
            for order in selected:
                event = g.loc[order["code"]]
                cutoff = pd.Timestamp(entry + " 08:30:00")
                assert event.stamp < cutoff
                order.update(release_id=str(event.DiscNo), release_stamp=event.stamp.isoformat(),
                             signal_score=float(event.score), release_issuer=event.release_issuer)
        fills = engine.base.settle(market, t, selected)
        for order in fills:
            order["gap_pnl_yen"] = ((order["open_yen"] - order["reference_close"]) * order["filled"]
                                    if order["filled"] else 0.0)
        reserved = sum(order["reserved_yen"] for order in selected)
        gross = sum(f["entry_yen"] for f in fills)
        pnl = sum(f["pnl"] for f in fills)
        gap = sum(f["gap_pnl_yen"] for f in fills)
        assert reserved <= budget + 1e-6 and gross <= budget + 1e-6
        daily.append({"day": entry, "start": nav, "budget": budget, "nav": nav + pnl, "pnl": pnl,
                      "gap_pnl_yen": gap, "reserved_yen": reserved, "entry_yen": gross,
                      "buy": sum(f["filled"] > 0 for f in fills), "under_lot": skipped, "submitted": len(fills),
                      "utilization": gross / nav, "locks": sum(f["locked_exit"] for f in fills),
                      "bounds": sum(f["bound_exception"] for f in fills)})
        orders.extend(fills)
        nav += pnl
    return pd.DataFrame(daily), pd.DataFrame(orders, columns=ORDER_COLS)


def disclosure_results(orders):
    fills = orders.loc[orders.filled.gt(0)]
    return fills.groupby(["release_id", "release_stamp", "release_issuer"], as_index=False).agg(
        first_trade=("day", "min"), last_trade=("day", "max"),
        fills=("filled", "size"), pnl_yen=("pnl", "sum"),
        close_to_open_yen=("gap_pnl_yen", "sum"), open_entry_yen=("entry_yen", "sum"),
    ).sort_values(["release_stamp", "release_id"])


def summarize(plan, daily, orders, releases, signals):
    factors = np.r_[YEN, daily.nav]
    dd = 100 * float((factors / np.maximum.accumulate(factors) - 1).min())
    years = {}
    for y, g in daily.groupby(daily.day.str[:4]):
        years[y] = {"pnl_yen": float(g.pnl.sum()), "pct": 100 * (g.nav.iloc[-1] / g.start.iloc[0] - 1),
                    "days": int(g.buy.gt(0).sum()), "fills": int(g.buy.sum())}
    days = int(daily.buy.gt(0).sum())
    fills = int(daily.buy.sum())
    locks = int(daily.locks.sum())
    bounds = int(daily.bounds.sum())
    positives = releases.loc[releases.pnl_yen.gt(0)]
    best = positives.sort_values("pnl_yen").iloc[-1] if len(positives) else None
    total = float(daily.pnl.sum())
    best_yen = float(best.pnl_yen) if best is not None else None
    fail = []
    if any(x["pnl_yen"] <= 0 for x in years.values()):
        fail.append("両年黒字の条件を満たさず")
    if days < 100:
        fail.append("約定日100日未満")
    if fills < 250:
        fail.append("250約定未満")
    if dd < -15:
        fail.append("最大DDが−15%を下回る")
    if locks or bounds:
        fail.append("引けロックまたは値幅例外あり")
    if not fail:
        state = "仮登録"
    elif any(x["days"] == 0 for x in years.values()) or all(x["pnl_yen"] > 0 for x in years.values()):
        state = "保留"
    else:
        state = "見送り"
    gap = float(daily.gap_pnl_yen.sum())
    filled_orders = orders[orders.filled.gt(0)]
    close_base = (filled_orders.reference_close * filled_orders.filled).sum()
    open_base = filled_orders.entry_yen.sum()
    return {
        "id": plan["id"], "name": plan["name"], "family": plan["family"], "status": state, "reasons": fail,
        "annual": years, "total_yen": total, "total_pct": 100 * (factors[-1] / YEN - 1),
        "max_dd_pct": dd, "days": days, "fills": fills, "mean_names": float(daily.buy.mean()),
        "avg_utilization_pct": 100 * float(daily.utilization.mean()), "under_lot": int(daily.under_lot.sum()), "locked": locks,
        "bounds": bounds, "source_signal_count": len(signals), "opening_gap_yen_illustrative": gap,
        "gap_return_pct_weighted": 100 * gap / close_base if close_base else None,
        "intraday_return_pct_weighted": 100 * total / open_base if open_base else None,
        "traded_releases": len(releases), "winning_releases": len(positives),
        "best_release": str(best.release_id) if best is not None else None, "best_release_yen": best_yen,
        "without_best_yen": total - best_yen if best_yen is not None else None,
    }


def evaluate(folder, module, plans, market, feature, actions):
    if getattr(module, "REQUIRES_MARKET", False):
        events = module.select(feature, actions, market)
    else:
        events = module.select(feature, actions)
    assert set(events) == {p["id"] for p in plans}
    results = []
    for plan in plans:
        sid = plan["id"]
        target = folder / sid
        if (target / "summary.json").is_file():
            existing = load(target / "summary.json")
            assert existing["id"] == sid
            results.append(existing)
            continue
        target.mkdir(exist_ok=True)
        signal = events[sid].copy()
        daily, orders = execute(market, signal, rank_in_yen=bool(plan.get("rank_in_yen", sid == "IDR06")))
        release = disclosure_results(orders)
        result = summarize(plan, daily, orders, release, signal)
        signal.to_csv(target / "signals.csv", index=False, encoding="utf-8-sig")
        daily.to_csv(target / "daily.csv", index=False)
        orders.to_csv(target / "orders.csv.gz", index=False)
        release.to_csv(target / "releases.csv", index=False, encoding="utf-8-sig")
        engine.save(target / "summary.json", result)
        results.append(result)
        print(sid, result["status"], result["days"], round(result["total_pct"], 3), flush=True)
    engine.save(folder / "results.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch")
    parser.add_argument("module")
    parser.add_argument("plan")
    parser.add_argument("--resume", help="record the reason only when resuming an incomplete, frozen batch")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    policy = protocol()
    date_fence(policy)
    plans = load(OUT / args.plan)
    module = importlib.import_module(args.module)
    if args.resume:
        folder = OUT / args.batch
        old = load(folder / "freeze.json")
        assert old["plans"] == plans and not (folder / "results.json").exists()
        assert old["protocol_sha256"] == engine.sha(OUT / "protocol.json")
        assert old["provenance_code_sha256"] == engine.sha(disclosures.__file__)
        engine.save(folder / "resume.json", {
            "time": engine.now().isoformat(), "reason": args.resume,
            "signal_code_sha256": engine.sha(module.__file__),
            "replay_code_sha256": engine.sha(__file__),
        })
    else:
        folder = freeze(args.batch, module, plans, policy)
    market = prepare_market()
    dates = np.load(engine.base.FLAGS, allow_pickle=False)["dates"]
    feature, actions = disclosures.prepare(dates)
    evaluate(folder, module, plans, market, feature, actions)


if __name__ == "__main__":
    main()
