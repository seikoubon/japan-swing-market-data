"""Seal prospective paper instructions and reconcile them with finalized daily bars."""

import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import paper_no_rss as daily
from paper_drafts import REFERENCE_START, reconstruction

ROOT = daily.ROOT
BOOK = ROOT / "output/paper-rotation"
START = "2026-12-02"
CAPITAL = 5_000_000
# 制約: 寄りの約定は当日の日足データから事後的に推定している。一部の引け買付戦略では、この推定結果が引け注文の資金余力・保有枠に影響する。実際の約定可能性および注文時点での再現性は未検証である。
MODEL = "確定日足による引け後再現。板寄せの成立時刻、約定確認時刻、引け発注締切への到達、執行コストは未確認。"
ACCOUNTS = {
    "P10_C_original": ("P10単独 C_original", "月末の夜間リターン上位10銘柄を維持。朝の売却後に余力と空き枠を確認して引け買付。", ["P10_night_cash_overnight"]),
    "A09_D": ("A09単独 D", "MACDクロスの寄り買付を継続。寄り売却が成立した日に引け補充。", ["A09"]),
    "SW011_SW060_C": ("SW-011＋SW-060 parallel C", "大陰線・高出来高と曜日効果の候補を並行順位で選定し、同日引け買付。", ["SW011_SW060_D"]),
    "SW011_SW060_D": ("SW-011＋SW-060 parallel D", "同じ並行順位を使い、寄り買付と寄り売却成立日の引け補充を観測。", ["SW011_SW060_C"]),
    "P05_P10_C_original": ("P05＋P10共用 C_original", "IBSの寄り買付と夜間リターン上位銘柄の引け買付が同じ現金500万円と10枠を共用。", ["P05_ibs_market10", "P10_night_cash_overnight", "P10_C_original", "旧P10＋JG04共用"]),
    "H04_D": ("H04単独 D", "寄り付きギャップ条件の寄り買付を継続。寄り売却が成立した日に引け補充。", ["H04"]),
}


def read(path):
    return json.loads(path.read_bytes())


def seal(path, value):
    """Atomically publish a complete record without replacing an existing seal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        temporary = Path(f.name)
    try:
        temporary.write_bytes(payload)
        if os.name == "nt":
            temporary.rename(path)  # Windows refuses to rename over an existing file.
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def registration():
    return {key: dict(name=name, description=description, comparisons=comparisons,
                      initial_cash=CAPITAL, initial_positions=[])
            for key, (name, description, comparisons) in ACCOUNTS.items()}


def evaluate(closed, previous):
    """Update six common-period return series incrementally from the preceding seal."""
    states = closed["accounts"]
    old_states = previous.get("accounts", {})
    returns = {}
    for key, row in states.items():
        old = old_states.get(key, {})
        old_metrics = old.get("metrics", {})
        nav = row["nav"]
        m = row["metrics"]
        prev_nav = old.get("nav", CAPITAL)
        closed["previous"][key] = prev_nav
        returns[key] = nav / prev_nav - 1
        peak = max(old_metrics.get("nav_peak", CAPITAL), nav)
        invested = old_metrics.get("total_capital_days", 0) + m["capital_days"]
        matched = m["matched_topix"]
        m.update(nav_peak=peak, max_drawdown=min(old_metrics.get("max_drawdown", 0), nav / peak - 1),
                 total_capital_days=invested, daily_pnl=nav - prev_nav, cumulative_pnl=nav - CAPITAL,
                 daily_return=returns[key], utilization=m["overnight_exposure"] / nav,
                 profit_per_million_day=(nav - CAPITAL) * 1e6 / invested if invested else None,
                 topix_excess=None if matched is None else nav - CAPITAL - matched, correlations={})
        m.setdefault("measured_cost", None)
    count = previous.get("sessions", 0) + 1
    stats = {}
    for a, b in combinations(sorted(states), 2):
        pair = a + "/" + b
        mx, my, sx, sy, cross = previous.get("return_stats", {}).get(pair, [0.] * 5)
        x, y = returns[a], returns[b]
        dx, dy = x - mx, y - my
        mx += dx / count
        my += dy / count
        sx += dx * (x - mx)
        sy += dy * (y - my)
        cross += dx * (y - my)
        stats[pair] = [mx, my, sx, sy, cross]
        correlation = min(1., max(-1., cross / math.sqrt(sx * sy))) if sx > 0 and sy > 0 else None
        states[a]["metrics"]["correlations"][b] = states[b]["metrics"]["correlations"][a] = correlation
    closed.update(sessions=count, return_stats=stats)


def source_receipt(day):
    if reason := daily.close_ready(day):
        raise ValueError(reason)
    lake = daily.holdout.DATA
    marker = read(lake / ".remote.json")
    checkpoint = read(lake / "state.json")["incremental_update"]
    return dict(manifest_etag=marker["etag"], state_sha256=marker["files"]["state.json"],
                data_through=checkpoint["end"], decision_data_cutoff=day)


def engines():
    import paper_rotation_practical
    import paper_rotation_swing
    yield paper_rotation_practical, ("P10_C_original", "P05_P10_C_original")
    yield paper_rotation_swing, ("A09_D", "H04_D", "SW011_SW060_C", "SW011_SW060_D")


def calculate(phase, root, calendar, day, previous, frozen=None):
    result = {}
    for engine, keys in engines():
        states = {key: previous["accounts"][key] for key in keys} if previous else {}
        if phase == "plan":
            decision = calendar[calendar.index(day) - 1]
            rows = engine.plan(root, decision, day, states, calendar)
        else:
            rows = engine.close(root, day, {key: frozen["accounts"][key] for key in keys}, states, calendar)
        if set(rows) != set(keys):
            raise ValueError(f"{engine.__name__} の口座構成が不一致")
        result.update(rows)
    return {key: result[key] for key in ACCOUNTS}


def update(root, book, calendar, clock):
    now = clock()
    today = now.date().isoformat()
    through = max(d for d in calendar if d < today or (d == today and now >= daily.ledger.clock(d, "15:30")))
    target = calendar[calendar.index(through) + 1]
    registry = book / "accounts.json"
    if registry.is_file() and read(registry)["accounts"] != registration():
        raise ValueError("登録済みの6口座の仕様が一致しません")
    history = sorted(book.glob("20??-??-??/closing.json"))
    previous = read(history[-1]) if history else {}
    last = previous.get("day", "")
    closed = []
    for day in (d for d in calendar if START <= d <= through and d > last):
        path = book / day / "plan.json"
        missing = not path.is_file()
        if missing and day < REFERENCE_START:
            raise ValueError(f"{day} の前夜計画がありません。売買を遡及計上できません")
        decision = calendar[calendar.index(day)-1]
        source = source_receipt(day)
        frozen = {"accounts": calculate("plan", root, calendar, day, previous)} if missing else read(path)
        if not missing and (frozen["day"] != day or frozen["decision"] != decision or frozen["filed"][:10] >= day):
            raise ValueError("前夜計画の日付が一致しません")
        account_rows = calculate("close", root, calendar, day, previous, frozen)
        if source_receipt(day) != source:
            raise ValueError("締め計算中に確定データが更新されました")
        result = dict(day=day, filed=clock().isoformat(timespec="seconds"), source=source,
                      model=MODEL, accounts=account_rows, previous={})
        if missing:
            result["reconstruction"] = dict(reconstruction(day, decision), plan=frozen)
        evaluate(result, previous)
        seal(book / day / "closing.json", result)
        previous = result
        closed.append(day)
    planned = None
    plan_path = book / target / "plan.json"
    if target >= START and today == target and not plan_path.is_file():
        raise ValueError(f"{target} の前夜計画が欠落しています。候補は遡及確定しません")
    if target >= START and today < target and not plan_path.exists():
        source = source_receipt(through)
        if source["data_through"] != through:
            raise ValueError("前夜計算と入力の確定日が一致しません")
        accounts = calculate("plan", root, calendar, target, previous)
        filed = clock().isoformat(timespec="seconds")
        if filed[:10] >= target or source_receipt(through) != source:
            raise ValueError("計算中にデータまたは前夜の受付日が変わりました")
        if not registry.exists():
            seal(registry, dict(first_day=START, registered=filed, capital_each=CAPITAL,
                                mode="paper", accounts=registration(), measured_cost=None))
        seal(plan_path, dict(day=target, decision=through, filed=filed, source=source,
                             accounts=accounts, model=MODEL, measured_cost=None))
        planned = target
    return dict(status="complete" if closed or planned else "already_complete", closed=closed, planned=planned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["update"])
    parser.parse_args()
    try:
        with daily.holdout.book_lock(BOOK):
            result = update(ROOT, BOOK, daily.paper_inputs.local_calendar(), daily.ledger.now)
    except Exception as exc:
        print(json.dumps(dict(status="pending", reason=f"{type(exc).__name__}: {exc}"), ensure_ascii=True))
        raise SystemExit(2)
    print(json.dumps(result, ensure_ascii=True))
