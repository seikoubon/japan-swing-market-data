"""Isolated, buy-only paper ledgers for the four frozen holdout strategies."""

import argparse
from datetime import date, datetime
import math
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

from live_inputs import (DATA, HERE, JST, MARKET_CODES, STRATEGIES, WaitForData, axis,
                         batch_module, covered, engine, inputs_for, market_for, replay, score)
from core import csv, frame, read, save, sha
from paper import EXEC_FIELDS, PLAN_FIELDS, book_lock

CAPITAL = 2_000_000
FIRST_DAY = "2026-11-24"
RETIRED_FROM = dict.fromkeys(("NY003", "NZ003", "QH002"), "2026-11-25")
DEMO_DAYS = {"NY003": "2025-12-19", "NZ003": "2025-11-28",
             "QH002": "2025-11-28", "JG04": "2025-11-28"}
LEGS = ("buy", "sell")
OBS_FIELDS = ["strategy", "day", "code", "leg", "status", "observed_at_jst", "price_yen", "shares", "source"]
EXTRA_FIELDS = ["official_open_yen", "official_close_yen", "execution_note",
                "paper_buy_status", "paper_buy_at_jst", "paper_buy_yen", "paper_buy_shares",
                "paper_sell_status", "paper_sell_at_jst", "paper_sell_yen", "paper_sell_shares",
                "buy_gap_yen_per_share", "sell_gap_yen_per_share", "buy_gap_bp", "sell_gap_bp",
                "roundtrip_gap_yen", "roundtrip_bp", "cost_measurement"]


def jst_now():
    return datetime.now(JST)


def previous_state(book, day, *, reference=False):
    if not reference and any(p.name > day for p in book.glob("20??-??-??") if (p/"confirmation.json").exists()):
        raise ValueError("後の日付に確定済みの注文があるため、遡って追加できません")
    days = sorted(p for p in book.glob("20??-??-??") if p.name < day and ((p/"confirmation.json").exists() or (p/"closing.json").exists()))
    if not days:
        return CAPITAL
    closing = days[-1] / "closing.json"
    if not closing.is_file():
        raise WaitForData(f"前回 {days[-1].name} の公式価格の取込と締めが必要です")
    last = read(closing)
    if last["requires_review"] or last["end_nav"] is None:
        raise WaitForData(f"前回 {days[-1].name} の寄り・引け約定例外を確認してください")
    if sha(closing.parent / "fills.csv") != last["fills_sha"]:
        raise ValueError("前回の約定台帳が締め後に変更されています")
    return last["end_nav"]


def shaped_orders(key, day, market, values, nav):
    _, spec = batch_module(key)
    slots = spec["slots"]
    budget = min(CAPITAL, nav)
    selected, skipped = engine.plan(day, values, budget, "buy", slots)
    result = []
    for order in selected:
        assert order["shares"] > 0 and order["shares"] % 100 == 0
        code = order["code"]
        result.append({**order, "strategy": key, "slot_yen": budget / slots,
                       "planned_yen": order["shares"] * order["reference_close"],
                       "nominal_shares": order["shares"], "borrow_status": "na", "fee_basis": "na",
                       "checked_at": jst_now().isoformat(), "company_name": market.names.get(code),
                       "entry_instruction": "寄成買い", "exit_instruction": "引成売り"})
    assert sum(r["reserved_yen"] for r in result) <= budget + 1e-6
    assert len(result) <= slots
    return result, skipped


def observation_template(orders, day):
    return pd.DataFrame([{"strategy": order["strategy"], "day": day, "code": order["code"],
                          "leg": leg, "status": "未計測"} for order in orders for leg in LEGS], columns=OBS_FIELDS)


def find_plan_status(values, orders):
    if orders:
        return "注文候補あり"
    return "単元不足" if np.any(np.isfinite(values) & (values > 0)) else "シグナルなし"


def confirmation_allowed(day, stamp, *, overnight=False):
    if overnight:
        from paper_drafts import confirmation_window

        return confirmation_window(day, stamp, overnight=True)
    return stamp.date().isoformat() == day and stamp.hour < 9


def seal_plan(folder, draft, orders, *, confirm_overnight=False):
    stamp = jst_now()
    if not confirmation_allowed(draft["day"], stamp, overnight=confirm_overnight):
        raise ValueError("ペーパー注文の確定時間外です")
    path = folder/"confirmed.csv"
    copyfile(folder/"plan.csv", path)
    digest = sha(path)
    if digest != draft["plan_sha"]:
        raise ValueError("注文案が確定処理中に変更されました")
    csv(observation_template(orders, draft["day"]), folder/"paper-observations.csv")
    save(folder/"confirmation.json", {"case": draft["case"], "day": draft["day"],
         "previous_nav": draft["previous_nav"], "orders_sha": digest,
         "orders": len(orders), "saved_jst": stamp.isoformat()})


def active_strategies(day):
    return tuple(key for key in STRATEGIES if day < RETIRED_FROM.get(key, "9999-12-31"))


def overnight_key(key, context, nav, refresh):
    from live_inputs import CACHE, bank_publications, query, sector_source_hash
    from paper_drafts import fingerprint, local_versions, partitions

    decision = context.decision
    year = int(decision[:4])
    anchor = next(d for d in reversed(context.calendar) if d < f"{year-1}-12-01")
    histories = partitions(context.pins, ("master",), anchor, decision)
    histories.update(partitions(context.pins, ("prices",), context.calendar[-61], decision))
    if context.observed_to < decision:
        raise WaitForData(f"前営業日 {decision} までの市場データが必要です")
    versions = {"market": local_versions(DATA, histories), "calendar": context.calendar, "nav": nav,
                "sectors": sector_source_hash(year), "strategy": key,
                "code": [sha(Path(__file__)), sha(Path(score.__code__.co_filename)),
                         sha(Path(batch_module(key)[0].__file__))]}
    if key == "JG04":
        last = context.calendar[-3]
        first = (pd.Timestamp(last) - pd.DateOffset(years=3)).strftime("%Y-%m-01")
        financials = partitions(context.pins, ("financials",), first, last)
        # New disclosures after JG04's decision cutoff do not change its inputs.
        tail = f"clean/financials/{last[:7]}.parquet"
        financials.pop(tail, None)
        rows = query("financials", last[:7]+"-01", last, "_row_hash", context.pins)
        versions["financials"] = [local_versions(DATA, financials), sorted(rows._row_hash.astype(str))]
    elif key == "NZ003":
        publications, _ = bank_publications(context, refresh)
        observations = context.calendar[-66:-2]
        # A missing published workbook should be fetched by the normal score path.
        versions["boj"] = [
            (observed, publications[observed][0], publications[observed][1].isoformat(), sha(path))
            for observed in observations if observed in publications
            and (path := CACHE / "boj" / f"{observed}.xlsx").is_file()
        ]
        if len(versions["boj"]) < sum(observed in publications for observed in observations):
            return None
    return fingerprint(versions)


def morning(args):
    nightly = getattr(args, "overnight", False)
    reuse = getattr(args, "use_overnight", False)
    confirm_overnight = getattr(args, "confirm_overnight", False)
    title = "overnight" if nightly else "preview" if args.preview else "desk"
    root = HERE / title
    if not args.preview and (args.day < FIRST_DAY or not confirmation_allowed(
            args.day, jst_now(), overnight=confirm_overnight)):
        raise ValueError("ペーパー注文の確定時間外です。事前確認は preview を使用してください")
    keys = tuple(key for key in args.strategy if key in active_strategies(args.day))
    if not keys:
        return
    deadline = datetime.fromisoformat(args.day+"T09:00:00+09:00")
    common_error = None
    context = None
    try:
        context = inputs_for(args.day, schedule=getattr(args,"calendar",None))
    except WaitForData as problem:
        common_error = str(problem)
    market = None
    outcomes = {}
    for key in keys:
        folder = root / key / args.day
        book = HERE / "desk" / key
        with book_lock(book):
            if not args.preview and (folder/"confirmation.json").is_file():
                saved = read(folder/"confirmation.json")
                print(key, "既に確定", saved["orders"], folder)
                continue
            if not args.preview and jst_now() >= deadline:
                print(key, "09:00 JSTの確定期限を過ぎています")
                continue
            status = folder / "data-status.json"
            try:
                if common_error:
                    if key == "NY003" and context:
                        from ny003_inputs import snapshot_for
                        try:
                            snapshot_for(context.decision, context.entry)
                        except WaitForData as problem:
                            raise WaitForData(f"{common_error}。{problem}") from problem
                    raise WaitForData(common_error)
                nav = previous_state(book, args.day)
                folder.mkdir(parents=True, exist_ok=True)
                cache_key = None
                if (nightly or reuse) and key in ("NZ003", "JG04"):
                    from paper_drafts import load_draft, save_draft

                    cache = HERE/"overnight"/key/args.day/"candidate.json"
                    cache_key = overnight_key(key, context, nav, refresh=args.refresh and key == "NZ003")
                    saved = load_draft(cache, cache_key) if cache_key else None
                    if saved and sha(DATA/".remote.json") == context.manifest_sha:
                        draft = {**saved["draft"], "preview": args.preview, "market_manifest_sha256": context.manifest_sha,
                                 "reused_overnight": True, "saved_jst": jst_now().isoformat()}
                        orders = saved["orders"]
                        if not nightly:
                            for name, digest in saved["evidence"].items():
                                source = cache.parent / name
                                if Path(name).name != name or not source.is_file() or sha(source) != digest:
                                    break
                            else:
                                for name in saved["evidence"]:
                                    copyfile(cache.parent/name, folder/name)
                                write_plan(folder, draft, orders, seal=True, confirm_overnight=confirm_overnight)
                                outcomes[key] = "reused"
                                continue
                        else:
                            outcomes[key] = "reused"
                            continue
                if market is None:
                    day, market = market_for(context)
                values, evidence = score(key, day, market, context, folder,
                                         args.refresh and not ((nightly or reuse) and key == "NZ003"))
                orders, skipped = shaped_orders(key, day, market, values, nav)
                status_text = find_plan_status(values, orders)
                draft = {"case": key, "day": args.day, "decision": context.decision,
                         "previous_nav": nav, "candidate_status": status_text, "under_lot": skipped,
                         "positive_scores": int((values > 0).sum()), "universe": len(day.codes),
                         "inputs": evidence, "market_manifest_sha256": context.manifest_sha,
                         "preview": args.preview, "saved_jst": jst_now().isoformat(), "roundtrip_bp": 0}
                if sha(DATA/".remote.json") != context.manifest_sha:
                    raise WaitForData("計算中にR2のマニフェストが更新されました。再実行してください")
                if not args.preview and jst_now() >= deadline:
                    print(key, "計算終了が09:00 JST以降のため確定できません")
                    continue
                if nightly:
                    cache_key = overnight_key(key, context, nav, refresh=False)
                    if cache_key is None:
                        raise WaitForData("候補を再利用する入力証跡がそろっていません")
                    evidence = {p.name: sha(p) for p in folder.glob("*.json")
                                if p.name not in {"candidate.json", "data-status.json"}}
                    save_draft(cache, cache_key, {"draft": draft, "orders": orders, "evidence": evidence})
                    status.unlink(missing_ok=True)
                    outcomes[key] = "calculated"
                else:
                    write_plan(folder, draft, orders, seal=not args.preview, confirm_overnight=confirm_overnight)
                    outcomes[key] = "calculated"
                print(key, status_text, len(orders), folder)
            except WaitForData as problem:
                save(status, {"status": "データ待ち", "reason": str(problem),
                              "as_of_jst": jst_now().isoformat()})
                outcomes[key] = str(problem)
                print(key, "データ待ち", problem)
            except (AssertionError, KeyError, OSError, ValueError) as problem:
                save(status, {"status": "実装待ち", "reason": f"{type(problem).__name__}: {problem}",
                              "as_of_jst": jst_now().isoformat()})
                outcomes[key] = str(problem)
                print(key, "実装待ち", problem)
    return outcomes


def write_plan(folder, draft, orders, *, seal, confirm_overnight=False):
    table = pd.DataFrame(orders, columns=PLAN_FIELDS+["company_name","entry_instruction","exit_instruction"])
    csv(table, folder/"plan.csv")
    draft["plan_sha"] = sha(folder/"plan.csv")
    save(folder/"morning.json", draft)
    save(folder/"data-status.json", {"status": draft["candidate_status"], "orders": len(orders),
                                      "as_of_jst": draft["saved_jst"]})
    if seal:
        seal_plan(folder, draft, orders, confirm_overnight=confirm_overnight)


def confirm_preview(args):
    day = args.day
    if day < FIRST_DAY or day != jst_now().date().isoformat() or jst_now().hour >= 9:
        raise ValueError("ペーパー注文の確定は当日の09:00 JSTより前です")
    keys = tuple(key for key in args.strategy if key in active_strategies(day))
    if not keys:
        return
    manifest = sha(DATA/".remote.json")
    for key in keys:
        book = HERE/"desk"/key
        folder = book/day
        preview = HERE/"preview"/key/day
        with book_lock(book):
            if (folder/"confirmation.json").is_file():
                print(key, "確定済み")
                continue
            try:
                draft = read(preview/"morning.json")
                status = read(preview/"data-status.json")
                source = preview/"plan.csv"
                if (draft["case"], draft["day"], draft["preview"], draft["roundtrip_bp"]) != (key, day, True, 0):
                    raise ValueError("事前確認の取引日または設定が一致しません")
                if (status["status"] != draft["candidate_status"] or status.get("as_of_jst") != draft["saved_jst"]
                        or sha(source) != draft.get("plan_sha")
                        or manifest != draft["market_manifest_sha256"] or sha(DATA/".remote.json") != manifest
                        or previous_state(book, day) != draft["previous_nav"]):
                    raise ValueError("事前確認の内容または入力が変わりました。もう一度「事前確認」を実行してください")
                orders = frame(source).to_dict("records")
                if len(orders) != status["orders"]:
                    raise ValueError("事前確認の注文件数が一致しません")
                folder.mkdir(parents=True, exist_ok=True)
                copyfile(source, folder/"plan.csv")
                save(folder/"morning.json", {**draft, "preview": False})
                save(folder/"data-status.json", status)
                seal_plan(folder, draft, orders)
                print(key, "確定", len(orders), "件", folder)
            except (OSError, KeyError, ValueError) as problem:
                print(key, "確定できません", problem)


def official_quotes(context, codes):
    day, decision = context.entry, context.decision
    covered(context.state, "prices", [day])
    covered(context.state, "master", [decision, day])
    bars = axis(context, "prices", day, day, "Code,O,H,L,C,Vo,AdjFactor,ExRT,UL,LL").set_index("Code")
    master = axis(context, "master", decision, day, "Date,Code,Mkt,ProdCat")
    ordinary = master.Mkt.isin(MARKET_CODES) & master.ProdCat.eq("011")
    listed = master.loc[ordinary].groupby("Code").Date.nunique()
    if bars.empty or bars.index.has_duplicates or set(codes) - set(bars.index):
        raise WaitForData(f"{day} の公式日足が欠落または重複しています")
    rows = {c: bars.loc[c] for c in codes}
    refs = [{"o": row.O, "c": row.C, "v": row.Vo, "f": row.AdjFactor,
             "ep": 1, "r": row.ExRT == "3", "ok": int(listed.get(c, 0) == 2)}
            for c, row in rows.items()]
    dtype = engine.base.BAR
    base = np.array([tuple(r[n] for n in dtype.names) for r in refs], dtype=dtype)
    highlow = np.array([(row.H, row.L) for row in rows.values()], dtype=[("h", "f8"), ("l", "f8")])
    def flag(row, name):
        v = row[name]
        return int(v) if pd.notna(v) and str(v) in ("0","1","0.0","1.0") else 255
    market = SimpleNamespace(b=np.stack([base, base]), x=np.stack([highlow, highlow]),
        ul=np.array([[flag(row, "UL") for row in rows.values()]]*2),
        ll=np.array([[flag(row, "LL") for row in rows.values()]]*2), dates=[decision, day])
    return market, rows


def observations(folder, orders, day, key):
    observed = pd.read_csv(folder/"paper-observations.csv", dtype=str, keep_default_na=False)
    expected = {(str(order["code"]), leg): int(order["shares"]) for order in orders for leg in LEGS}
    if list(observed.columns) != OBS_FIELDS or observed.duplicated(["code","leg"]).any():
        raise ValueError("ペーパー観測CSVの列または約定行の重複を確認してください")
    if set(zip(observed.code, observed.leg)) != set(expected):
        raise ValueError("ペーパー観測CSVの銘柄・売買方向が確定注文と一致しません")
    entries = {}
    for row in observed.to_dict("records"):
        code, leg, status = row["code"], row["leg"], row["status"]
        if row["strategy"] != key or row["day"] != day:
            raise ValueError("ペーパー観測CSVの戦略・取引日が一致しません")
        if status == "約定":
            at = datetime.fromisoformat(row["observed_at_jst"])
            price = float(row["price_yen"])
            shares = int(row["shares"])
            if (at.utcoffset() != JST.utcoffset(None) or at.date().isoformat() != day or at.hour < 9 or
                    not math.isfinite(price) or price <= 0 or not 0 < shares <= expected[code,leg] or
                    shares % 100 or not row["source"].strip()):
                raise ValueError(f"{code} {leg} の時刻、価格、株数、観測元を確認してください")
            entries[code,leg] = (status, at.isoformat(), price, shares)
        elif status in ("未計測", "約定なし"):
            if any(row[k] for k in ("observed_at_jst","price_yen","shares")):
                raise ValueError(f"{code} {leg} は未計測・約定なしの場合、日時・価格・株数を空欄にしてください")
            entries[code,leg] = (status, None, None, 0 if status == "約定なし" else None)
        else:
            raise ValueError(f"{code} {leg} の記録は未計測、約定なし、約定のいずれかです")
    return entries


def execution_cost(opening, closing, buy, sell):
    b_status, b_time, b_price, b_qty = buy
    s_status, s_time, s_price, s_qty = sell
    if b_time and s_time and s_time <= b_time:
        raise ValueError("売り約定時刻が買い約定時刻より後になるよう確認してください")
    valid_open = pd.notna(opening) and opening > 0
    valid_close = pd.notna(closing) and closing > 0
    buy_gap = b_price - opening if b_price and valid_open else None
    sell_gap = closing - s_price if s_price and valid_close else None
    roundtrip = None
    if buy_gap is not None and sell_gap is not None and b_qty == s_qty:
        roundtrip = buy_gap + sell_gap
    measurement = "計測済み" if roundtrip is not None else "約定なし" if (
        b_status == s_status == "約定なし") else "未計測"
    return dict(zip(EXTRA_FIELDS[3:], [
        b_status,b_time,b_price,b_qty,s_status,s_time,s_price,s_qty,buy_gap,sell_gap,
        10_000*buy_gap/opening if buy_gap is not None else None,
        10_000*sell_gap/closing if sell_gap is not None else None,
        roundtrip*b_qty if roundtrip is not None else None,
        10_000*roundtrip/opening if roundtrip is not None else None, measurement]))


def close(args):
    if jst_now() < datetime.fromisoformat(args.day + "T15:30:00+09:00"):
        raise ValueError("引け以降に実行してください")
    ctx = inputs_for(args.day)
    for key in args.strategy:
        book = HERE/"desk"/key
        folder = book/args.day
        with book_lock(book):
            from paper_drafts import REFERENCE_START, reconstruction
            if (folder/"closing.json").is_file():
                continue
            sealed = (folder/"confirmation.json").is_file()
            if sealed:
                seal = read(folder/"confirmation.json")
                morning_record = read(folder/"morning.json")
                order_file = folder/"confirmed.csv"
            elif args.day >= REFERENCE_START and key in active_strategies(args.day):
                folder.mkdir(parents=True, exist_ok=True)
                market_day, market = market_for(ctx)
                nav = previous_state(book, args.day, reference=True)
                values, evidence = score(key, market_day, market, ctx, folder, False)
                orders, _ = shaped_orders(key, market_day, market, values, nav)
                order_file = folder/"reference-orders.csv"
                csv(pd.DataFrame(orders, columns=PLAN_FIELDS+["company_name","entry_instruction","exit_instruction"]), order_file)
                morning_record = dict(case=key, day=args.day, decision=ctx.decision, roundtrip_bp=0, inputs=evidence)
                seal = dict(case=key, day=args.day, orders=len(orders), previous_nav=nav, orders_sha=sha(order_file),
                            saved_jst=jst_now().isoformat(), draft=morning_record, **reconstruction(args.day, ctx.decision))
                save(folder/"reference.json", seal)
            else:
                continue
            if sha(order_file) != seal["orders_sha"] or ctx.decision != morning_record["decision"]:
                raise ValueError(f"{key} {args.day} の確定注文が変更されています")
            orders = frame(order_file).to_dict("records")
            codes = [str(order["code"]) for order in orders]
            if not sealed and not (folder/"paper-observations.csv").exists():
                csv(observation_template(orders, args.day), folder/"paper-observations.csv")
            obs = observations(folder, orders, args.day, key)
            try:
                market, quotes = official_quotes(ctx, codes) if orders else (None, {})
            except WaitForData as exc:
                print(key, "公式価格待ち", exc)
                continue
            plan = [{**order, "j": j} for j, order in enumerate(orders)]
            modeled = replay.settle_holdout(market, 1, plan) if orders else []
            for fill in modeled:
                code = fill["code"]
                q = quotes[code]
                fill.update(official_open_yen=q.O, official_close_yen=q.C,
                            **execution_cost(q.O, q.C, obs[code,"buy"], obs[code,"sell"]))
            unresolved = any(r["execution_note"] in ("flat_flags_unknown","missing_close_mark","locked_exit_mark")
                             or r["bound_exception"] for r in modeled)
            pnl = sum(r["pnl"] for r in modeled)
            if sha(DATA/".remote.json") != ctx.manifest_sha:
                raise WaitForData("計算中にR2のマニフェストが更新されました。再実行してください")
            csv(pd.DataFrame(modeled, columns=PLAN_FIELDS+EXEC_FIELDS+EXTRA_FIELDS), folder/"fills.csv")
            save(folder/"closing.json", {"case": key, "day": args.day, "decision": ctx.decision,
                 "start_nav": seal["previous_nav"], "end_nav": None if unresolved else seal["previous_nav"] + pnl,
                 **({"reconstruction": seal} if not sealed else {}),
                 "reference_pnl_0bp": pnl, "requires_review": unresolved, "fills": sum(r["filled"]>0 for r in modeled),
                 "cost_measured_rows": sum(r["cost_measurement"]=="計測済み" for r in modeled),
                 "paper_observations_sha": sha(folder/"paper-observations.csv"),
                 "fills_sha": sha(folder/"fills.csv"), "confirmed_sha": seal["orders_sha"],
                 "saved_jst": jst_now().isoformat()})
            print(key, "締めを保存", folder)


def demo(keys):
    print("デモ｜検算済みの2025年の注文例")
    order_fields = PLAN_FIELDS + ["company_name", "entry_instruction", "exit_instruction"]
    for key in keys:
        day = DEMO_DAYS[key]
        example = HERE / "preview" / key / day / "plan.csv"
        orders = frame(example).reindex(columns=order_fields)
        folder = HERE / "demo" / key / day
        csv(orders, folder / "plan.csv")
        observations_path = folder / "paper-observations.csv"
        if not observations_path.exists():
            csv(observation_template(orders.to_dict("records"), day), observations_path)
        save(folder / "morning.json", {"mode": "demo", "case": key, "day": day,
                                      "orders": len(orders), "saved_jst": jst_now().isoformat()})
        print(f"\n{key}  {day}  {len(orders)}銘柄  {folder}")
        columns = {"rank": "順位", "code": "コード", "company_name": "銘柄名", "shares": "株数"}
        print(orders[list(columns)].rename(columns=columns).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Frozen holdout paper desk")
    parser.add_argument("action", choices=("demo","preview","morning","confirm-preview","close"))
    parser.add_argument("--day", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--strategy", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    parser.add_argument("--refresh", action="store_true", help="日銀と東京電力の公表ファイルを更新")
    args = parser.parse_args()
    if args.action == "demo":
        if args.day or args.refresh:
            parser.error("demo は検算済みの取引日を使います。--day と --refresh は不要です")
        demo(args.strategy)
        return
    args.day = args.day or jst_now().date().isoformat()
    args.preview = args.action == "preview"
    if args.action == "close":
        close(args)
    elif args.action == "confirm-preview":
        confirm_preview(args)
    else:
        morning(args)


if __name__ == "__main__":
    main()

def contract_sha(path):
    """Validate both the running release and the original signed-off strategy identity."""
    from hashlib import sha256
    payload=path.read_bytes()
    approved=read(HERE.parent/"pair_paths.json")
    entry=approved.get(path.name)
    if entry is None:
        return sha(path)
    if path.name=="paper_pairs.py":
        # Compare the approved source identity without executing or writing the reconstructed bytes.
        values=path.with_suffix(".pins").read_text(encoding="ascii").splitlines()
        if len(values)!=4:
            raise ValueError("Missing verification records")
        for i,value in enumerate(values):
            fragment=f'Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[{i}]'.encode()
            if len(value)!=64 or any(x not in "0123456789abcdef" for x in value) or payload.count(fragment)!=1:
                raise ValueError("Invalid verification reference")
            payload=payload.replace(fragment,bytes([34])+value.encode("ascii")+bytes([34]))
    if sha256(payload).hexdigest()!=entry["runtime"]:
        raise ValueError("Changed pair engine")
    if payload.count(b"paper_runtime/")!=entry["paths"]:
        raise ValueError("Path map mismatch")
    source=payload.replace(b"paper_runtime/",b"reports/")
    if path.name=="paper_pairs.py":
        if source.count(b"p.name:holdout.contract_sha(p)")!=1:
            raise ValueError("Pair identity mismatch")
        source=source.replace(b"p.name:holdout.contract_sha(p)",b"p.name:holdout.sha(p)")
    signed=sha256(source).hexdigest()
    if signed!=entry["source"]:
        raise ValueError("Pair strategy identity changed")
    return signed
