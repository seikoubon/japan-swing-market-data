"""Reproduce frozen registrations, then evaluate one unused period."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import ModuleType
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNNER_BYTES = Path(__file__).read_bytes()
REPORTS = ROOT.parent
PREVIOUS = REPORTS / "holdout-open-close-20261120"
ARCHIVES = [REPORTS / f"hour-2m-{suffix}" for suffix in ("20261119", "20261119-2213", "20261119-2318", "20261120-0041")]
EXCLUDED = {"MC04", "QC4", "NZ001", "NH001", "OC-23", "OC-18", "QG004", "PY002", "OV001"}
SESSION = ROOT / "session.json"
sys.path.insert(0, str(PREVIOUS))
import replay as prior
from holdout_market import HeldoutMarket, START, END, labels
from holdout_run import statistics, write_detail
from replay import engine, read

ORIGINAL_PANELS = engine.panels
ORIGINAL_SETTLE = prior.settle_holdout
DATA = Path.home() / "japan-swing-trading/data"

# Each row uses the frozen signal code. Selection is based on records through 2023 only.
MARKET = {
    "MB05": ("macro_queue", "中国固有の景気需要（国内上場ETF）"),
    "XP01": ("index_pressure", "日次レバレッジ調整"),
    "NN002": ("index_structure", "住宅・オフィスの用途別価格"),
    "N1": ("transmission", "異業種へのVWAP乖離の伝播"),
    "SC04": ("synthetic_queue", "呼値区分をまたぐ価格吸収"),
    "MB07": ("macro_queue", "穀物投入原価（国内上場商品）"),
    "JT03": ("risk_channels", "上昇の業種への広がり"),
    "TR03": ("trigger_days", "推定価格規制後の代替取引"),
    "JZ02": ("index_construction", "最小分散への資金移動の価格代理"),
    "M1": ("analogues", "商い集中日の終値とVWAP"),
    "NN004": ("index_structure", "卸売・小売の価格と原価の伝播"),
    "NS001": ("fund_arbitrage", "ETFと現物指数の価格差"),
    "K06": ("queue_research", "急変後の価格発見"),
}
MATERIAL = {
    "OL004": ("primary_bond_auctions", "超長期国債の入札と価格テール"),
    "OL001": ("primary_bond_auctions", "国債入札での応募と価格テール"),
    "JE01": ("release_windows", "決算の発表時刻と価格反応"),
}
ADDITIONAL_MATERIAL = {
    "P3": ("disclosure_paths", "公表空売り残高で計算間隔の異なる保有者の交代"),
}
NEXT_MATERIAL = {
    "OA004": ("trade_value_and_volume", "初回の輸出入数量の勢いの違い"),
    "OF001": ("power_curve_shapes", "電力スポットの時間帯別の下限価格の集中"),
    "BF02": ("fundamentals_queue", "蓄積資本の追加収益率"),
    "QV3": ("queria_value", "資金の過不足を個別株の売買代金日数で換算"),
    "JG11": ("weighted_shares", "期末残高と期中平均から買戻し時期を推定"),
    "F2": ("financial_bridges", "年度計画の営業利益の季節配分"),
    "JY01": ("operating_currency", "決算実績から推定した円相場感応度"),
    "QD002": ("card_business_mix", "発行会社系統別のカード決済のシェア"),
}
ENVIRONMENT_MATERIAL = {
    "PX001": ("ocean_resource_conditions", "親潮の縮小と北日本の海水温"),
    "QH002": ("grid_actual_and_dispatch_plan", "残余需要と発電供給計画のずれ"),
    "NY003": ("power_market", "電力売買ブロック成立難と費用耐性"),
    "NZ003": ("reserve_compliance", "準備適用先と非適用先の資金移動"),
    "RE01": ("property_news", "J-REIT分配見通しから普通株の反応"),
    "JV03": ("valuation_updates", "日次評価表で実績・見通し利回りがともに移動"),
}
DISCLOSURE_MATERIAL = {
    "DN05": ("directed_queue", "最高益を記録した会社からの利食い圧力"),
    "VM01": ("market_claims", "負債全額控除後の現金と株価"),
    "VM02": ("market_claims", "市場が要求する成長率と内部留保"),
    "JC12": ("cash_disclosure_cadence", "四半期で利益に遅れて出る営業CF"),
    "JG04": ("forecast_choices", "通期売上据え置き時のコスト見通し"),
    "JG13": ("weighted_shares", "株数の期末と平均の差が翌期EPSに波及"),
    "NM001": ("corporate_boundary", "子会社の異動で入った資産の回収"),
    "E1": ("capital_accounts", "配当と利益以外の株主資本変動"),
    "CA02": ("calendar_accounts", "市場休業日数を考慮した個人消費売上"),
}
REMAINING_MATERIAL = {
    "CR04": ("credit_calendar", "日々公表の信用売りと大口空売りの方向が逆"),
    "X4": ("settlement_clock", "年度末の月内受渡と配当性向"),
    "L1": ("stress_networks", "低自己資本株の下値ショックの波及"),
    "PG003": ("department_store_capacity", "都市と郊外の百貨店売上の分化"),
    "OS004": ("building_use_mix", "公的建築と民間建築の着工が逆方向"),
    "PP003": ("jgb_settlement_pressure", "国債受渡フェイルと担保料の逆行"),
    "QJ001": ("regulated_power_bills", "規制料金と自由料金の燃料費転嫁差"),
    "JY03": ("operating_currency", "円高と円安で営業利益率感応度が異なる"),
    "QD004": ("card_business_mix", "国外カード決済と国内小売の差"),
}


def save(path, payload):
    engine.save(path, payload)


def set_arithmetic_threads():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")


def now():
    return datetime.now().astimezone()


def before_cutoff():
    return now() < datetime.fromisoformat(read(SESSION)["stop_new_at"])


def all_registrations():
    return {
        row["id"]: (archive, row)
        for archive in ARCHIVES
        for row in read(archive / "registry.json")["candidates"]
        if row["account"] == "long"
    }


def archive_spec(key, archive, row, declaration):
    batch = archive / row["batch"]
    archived = batch / (key + "-long")
    assert key not in EXCLUDED and min(row["annual22"], row["annual23"]) > 0
    module, mechanism = declaration
    old_freeze = read(batch / "freeze.json")
    source = archive / f"{module}.py"
    assert engine.sha(source) == old_freeze["code"], key
    return {
        "archive": archive.name, "batch": row["batch"], "module": module, "mechanism": mechanism,
        "rule": old_freeze["rules"][key], "slots": old_freeze.get("slots", {}).get("long", row.get("buy_slots", 5)),
        "source_sha256": engine.sha(source), "registry_sha256": engine.sha(archive / "registry.json"),
        "prior_orders_sha256": engine.sha(archived / "orders.csv.gz"), "prior_daily_sha256": engine.sha(archived / "daily.csv"),
    }


def supplement():
    target = ROOT / "fixed-supplement.json"
    if not target.exists():
        venue = all_registrations()
        added = {key: archive_spec(key, *venue[key], declaration) for key, declaration in ADDITIONAL_MATERIAL.items()}
        save(target, {"fixed_at": now().isoformat(), "inherits": engine.sha(ROOT / "fixed-protocol.json"),
                      "candidates": added, "grouping": {"P3": "JPX公表日単位に集計。各銘柄の発動条件を満たした最新公表日。"},
                      "selection": "2022・2023年とも黒字で24か月に約定。JPX公表日付き保存版で検証でき、先に選んだ価格・入札とは異なる仮説。"})
    return read(target)


def next_phase():
    target = ROOT / "fixed-phase3.json"
    if not target.exists():
        venue = all_registrations()
        added = {key: archive_spec(key, *venue[key], declaration) for key, declaration in NEXT_MATERIAL.items()}
        save(target, {"fixed_at": now().isoformat(), "inherits": engine.sha(ROOT / "fixed-protocol.json"),
                      "candidates": added,
                      "grouping": {
                          "OA004": "輸出・輸入速報を同じ月次公表で区切る。前回速報の公表月を跨がない。",
                          "OF001": "一日前市場の受渡日ごとの48枠を一公表回とし、最後に利用できた受渡日に帰属。",
                          "BF02": "発注株の判定時点の最新のEDINET原書類番号で集計。",
                          "QV3": "発注株の判定時点の最新のEDINET原書類番号で集計。",
                          "JG11": "発注株の判定に使った最新の本決算短信の開示番号で集計。",
                          "F2": "発注株の判定に使った最新の本決算短信の開示番号で集計。",
                          "JY01": "最新の利用可能なドル円17時公表回で区切る。",
                          "QD002": "最新の月報公表回で区切る。調査終了後に新しい統計で置換しない。",
                      },
                      "selection": "価格データ型とは異なる原資・需給・開示へ広げる。2022・2023年の利益と取引月の分布を照合し、公式に初回版を確定できる案を先行。"})
    return read(target)


def protocol_for(key):
    for filename in ("fixed-protocol.json", "fixed-supplement.json", "fixed-phase3.json", "fixed-phase4.json",
                     "fixed-phase5.json", "fixed-phase6.json"):
        file = ROOT / filename
        if file.exists():
            spec = read(file)["candidates"].get(key)
            if spec:
                return file, spec
    raise ValueError(f"未固定の候補 {key}")


def environment_phase():
    target = ROOT / "fixed-phase4.json"
    if not target.exists():
        venue = all_registrations()
        added = {key: archive_spec(key, *venue[key], declaration) for key, declaration in ENVIRONMENT_MATERIAL.items()}
        save(target, {"fixed_at": now().isoformat(), "inherits": engine.sha(ROOT / "fixed-protocol.json"),
                      "candidates": added,
                      "grouping": {
                          "PX001":"気象庁の対象月。海水温と海流の両方が揃った公表日後だけを使用。",
                          "QH002":"対象日単位。3版の最後の公開日時が確定した回。",
                          "NY003":"JEPX受渡日単位。財務は選別のための先行情報として別途記録。",
                          "NZ003":"日銀確報の対象日単位。公表時点を満たした最新の算出回。",
                          "RE01":"集計を更新した最新J-REIT決算公表日。複数同日の短信は同一回。",
                          "JV03":"銘柄別の評価表更新日と銘柄コードの組。合致した決算情報の公表日は別に記録。",
                      },
                      "selection":"公表文と原時刻を追跡しやすい海況・電力・日銀と、発想の異なる公表型を追加。過去に評価した期間を照合。"})
    return read(target)


def disclosure_phase():
    target = ROOT / "fixed-phase5.json"
    if not target.exists():
        venue = all_registrations()
        added = {key: archive_spec(key, *venue[key], declaration) for key, declaration in DISCLOSURE_MATERIAL.items()}
        group = {key:("発注した銘柄の最新EDINET原提出書類番号。DN05の発信銘柄の資料は入力側に記録。"
                      if key in ("DN05","VM01","VM02") else "発注銘柄のトリガーになった初回TDnet開示番号。")
                 for key in added}
        save(target,{"fixed_at":now().isoformat(),"inherits":engine.sha(ROOT/"fixed-protocol.json"),"candidates":added,
                     "grouping":group,
                     "selection":"同じ保存版から時刻の確認が可能な財務・資産・開示に由来する登録済み仮説を確認。基準・順位・費用条件は当初のまま。"})
    return read(target)


def remaining_phase():
    target = ROOT / "fixed-phase6.json"
    if not target.exists():
        venue = all_registrations()
        added = {key:archive_spec(key,*venue[key],declaration) for key,declaration in REMAINING_MATERIAL.items()}
        group = {
            "CR04":"発注銘柄につき、判定に用いた信用売残の初回公表日と空売り残高公表日のうち遅い公表日。",
            "X4":"保有銘柄の年初時点に固定した初回本決算短信。",
            "L1":"保有銘柄の月末台帳の初回本決算短信。発信側の資料は入力側で確認。",
            "PG003":"全国百貨店の地区別売上速報の対象月。",
            "OS004":"国土交通省の建築着工統計の対象月。",
            "PP003":"フェイル状況と日次GC・コールの集約が揃った観測月。",
            "QJ001":"地域電力会社で最後に更新した月次料金公表日時と地域。",
            "JY03":"利用可能な日銀ドル円17時中値の最終公表日。",
            "QD004":"発注時に利用可能な特定サービス産業動態統計の最終月次公表。",
        }
        save(target,{"fixed_at":now().isoformat(),"inherits":engine.sha(ROOT/"fixed-protocol.json"),
                     "candidates":added,"grouping":group,
                     "selection":"ほかの候補と同一の2年黒字条件。最後に残る異なる材料と、同系統でも入力の論点が異なる案を確認。取得できない初回段階は記録。"})
    return read(target)


def freeze():
    target = ROOT / "fixed-protocol.json"
    if target.exists():
        return read(target)
    venue = all_registrations()
    inventory = []
    candidates = {}
    for key, (archive, row) in venue.items():
        batch = archive / row["batch"]
        old = batch / (key + "-long")
        prior_days = pd.read_csv(old / "daily.csv", dtype={"day": str})
        monthly = prior_days.groupby(prior_days.day.str[:7]).agg(pnl=("pnl", "sum"), days=("buy", lambda n: n.gt(0).sum()))
        positive_months = monthly.pnl.clip(lower=0)
        positive_days = prior_days.pnl.clip(lower=0)
        inventory.append({
            "id": key, "name": row["name"], "batch": str(batch.relative_to(REPORTS)), "excluded": key in EXCLUDED,
            "2022_pct": row["annual22"], "2023_pct": row["annual23"], "days": row["days"],
            "active_months": int(monthly.days.gt(0).sum()), "positive_months": int(monthly.pnl.gt(0).sum()),
            "largest_gain_month_share_pct": 100 * positive_months.max() / positive_months.sum(),
            "three_best_days_share_pct": 100 * positive_days.nlargest(3).sum() / positive_days.sum(),
        })
        if key not in MARKET and key not in MATERIAL:
            continue
        assert key not in EXCLUDED and min(row["annual22"], row["annual23"]) > 0
        module, mechanism = (MARKET | MATERIAL)[key]
        old_freeze = read(batch / "freeze.json")
        source = archive / f"{module}.py"
        assert engine.sha(source) == old_freeze["code"], key
        candidates[key] = {
            "archive": archive.name, "batch": row["batch"], "module": module, "mechanism": mechanism,
            "rule": old_freeze["rules"][key], "slots": old_freeze.get("slots", {}).get("long", row.get("buy_slots", 5)),
            "source_sha256": engine.sha(source), "registry_sha256": engine.sha(archive / "registry.json"),
            "prior_orders_sha256": engine.sha(old / "orders.csv.gz"), "prior_daily_sha256": engine.sha(old / "daily.csv"),
        }
    pd.DataFrame(inventory).to_csv(ROOT / "prior-inventory.csv", index=False, encoding="utf-8-sig")
    contents = {
        "fixed_at": now().isoformat(), "period": [START, END], "baseline": ["2022-01-04", "2023-12-29"],
        "excluded": sorted(EXCLUDED), "capital": 2_000_000, "lot": 100, "roundtrip_bp": 0, "mode": "long only",
        "reserve_2026": True, "benchmark": "cash, 0 yen",
        "budget": "min(2m yen, prior end-of-day NAV); retain frozen slot count and upper-limit reservation, scan ranked list on sub-lots, submit without same-day resizing",
        "execution": "reuse prior holdout round lots, same opening and closing auction prices and exceptions; unresolved close is a mark only; allocation and halt not identifiable on daily bars",
        "market_gate": "both years in profit, at least 100 entry days and 250 fills, max DD >= -15%, no unresolved fills or price bound breach",
        "material_gate": "both years in profit, max DD >= -15%, no unresolved fills or price bound breach, at least 90% of expected releases with verifiable dates and initial required values, at least 5 traded groups with at least 3 and at least half profitable, profit remains after subtracting the largest positive group's P&L without resized re-run",
        "grouping": {"OL001": "one official auction result date since latest 10/20/30-year release; an excluded dated issue resets activity",
                     "OL004": "one official auction result date since latest 20/30-year release; an excluded dated issue resets activity",
                     "JE01": "initial published issuer earnings report ID used in the registered decision; if multiple, most recent eligible report used by that stock"},
        "sensitivity": "only for passes when time remains; original daily rules and ranking, re-size each day from cost-adjusted previous NAV. Explicit fee = (entry plus exit trade notional) times roundtrip bp / 20000. No extra slippage, calculate fees without per-order yen rounding.",
        "selection": "both initial years positive, broad distribution of days and monthly P&L, retrievable point-in-time inputs, favour distinct mechanisms. Validate prior outcome-period use before evaluating.",
        "candidates": candidates,
    }
    save(target, contents)
    return contents


@contextmanager
def context(archive, outputs, forward):
    paths = list(sys.path)
    original_flags = engine.base.FLAGS
    original_labels = engine.base.LABELS
    old_engine_out = engine.OUT
    try:
        sys.path.insert(0, str(archive))
        engine.OUT = outputs
        if forward:
            engine.base.FLAGS = ROOT / "preparation" / "extended-calendar.npz"
            engine.base.LABELS = ROOT / "preparation" / "sector-labels.csv"
        yield
    finally:
        sys.path[:] = paths
        engine.base.FLAGS = original_flags
        engine.base.LABELS = original_labels
        engine.OUT = old_engine_out


def read_module(name, path, outputs, changes=()):
    text = path.read_text(encoding="utf-8-sig")
    adapted = text
    recorded = []
    for original, replacement in changes:
        count = adapted.count(original)
        assert count == 1, (name, original, count)
        adapted = adapted.replace(original, replacement, 1)
        recorded.append({"original": original, "replacement": replacement})
    mod = ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(adapted, str(path), "exec"), mod.__dict__)
    if hasattr(mod, "save"):
        mod.save = lambda out, v: save(outputs / Path(out).name, v)
    save(outputs / ("code-" + name + ".json"),
         {"path": str(path), "registered_sha256": engine.sha(path),
          "evaluation_source_sha256_utf8": hashlib.sha256(adapted.encode()).hexdigest(), "adapter_changes": recorded})
    return mod


def date_adapter(forward):
    return [("'2023-12']", "'2025-12']")] if forward else []


def make_model(key, spec, market, outputs, forward):
    archive = REPORTS / spec["archive"]
    name = spec["module"]
    with context(archive, outputs, forward):
        if key in (MATERIAL | ADDITIONAL_MATERIAL | NEXT_MATERIAL | ENVIRONMENT_MATERIAL | DISCLOSURE_MATERIAL | REMAINING_MATERIAL):
            import material_adapter
            return material_adapter.model(key, spec, market, outputs, forward)

        source = archive / f"{name}.py"
        assert engine.sha(source) == spec["source_sha256"]
        changes = []
        if key in ("NN002", "NN004", "NS001"):
            shared = [*date_adapter(forward)]
            if forward:
                shared += [("'2023-12-29'", "'2025-12-30'")]
            read_module("asset_history", archive / "asset_history.py", outputs, shared)
            if key == "NS001":
                read_module("index_structure", archive / "index_structure.py", outputs, date_adapter(forward))
            else:
                changes = date_adapter(forward)
        elif key in ("MB05", "MB07", "XP01", "JZ02", "SC04"):
            changes = date_adapter(forward)
            if forward and key.startswith("MB"):
                changes += [("'2023-12-29'", "'2025-12-30'")]
        elif key == "JT03" and forward:
            changes = [("range(2018,2024)", "range(2018,2026)")]
        mod = read_module(name, source, outputs, changes)
        if key == "N1":
            return lambda day: mod.predict(day, np.log(day.c / day.vwap)), None
        if key in ("M1", "K06"):
            matching = importlib.import_module("matched")
            matching.panels = engine.panels
            fn = mod.m1 if key == "M1" else mod.DEFS[key][-1]
            match = matching.Matched(market, fn)
            return match.predict, None
        if key.startswith("MB"):
            data = mod.history()
            return lambda day: mod.prediction(day, data, key), None
        if key == "XP01":
            data = mod.setup()
            return lambda day: mod.score(day, data, key), None
        if key == "SC04":
            if forward:
                # The original function prepares financial arrays for its six variants.
                # For SC04 the arrays are never used in a selection or score.
                placeholder = pd.DataFrame(index=market.codes, columns=[
                    "operating_cash_flow", "net_sales", "equity_to_asset_ratio",
                    "total_issued_shares", "previous_total_issued_shares"], dtype=float)
                mod.load = lambda fields: (None, None)
                mod.group = lambda ignored: dict.fromkeys(market.dates, placeholder)
            data = mod.setup(market)
            return lambda day: mod.prediction(day, data, key), None
        data = mod.prepare(market)
        if key in ("NN002", "NN004", "NS001"):
            return lambda day: mod.score(day, data[0], data[1][key]), None
        if key == "JZ02":
            return lambda day: mod.prediction(day, data, key), None
        if key == "JT03":
            return lambda day: mod.score(day, data, key), None
        return lambda day: mod.signals(day, data)[key], None


def prepare():
    p = ROOT / "preparation"
    p.mkdir(exist_ok=True)
    meta = read(engine.base.CACHE / "meta.json")
    original = np.load(engine.base.FLAGS, allow_pickle=False)
    dates = np.array([row[0] for row in meta["days"] if row[0] <= END])
    assert dates[-1] == END and np.array_equal(dates[:len(original["dates"])], original["dates"])
    assert np.array_equal(meta["codes"], original["codes"])
    np.savez_compressed(p / "extended-calendar.npz", dates=dates, codes=original["codes"])
    labels().to_csv(p / "sector-labels.csv", index=False, encoding="utf-8")
    save(p / "provenance.json", {
        "date_range": [str(dates[0]), str(dates[-1])], "never_loaded_for_scoring": "2026",
        "extended_calendar": engine.sha(p / "extended-calendar.npz"), "sector_labels": engine.sha(p / "sector-labels.csv"),
        "jquants_r2_snapshot_index": engine.sha(DATA / ".remote.json"),
        "baseline_trade_replay": engine.sha(Path(prior.__file__)),
    })


def stable_run(key, market, signal, slots, target, strict, fee_bp=0):
    def kept(m, t, orders):
        fills = ORIGINAL_SETTLE(m, t, orders)
        if fee_bp:
            for fill in fills:
                if fill["filled"]:
                    cost = (fill["entry_yen"] + fill["filled"] * fill["close_yen"]) * fee_bp / 20_000
                    fill["pnl"] -= cost
        return fills
    prior.settle_holdout = kept
    try:
        d, o = prior.long_replay(market, key, signal, market.sessions, slots, target, strict=strict)
    finally:
        prior.settle_holdout = ORIGINAL_SETTLE
    if fee_bp:
        o["cost_yen"] = o["trading_pnl"] - o["pnl"]
        d["cost_yen"] = d.day.map(o.groupby("day").cost_yen.sum()).fillna(0)
        d.to_csv(target / "daily.csv", index=False)
        o.to_csv(target / "orders.csv.gz", index=False)
    return d, o


def check_preselection(key, spec, source_manifest):
    hit = [entry for entry in source_manifest["candidates"] if entry["candidate"] == key][0]
    if hit["ineligible"]:
        raise ValueError(hit["reason"])
    if not hit["evidence"]:
        raise ValueError("2024〜2025年の未使用調査の記録がない")
    return hit


def decision(s, provenance):
    if provenance and (provenance["coverage_pct"] < 90 or s["traded_releases"] < 5):
        return "保留", "初回資料の照合率または取引につながる公表回が基準未達"
    if s["unresolved"] or s["bounds"]:
        return "保留", "引け等の約定条件を確定できない例外あり"
    if any(v["yen"] <= 0 for v in s["annual"].values()):
        return "見送り", "両年黒字の条件を満たさない"
    if s["max_dd_pct"] < -15:
        return "見送り", "最大DDが−15%を下回った"
    if not provenance and (s["days"] < 100 or s["fills"] < 250):
        return "保留", "約定日数または約定件数が基準未達"
    if provenance:
        wins, traded = s["winning_releases"], s["traded_releases"]
        if wins < 3 or wins * 2 < traded or not s["pnl_without_best_yen"] or s["pnl_without_best_yen"] <= 0:
            return "見送り", "黒字公表回数または最大黒字回を除いた損益が基準未達"
    return "通過", "固定した両年損益・リスク・取引再現性の基準を充足"


def run(key):
    protocol_file, spec = protocol_for(key)
    candidate = ROOT / "candidates" / key
    progress = candidate / "progress.json"
    prior.OUT = ROOT / "baseline-market"
    baseline = candidate / "baseline"
    original = REPORTS / spec["archive"] / spec["batch"] / (key + "-long")
    save(progress, {"candidate": key, "status": "開始", "at": now().isoformat()})
    source_manifest = read(ROOT / "unused-period-audit.json")
    selection = check_preselection(key, spec, source_manifest)
    engine.panels = ORIGINAL_PANELS
    if not (baseline / "verification.json").exists():
        if baseline.exists():
            baseline.rename(baseline.with_name("baseline-incomplete-" + now().strftime("%H%M%S")))
        market = prior.baseline_market()
        signal, _ = make_model(key, spec, market, candidate / "inputs-baseline", False)
        d, o = stable_run(key, market, signal, spec["slots"], baseline, False)
        old_d = pd.read_csv(original / "daily.csv")
        old_o = pd.read_csv(original / "orders.csv.gz", dtype={"code": str})
        pd.testing.assert_frame_equal(d, old_d, check_dtype=False, rtol=1e-10, atol=1e-9)
        pd.testing.assert_frame_equal(o[old_o.columns], old_o, check_dtype=False, rtol=1e-10, atol=1e-9)
        assert engine.sha(original / "orders.csv.gz") == spec["prior_orders_sha256"]
        assert engine.sha(original / "daily.csv") == spec["prior_daily_sha256"]
        save(baseline / "verification.json", {"matched": True, "days": len(d), "order_rows": len(o),
                                               "final_nav": float(d.nav.iat[-1]), "archived": str(original)})
        print(f"{key} baseline equal: {len(o)} orders", flush=True)
        del market, signal, d, o, old_d, old_o
    oos = candidate / "0bp"
    if (oos / "summary.json").exists():
        print(f"{key} saved", flush=True)
        return
    if oos.exists():
        oos.rename(oos.with_name("0bp-incomplete-" + now().strftime("%H%M%S")))
    save(progress, {"candidate": key, "status": "再現一致・期間外入力の準備", "at": now().isoformat()})
    market = HeldoutMarket()
    engine.panels = lambda market: market.sectors
    outputs = candidate / "inputs-holdout"
    signal, material = make_model(key, spec, market, outputs, True)
    if not outputs.exists():
        outputs.mkdir()
    runner_sha = hashlib.sha256(RUNNER_BYTES).hexdigest()
    versions = ROOT / "code-versions"
    versions.mkdir(exist_ok=True)
    (versions / (runner_sha + ".py")).write_bytes(RUNNER_BYTES)
    proof = {"fixed_at": now().isoformat(), "registered": spec, "period": [START, END],
             "history": selection, "protocol_sha256": engine.sha(ROOT / "fixed-protocol.json"),
             "runner_sha256": runner_sha, "market": market.source_info,
             "additional_inputs": {p.name: engine.sha(p) for p in sorted(outputs.glob("*.json"))}}
    proof["candidate_protocol_file"] = protocol_file.name
    proof["candidate_protocol_sha256"] = engine.sha(protocol_file)
    if material:
        proof["material_source"] = material["provenance"]
    save(candidate / "frozen-input.json", proof)
    score_cache = {}
    def same_signal(day):
        if day.entry not in score_cache:
            score_cache[day.entry] = signal(day)
        return score_cache[day.entry]
    d, o = stable_run(key, market, same_signal, spec["slots"], oos, True)
    s = statistics(d,o)
    s["full_days"] = int(d.buy.eq(spec["slots"]).sum())
    if material:
        import material_adapter
        d, o = material_adapter.attribute(material, d, o, oos, s)
    s["candidate"] = key
    s["slots"] = spec["slots"]
    flags = o.execution_note.isin(["locked_exit_mark", "missing_close_mark", "flat_flags_unknown"])
    s["unresolved"] = int(flags.sum())
    s["decision"], s["decision_reason"] = decision(s, material["provenance"] if material else None)
    write_detail(oos, d, o, s)
    print(key, "heldout", s["total_yen"], s["decision"], flush=True)
    costs = {}
    if s["decision"] == "通過":
        for fee in (10, 30):
            if not before_cutoff():
                break
            path = candidate / f"{fee}bp"
            da, order = stable_run(key, market, same_signal, spec["slots"], path, True, fee)
            fee_stats = statistics(da, order)
            fee_stats["roundtrip_bp"] = fee
            fee_stats["total_fee_yen"] = float(order.cost_yen.sum())
            if material:
                da, order = material_adapter.attribute(material, da, order, path, fee_stats)
            write_detail(path, da, order, fee_stats)
            costs[str(fee)] = fee_stats["total_yen"]
    save(progress, {"candidate": key, "status": "完了", "at": now().isoformat(), "decision": s["decision"],
                    "cost_sensitivity_yen": costs})


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    p = argparse.ArgumentParser()
    p.add_argument("key")
    args = p.parse_args()
    if args.key == "prepare":
        freeze()
        prepare()
        return
    if args.key == "supplement":
        supplement()
        return
    if args.key == "phase3":
        next_phase()
        return
    if args.key == "phase4":
        environment_phase()
        return
    if args.key == "phase5":
        disclosure_phase()
        return
    if args.key == "phase6":
        remaining_phase()
        return
    key = args.key
    if not before_cutoff():
        print("New candidate cutoff reached.")
        sys.exit(2)
    try:
        run(key)
    except (Exception, SystemExit) as exc:
        candidate = ROOT / "candidates" / key
        baseline = candidate / "baseline" / "verification.json"
        save(candidate / "issue.json", {
            "candidate": key, "recorded_at": now().isoformat(), "baseline_verified": baseline.exists(),
            "type": type(exc).__name__, "reason": str(exc).splitlines()[0] if str(exc) else type(exc).__name__,
            "traceback": traceback.format_exc(), "resume_at": "期間外の入力・約定再生" if baseline.exists() else "登録時再現",
        })
        raise


if __name__ == "__main__":
    main()
