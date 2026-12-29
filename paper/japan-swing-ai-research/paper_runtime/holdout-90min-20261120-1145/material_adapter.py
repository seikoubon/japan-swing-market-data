"""Attribution and point-in-time data for selected material-based candidates."""
from collections import defaultdict
import importlib.util
import importlib
import json
from pathlib import Path
import re
import sys

import duckdb
import numpy as np
import pandas as pd

from runner import DATA, REPORTS, ROOT, engine, read, read_module, save

MOF = ROOT / "sources" / "mof"
SHORT_SOURCE = REPORTS / "candidate-search-ab-20261119"


def partitions(kind, first, last):
    paths = sorted((DATA / "clean" / kind).glob("*.parquet"))
    filed = [p for p in paths if first <= p.stem <= last]
    assert [p.stem for p in filed] == list(pd.period_range(first, last, freq="M").astype(str))
    snapshot = read(DATA / ".remote.json")["files"]
    pin = {p.relative_to(DATA).as_posix(): engine.sha(p) for p in filed}
    assert all(snapshot.get(k) == value for k, value in pin.items())
    return filed, pin


def event_data(records, lookup, proof):
    return {"events": records, "lookup": lookup, "provenance": proof}


def auction(key, mod, market):
    old = read(REPORTS / "hour-2m-20261120-0041" / "mof-auctions-2021-2023.json")
    new_path = MOF / "first-auction-results.json"
    new = read(new_path)
    recent = [r for r in new["observations"] if r["tenor"] in (10, 20, 30)]
    history = [r for r in old["observations"] if r["archive_crosscheck"] and r["tenor"] in (10, 20, 30)]
    tenors = (10, 20, 30) if key == "OL001" else (20, 30)
    subset = [r for r in recent if r["tenor"] in tenors]

    rates = {}
    rate_proof = None
    if key == "OL004":
        rates_path = MOF / "first-yield-vintages.json"
        if not rates_path.exists():
            excluded = [{"release_id": r["date"], "tenor": r["tenor"], "reason": "初回20・30年物流通利回りの原本が未確認"}
                        for r in subset]
            save(ROOT / "candidates" / key / "inputs-holdout" / "excluded-releases.json",
                 {"verified_auction_results": len(subset), "excluded": excluded,
                  "available_yields": str(MOF / "government-yields.json"),
                  "resume_at": "入札前営業日を基準日とする、翌営業日9:30以降に公表された財務省初回金利の保存版を照合"})
            raise ValueError(f"財務省の入札結果{len(subset)}回は検証済み。対応する初回流通利回りの公表版を確認できず{len(subset)}回を除外")
        rate_proof = read(rates_path)
        old_rates = read(REPORTS / "hour-2m-20261120-0041" / "mof-jgb-2018-2023.json")["observations"]
        rates = {r["date"]: r for r in old_rates + rate_proof["observations"]}

    values, dates, records = [], [], []
    previous = defaultdict(list)
    cal = market.dates
    for r in history + recent:
        tenor, day = r["tenor"], r["date"]
        if tenor not in tenors:
            continue
        event_id = day
        proof = r["archive_crosscheck"]
        score = 0.0
        reason = "" if proof else (r.get("exclusion") or "公開当日の値を確認できなかった")
        cover = r["bids_100myen"] / r["accepted_100myen"]
        tail = 100 * (r["highest_yield_pct"] - r["average_yield_pct"])
        past = previous[tenor]
        other = cover
        if key == "OL004":
            i = cal.searchsorted(day)
            if i > 0 and day >= str(cal[0]):
                rate_day = str(cal[i - 1])
            else:
                all_dates = np.array(sorted(rates))
                rate_day = str(all_dates[all_dates.searchsorted(day) - 1])
            market_row = rates.get(rate_day, {})
            rate = market_row.get("y" + str(tenor))
            if rate is None:
                reason = "入札前営業日の初回流通利回りが未確認"
            else:
                other = 100 * (r["average_yield_pct"] - rate)
        if not reason and len(past) >= 6:
            prev_cover, prev_tail = np.median(past[-6:], axis=0)
            tail_spread = tail - prev_tail
            if key == "OL001":
                rel_cover = cover / prev_cover - 1
                if rel_cover * tail_spread < 0:
                    score = float(np.sign(tail_spread) * min(abs(tail_spread), 20 * abs(rel_cover)))
            elif (other - prev_cover) * tail_spread > 0:
                score = float(np.sign(tail_spread) * min(abs(tail_spread), abs(other - prev_cover)))
        if not reason:
            past.append((other, tail))
        if day >= "2023-12-01":
            records.append({"release_id": event_id, "publication": day, "tenor": tenor,
                            "eligible": not reason, "score": score, "reason": reason})
        dates.append(day)
        values.append(score)
    times = cal.searchsorted(np.array(dates), side="right") + 1
    # Older auctions collapse onto the start of the panel; observations still seed the frozen prior-six histories.
    lookup = {}
    def signal(day):
        t = cal.searchsorted(day.entry)
        j = times.searchsorted(t, side="right") - 1
        active = j >= 0 and t - times[j] < 8
        weight = values[j] if active else 0.0
        if weight:
            lookup[day.entry] = dates[j]
        route = np.where(np.isin(day.sec, mod.FINANCE), 1, np.where(np.isin(day.sec, mod.CAPITAL), -1, 0))
        history = day.neutral(np.log1p(day.i[-5:]).sum(0))
        score = weight * route
        return np.where(score * history < 0, score * abs(history), np.nan)
    checked = sum(row["eligible"] for row in records if "2024" <= row["publication"] <= "2025-12-31")
    return signal, event_data(records, lookup, {
        "coverage_pct": 100 * checked / len(subset), "verified": checked, "expected": len(subset),
        "date_source": "同日付の財務省当初公表ページと公式入札結果表の値の照合。通常12:35公表、翌市場日を一日空ける。",
        "auction_source": str(new_path), "source_sha256": engine.sha(new_path), "yield_source": rate_proof and str(rates_path),
        "exclusions": [r for r in records if not r["eligible"]]
    })


def financial_frame():
    fields = "Code,DiscDate,DiscTime,DiscNo,DocType,CurPerType,CurFYSt,CurFYEn,CurPerEn,FOP,FSales,FDivAnn,TA"
    paths, pin = partitions("financials", "2020-01", "2025-12")
    with duckdb.connect(config={"threads": 2}) as db:
        f = db.read_parquet([str(p) for p in paths], union_by_name=True).project(fields).df()
    f = f[f.DiscDate.dt.strftime("%Y-%m-%d").le("2025-12-30")].drop_duplicates().copy()
    mask = f.DocType.str.endswith("FinancialStatements_Consolidated_JP", na=False)
    c = f[mask & f.CurPerType.isin(["1Q", "2Q", "3Q"])].copy()
    keys = ["Code", "CurFYSt", "CurPerType"]
    c = c.sort_values(["DiscDate", "DiscTime", "DiscNo"], na_position="first")
    first = c.drop_duplicates(keys).copy()
    overlap = c[c.duplicated(["DiscNo"], keep=False) & c.DiscNo.notna()]
    ambiguous = first.DiscNo.isin(overlap.DiscNo)
    missing = ~first.DiscTime.astype(str).str.match(r"^\d\d:\d\d") | first.DiscNo.isna()
    dates = first.DiscDate < first.CurPerEn
    g = c.loc[c.DiscDate.notna()].copy()
    same_time = g.duplicated(keys + ["DiscDate", "DiscTime"], keep=False)
    duplicate_stamp = pd.MultiIndex.from_frame(g.loc[same_time, keys + ["DiscDate", "DiscTime"]])
    at_issue = pd.MultiIndex.from_frame(first[keys + ["DiscDate", "DiscTime"]]).isin(duplicate_stamp)
    first["reason"] = np.select([ambiguous, missing, dates, at_issue],
        ["同一開示番号に相反するレコード", "開示時刻または開示番号欠落", "会計期間と開示日の不整合", "同時刻の開示の先後が不明"], default="")
    bad = first[first.reason.ne("")]
    drop = pd.MultiIndex.from_frame(f[keys]).isin(pd.MultiIndex.from_frame(bad[keys]))
    scope = first[first.DiscDate >= pd.Timestamp("2024-01-01")]
    counts = scope.reason.value_counts().to_dict()
    return f.loc[~drop], scope, pin, counts, bad


def earnings(mod, market, outputs):
    source, scope, pin, counts, bad = financial_frame()
    mod.read = lambda kind, fields: source[fields.split(",")].copy()
    book, *_ = data = mod.prepare(market)
    verified = int(counts.get("", 0))
    expected = len(scope)
    save(outputs / "financial-partitions.json", pin)
    bad.to_csv(outputs / "financial-exclusions.csv", index=False, encoding="utf-8-sig")
    # Follow the original release window order for date selection and per-name deduplication.
    lookup = {}
    by_date = sorted(book.items())
    def signal(day):
        scores = mod.signals(day, data)["JE01"]
        if (scores > 0).any():
            pieces = [value for k, value in by_date if day.dates[-7] < k <= day.dates[-2]]
            releases = pd.concat(pieces)
            releases = releases[~releases.index.duplicated(keep="last")]
            for code in day.codes[scores > 0]:
                lookup[(day.entry, code)] = str(releases.loc[code, "DiscNo"])
        return scores
    all_temporal = pd.concat(book.values()).drop_duplicates("DiscNo")
    events = [{
        "release_id": str(r.DiscNo), "publication": r.DiscDate.strftime("%Y-%m-%d"), "publication_time": str(r.DiscTime),
        "issuer_code": code, "eligible": True, "score": float(r.op),
    } for code, r in all_temporal.iterrows()]
    coverage = {"verified": verified, "expected": expected, "coverage_pct": 100 * verified / expected,
                "date_source": "TDnet開示日時を含むJ-Quants財務情報の初回レコード。2026-11-16以前の訂正は別DiscNoが原則。初回と同時で先後不明なもの・資料不備を除外。",
                "document_spec": "https://jpx-jquants.com/ja/spec/fin-summary",
                "limitations": "すべての初回PDF/XBRLとの独立照合は未実施。凍結ルールの15:00基準を維持。2024-11-05以降の東証引け延長で15:00台前半も翌市場日反応扱いになる。",
                "exclusion_counts": {k: int(v) for k, v in counts.items() if k}}
    return signal, event_data(events, lookup, coverage)


def short_reports(mod, market, outputs):
    def load_normalizer():
        file = SHORT_SOURCE / "pit_features.py"
        spec = importlib.util.spec_from_file_location("frozen_pit_features", file)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        return source.normalize, engine.sha(file)
    normalize, code_sha = load_normalizer()
    paths, pin = partitions("short_sales", "2023-12", "2025-12")
    with duckdb.connect(config={"threads": 2}) as con:
        con.read_parquet([str(p) for p in paths], union_by_name=True).create_view("source")
        rel = con.sql("""SELECT Code,cast(DiscDate as varchar) DiscDate,cast(CalcDate as varchar) CalcDate,
            PrevRptDate,PrevRptRatio,ShrtPosToSO,Notes,SSName,FundName,DICName,_row_hash
            FROM source WHERE DiscDate BETWEEN DATE '2023-12-01' AND DATE '2025-12-30'""")
        rows = [dict(zip(rel.columns, r)) for r in rel.fetchall()]
    normalized, reasons = normalize(rows)
    del rows
    old_path = SHORT_SOURCE / "events.parquet"
    with duckdb.connect(config={"threads": 2}) as con:
        old = con.read_parquet(str(old_path)).filter("publication >= '2023-12-01'").df()
    new = pd.DataFrame(normalized)
    test = new[new.publication < "2024-01-01"]
    keep = set(old.loc[old.valid, "event_id"]) & set(test.loc[test.valid, "event_id"])
    assert len(keep) / old.valid.sum() > .995
    # Freezing the already-reviewed December records also preserves timing at the year boundary.
    f = pd.concat([old, new[new.publication >= "2024-01-01"]], ignore_index=True)
    grouped = f[f.valid & (f.calc <= f.publication)].copy()
    span = (pd.to_datetime(grouped.calc) - pd.to_datetime(grouped.previous)).dt.days
    change = grouped.current_ratio - grouped.previous_ratio
    grouped["fast"] = change.where(span.le(5), 0)
    grouped["slow"] = change.where(span.ge(20), 0)
    daily = grouped.groupby(["Code", "publication"], as_index=False)[["slow", "fast"]].sum()
    daily["score"] = (-daily.slow).where(daily.fast * daily.slow < 0)
    scorer = mod.Events(daily, "publication")
    lookup = {}
    date_groups = sorted(scorer.by)
    def signal(day):
        scores = scorer.get(day, 5)
        if (scores > 0).any():
            selected = {}
            for d in reversed(date_groups):
                if d > day.dates[-2]:
                    continue
                if d <= day.dates[-7]:
                    break
                for code in scorer.by[d].index:
                    selected.setdefault(code, d)
            for code in day.codes[scores > 0]:
                lookup[(day.entry, code)] = selected[code]
        return scores
    actual = f.groupby("publication").valid.agg(["size", "sum"])
    meta = (actual.loc["2024-01-01":]).to_dict("index")
    event_keys = set(daily.loc[daily.score.notna(), "publication"])
    events = [{"release_id": day, "publication": day, "eligible": bool(row["sum"]), "source_rows": int(row["size"]),
               "valid_rows": int(row["sum"]), "any_cross_group_signal": day in event_keys}
              for day, row in actual.to_dict("index").items()]
    expected = len(meta)
    verified = sum(row["sum"] > 0 for row in meta.values())
    with duckdb.connect(config={"threads": 2}) as con:
        con.from_df(f).write_parquet(str(outputs / "short-reports-first-and-excluded.parquet"), compression="zstd")
    save(outputs / "short-partitions.json", pin)
    proof = {"verified": verified, "expected": expected, "coverage_pct": 100*verified/expected,
             "date_source": "JPX空売り残高の公表日を収録した保存済みJ-Quants月次データ。公表は通常17:00。登録ルールどおり一営業日を空け、同計算日の再公表や注記付き行を除外。",
             "public_spec": "https://www.jpx.co.jp/markets/public/short-selling/index.html",
             "normalizer_sha256": code_sha, "invalid_row_counts": reasons,
             "excluded_rows_in_2024_25": int((~f.valid & f.publication.ge("2024-01-01")).sum()),
             "time_caveat": "日別の公開実績分は不明。保有者・銘柄・計算日で記号注記と重複を確認。"}
    return signal, event_data(events, lookup, proof)


def model(key, spec, market, outputs, forward):
    archive = REPORTS / spec["archive"]
    changes = []
    if forward and key in ("RE01","JV03"):
        changes.append(("'2023-12']", "'2025-12']"))
        if key == "RE01":
            changes.append(("    factors={}","    global reit_release_rows\n    reit_release_rows=daily\n    factors={}"))
    mod = read_module("registered_" + spec["module"], archive / (spec["module"] + ".py"), outputs, changes)
    mod.OUT = archive
    if not forward:
        if key == "BF02":
            matches = mod.matching
            matches.panels = engine.panels
            book = mod.setup()
            method = matches.Matched(market, lambda day: mod.feature(day, book, key))
            return method.predict, None
        if key == "DN05":
            prepared = mod.setup()
            return lambda day: mod.predict(day,prepared,key), None
        if key == "L1":
            prepared = mod.ledger()
            return lambda day: mod.predict(day,key,prepared), None
        if key in ("QD002", "QD004"):
            importlib.import_module("special_service_inputs").OUT = archive
        if key == "QV3":
            original = importlib.import_module("queria_pit")
            original.SNAP = archive / "queria-snapshot"
            original.DEST = archive / "queria-data"
        prepared = mod.prepare(market)
        return lambda day: mod.signals(day, prepared)[key], None
    if key.startswith("OL"):
        return auction(key, mod, market)
    if key == "P3":
        return short_reports(mod, market, outputs)
    if key == "JE01":
        return earnings(mod, market, outputs)
    if key in ("OA004", "OF001"):
        import market_materials
        if key == "OA004":
            return market_materials.customs_model(mod, market, outputs)
        return market_materials.power_model(market, outputs)
    if key in ("BF02", "QV3", "DN05", "VM01", "VM02", "JG11", "F2", "JC12", "JG04", "JG13", "NM001", "E1", "CA02"):
        import fundamentals_adapter
        return fundamentals_adapter.model(key, mod, market, outputs)
    if key in ("PX001", "QH002"):
        import environment_adapter
        if key == "PX001":
            return environment_adapter.coastal(mod, market, outputs)
        return environment_adapter.grid(mod, market, outputs)
    if key in ("NY003", "NZ003"):
        import market_policy_adapter
        if key == "NY003":
            return market_policy_adapter.block_power(mod, market, outputs)
        return market_policy_adapter.bank_reserves(mod, market, outputs)
    if key in ("RE01","JV03"):
        import public_finance_adapter
        if key == "RE01":
            return public_finance_adapter.reit(mod,market,outputs)
        return public_finance_adapter.valuation(mod,market,outputs)
    if key in ("CR04","X4","L1"):
        import remaining_local_adapter
        if key == "CR04":
            return remaining_local_adapter.credit_and_short(mod,market,outputs)
        return remaining_local_adapter.annual_clock(key,mod,market,outputs)
    if key in ("PG003","OS004","QJ001","PP003"):
        import remaining_external_adapter as public
        if key == "PG003":
            return public.dept(mod,market,outputs)
        if key == "OS004":
            return public.housing(mod,market,outputs)
        if key == "QJ001":
            return public.tariffs(mod,market,outputs)
        public.blocked_pp(outputs)
    if key in ("JY01", "JY03"):
        note = {
            "bridge": "既存のFX原本確認結果", "source": "https://www.boj.or.jp/statistics/market/forex/fxdaily/index.htm",
            "needed": "2024-01〜2025-12、日銀のドル円17時中値FM08 FXERD04の初回公表原本と訂正履歴。",
            "existing": str(REPORTS / "fx-source-audit-20261119" / "verification.json"),
            "excluded": "範囲の第1版を照合できないため、2024〜2025の主検証に投入しない"
        }
        save(outputs / "missing-fx-vintage.json", note)
        raise ValueError(note["needed"])
    if key in ("QD002", "QD004"):
        note = {
            "source": "https://www.meti.go.jp/statistics/tyo/tokusabido/",
            "record": "元の特定サービス産業動態統計調査は2024年12月分で終了。",
            "excluded": [f"2025-{month:02d}" for month in range(1, 13)],
            "needed": "2024年月報の初回版と、2025年も銀行・信販・商業系を同一調査・定義で追える公表資料。",
        }
        save(outputs / "unavailable-card-releases.json", note)
        raise ValueError("登録ルールの特定サービス産業動態統計は2024年12月分で終了。2025年の12回は同系列なし")
    raise ValueError(key)


def attribute(material, d, o, folder, s):
    by_key = material["lookup"]
    order_ids = [by_key.get((day, code), by_key.get(day, "")) for day, code in zip(o.day, o.code)]
    o = o.assign(release=order_ids)
    f = o[o.filled.gt(0)]
    assert f.release.ne("").all()
    by_day = f.groupby("day").release.agg(lambda ids: ",".join(sorted(set(ids))))
    d = d.assign(releases=d.day.map(by_day).fillna(""))
    aggregated = f.groupby("release").agg(pnl_yen=("pnl", "sum"), fills=("filled", "count"),
        trade_days=("day", "nunique"), first_trade=("day", "min"), last_trade=("day", "max"))
    evidence = pd.DataFrame(material["events"]).set_index("release_id")
    assert evidence.index.is_unique and aggregated.index.isin(evidence.index).all()
    data = evidence.join(aggregated)
    data[["pnl_yen", "fills", "trade_days"]] = data[["pnl_yen", "fills", "trade_days"]].fillna(0)
    assert abs(data.pnl_yen.sum() - d.pnl.sum()) < 1e-6
    pos = aggregated[aggregated.pnl_yen.gt(0)]
    s["traded_releases"] = len(aggregated)
    s["winning_releases"] = len(pos)
    s["source_coverage"] = material["provenance"]
    s["best_release"] = str(pos.pnl_yen.idxmax()) if len(pos) else None
    s["best_release_yen"] = round(float(pos.pnl_yen.max())) if len(pos) else None
    s["pnl_without_best_yen"] = round(float(d.pnl.sum() - pos.pnl_yen.max())) if len(pos) else None
    data.to_csv(folder / "releases.csv", encoding="utf-8-sig")
    d.to_csv(folder / "daily.csv", index=False)
    o.to_csv(folder / "orders.csv.gz", index=False)
    return d, o
