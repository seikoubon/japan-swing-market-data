"""Reopen archived earnings and EDINET inputs at the historical decision cutoff."""
from pathlib import Path
import re

import duckdb
import numpy as np
import pandas as pd

from material_adapter import partitions, event_data
from runner import DATA, REPORTS, engine, read, save

FINANCIAL_SPEC = "https://jpx-jquants.com/ja/spec/fin-summary"
PAYOUT_PERIODS = {
    "JG11": (["FY"], ["AvgSh","ShOutFY","TrShFY","NP","EPS"], 25),
    "JG13": (["FY"], ["AvgSh","ShOutFY","TrShFY","NP","EPS","NxFNp","NxFEPS"], 25),
    "F2": (["FY"], ["NxFOP2Q","NxFOP"],15),
    "E1": (["FY"], ["ShEq","NP","DivTotalAnn"],15),
    "NM001": (["FY"], ["Sales","TA","CFO","CFI"],20),
    "JG04": (["2Q","3Q"], ["Sales","OP","FSales","FOP"],10),
    "CA02": (["1Q","2Q","3Q","FY"], ["Sales"],10),
    "JC12": (["2Q","FY"], ["Sales","OP","CFO","TA"],25),
}


def first_annual_input(mod, outputs):
    paths, hashes = partitions("financials", "2020-01", "2025-12")
    metadata = "Code,DiscDate,DiscTime,DiscNo,DocType,CurFYSt,CurFYEn,CurPerType,CurPerEn"
    saved = {}

    def original(kind, cols):
        assert kind == "financials"
        requested = cols.split(",")
        selected = list(dict.fromkeys(requested + metadata.split(",")))
        with duckdb.connect(config={"threads": 2}) as db:
            prices = db.read_parquet([str(p) for p in paths], union_by_name=True)
            frame = prices.project(",".join(selected)).df()
        frame = frame[frame.DiscDate.dt.strftime("%Y-%m-%d").le("2025-12-30")].drop_duplicates()
        frame = frame[frame.DocType.str.endswith("FinancialStatements_Consolidated_JP", na=False)].copy()
        fields = ["Code", "CurFYSt", "CurPerType"]
        ordered = frame.sort_values(["DiscDate", "DiscTime", "DiscNo"], na_position="first")
        first = ordered.drop_duplicates(fields).copy()
        duplicate_id = ordered[ordered.duplicated("DiscNo", keep=False)].DiscNo.dropna()
        duplicates = ordered[ordered.duplicated(fields + ["DiscDate","DiscTime"], keep=False)]
        stamps = pd.MultiIndex.from_frame(duplicates[fields + ["DiscDate","DiscTime"]])
        ambiguous = pd.MultiIndex.from_frame(first[fields + ["DiscDate","DiscTime"]]).isin(stamps)
        no_clock = first.DiscTime.isna() | ~first.DiscTime.astype(str).str.match(r"^(?:[01]\d|2[0-3]):[0-5]\d")
        no_stamp = first.DiscNo.isna() | no_clock
        first["exclusion"] = np.select(
            [first.DiscNo.isin(duplicate_id), ambiguous, no_stamp, first.DiscDate.lt(first.CurPerEn)],
            ["同一開示IDで値に相違", "初回が同時刻の複数資料", "開示IDまたは時刻がない", "会計期間終了前の開示日"], default="")
        scoped, needed, _ = PAYOUT_PERIODS[saved["key"]]
        missing = first[needed].apply(pd.to_numeric, errors="coerce").isna().any(axis=1)
        # Keep first reports with empty optional fields for sequencing, with the frozen score naturally missing.
        first.loc[first.exclusion.eq("") & first.CurPerType.isin(scoped) & missing, "exclusion"] = "対象項目なし"
        saved["first"] = first
        unavailable = first.exclusion.ne("") & first.exclusion.ne("対象項目なし")
        bad = pd.MultiIndex.from_frame(first.loc[unavailable, fields])
        allowed = ~pd.MultiIndex.from_frame(frame[fields]).isin(bad)
        return frame.loc[allowed, requested].copy()

    mod.read = original
    save(outputs / "financial-first-partitions.json", hashes)
    return saved


def earning_period(key, mod, market, outputs):
    cache = first_annual_input(mod, outputs)
    cache["key"] = key
    prepared = mod.prepare(market)
    f = cache["first"]
    scoped, _, age = PAYOUT_PERIODS[key]
    available = f[f.exclusion.eq("") & f.CurPerType.isin(scoped)].copy()
    if key == "JC12":
        return cadence(mod,market,outputs,prepared,f,available)
    by_event = {}
    example_records = []
    for day, values in prepared[key].by.items():
        same = available[available.DiscDate.eq(pd.Timestamp(day)) & available.Code.isin(values.index)]
        counts = same.Code.value_counts()
        for r in same.itertuples(index=False):
            if counts[r.Code] != 1:
                continue
            event_id = str(r.DiscNo)
            by_event[(day,str(r.Code))] = event_id
            example_records.append({"release_id": event_id, "publication": day, "publication_time": str(r.DiscTime),
                                  "issuer_code": str(r.Code), "eligible": True, "score": float(values.loc[r.Code])})
    assert len(example_records) == len({r["release_id"] for r in example_records})
    feed = prepared[key]
    dates = sorted(feed.by)
    lookup = {}
    signal_exclusions = set()

    def signal(day):
        scores = mod.signals(day,prepared)[key]
        if not (scores > 0).any():
            return scores
        universe = dict(zip(day.codes, range(len(day.codes))))
        usable = {}
        for stamp in reversed(dates):
            if stamp > day.dates[-2]:
                continue
            if stamp <= day.dates[-2-age]:
                break
            for code in feed.by[stamp].index:
                usable.setdefault(code, stamp)
        for code in day.codes[scores > 0]:
            stamp = usable[code]
            event = by_event.get((stamp,code))
            if event:
                lookup[(day.entry,code)] = event
            else:
                scores[universe[code]] = np.nan
                signal_exclusions.add((stamp,str(code)))
        return scores

    scope = f[f.CurPerType.isin(scoped) & f.DiscDate.ge(pd.Timestamp("2024-01-01"))].copy()
    scope[["Code","DiscDate","DiscTime","DiscNo","CurFYEn","exclusion"]].to_csv(outputs / "financial-first-eligibility.csv", index=False,encoding="utf-8-sig")
    counts = scope.exclusion.value_counts().to_dict()
    usable = int(counts.get("", 0))
    report = {"coverage_pct": 100 * usable / len(scope), "verified": usable, "expected": len(scope),
              "exclusions": {k: int(v) for k,v in counts.items() if k}, "source_url": FINANCIAL_SPEC,
              "date_source": "J-Quants保存版の開示番号付き初回決算原データ。対象原本の同時刻・欠損・会計期間不整合を排除。公表後営業日ラグは登録時に従う。",
              "caveat": "全PDFとの独立照合は未実施。除外件数には開示が存在しても登録ルールの値がなかった報告を含む。"}
    save(outputs / "financial-first-docs.json", report)
    return signal, event_data(example_records, lookup, report)


def cadence(mod,market,outputs,prepared,first,available):
    dates,book=prepared
    lookup={}
    keys={}
    excluded={}
    events=[]
    for row in available.sort_values(["DiscDate","DiscTime","DiscNo"]).itertuples():
        stamp=row.DiscDate.date().isoformat()
        when=dates.searchsorted(stamp,side="right")+1
        ident=str(row.DiscNo)
        keys[(str(row.Code),int(when))]=ident
        events.append({"release_id":ident,"publication":stamp,"publication_time":str(row.DiscTime),
                       "issuer_code":str(row.Code),"eligible":True})
    for row in first[first.exclusion.ne("") & first.exclusion.ne("対象項目なし")].itertuples():
        when=int(dates.searchsorted(row.DiscDate.date().isoformat(),side="right")+1)
        excluded.setdefault(str(row.Code),[]).append(when)
    def signal(day):
        raw=mod.signals(day,prepared)["JC12"]
        i=dates.searchsorted(day.entry)
        for j in np.flatnonzero(raw>0):
            code=day.codes[j]
            states,_=book[code]
            bound=states[states.searchsorted(i,side="right")-1]
            ident=keys.get((code,int(bound)))
            if ident and not any(bound<=t<=i for t in excluded.get(code,())):
                lookup[(day.entry,code)]=ident
            else:
                raw[j]=np.nan
        return raw
    scoped=first[first.CurPerType.isin(["2Q","FY"]) & first.DiscDate.ge(pd.Timestamp("2024-01-01"))]
    counts=scoped.exclusion.value_counts().to_dict()
    expected=len(scoped)
    checked=int(counts.get("",0))
    doc={"verified":checked,"expected":expected,"coverage_pct":100*checked/expected,
         "date_source":"TDnet原開示ID・掲載日時付きJ-Quants保存版を使用。新しい決算で前の状態を終了する。",
         "source_url":FINANCIAL_SPEC,"exclusions":{k:int(v) for k,v in counts.items() if k}}
    save(outputs/"cash-cadence-first.json",doc)
    scoped[["Code","DiscDate","DiscTime","DiscNo","exclusion"]].to_csv(outputs/"financial-first-eligibility.csv",index=False,encoding="utf-8-sig")
    return signal,event_data(events,lookup,doc)


def verified_queria(market, outputs):
    import holdout_financial as original
    original.OUT = outputs
    sessions = market.sessions.copy()
    market.sessions = list(range(sessions[0] - 45, sessions[-1] + 1))
    try:
        book, proof = original.queria_panel(market, "QC4")
    finally:
        market.sessions = sessions
    frames = [v.assign(entry=k,code=v.index) for k,v in book.items()]
    frame = pd.concat(frames, ignore_index=True)
    duration = (frame.period_end - frame.period_start).dt.days.between(345,380)
    frame = frame[duration & frame.operating_cash_flow.notna() & frame.doc_id.notna()].copy()
    frame["doc"] = frame.doc_id
    verified = frame.doc.nunique()
    coverage = {
        "coverage_pct": 100 * proof["usable_stock_days"] / proof["eligible_stock_days"],
        "expected": int(proof["eligible_stock_days"]), "verified": int(proof["usable_stock_days"]),
        "coverage_unit": "対象銘柄日（参照年次の提出日時と訂正を照合）",
        "distinct_original_docs": int(verified),
        "date_source": "EDINETの原提出書類番号・提出日時・証券コード・期末を固定Queria保存版で照合。判定日の翌日00:00までに公表済みの原本を使用。訂正が出た原本は確認不能期間を欠損扱い。",
        "detail": proof,
    }
    docs = frame.drop_duplicates("doc")
    events = [{"release_id": str(r.doc), "publication": r.submitted.strftime("%Y-%m-%d"),
               "publication_time": r.submitted.isoformat(), "issuer_code": str(r.code), "eligible": True} for r in docs.itertuples()]
    evidence = {k:g.set_index("code").doc for k,g in frame.groupby("entry")}
    return frame, coverage, events, evidence


def annual_assets(key, mod, market, outputs):
    frame, verified, events, doc_book = verified_queria(market, outputs)
    import holdout_financial as source
    snapshot = source.SNAP / "business_results.parquet"

    def load_facts(fields):
        with duckdb.connect(config={"threads": 2}) as con:
            facts = con.read_parquet(str(snapshot)).filter(
                "filing_submitted_at < '2026-01-01' and filing_type='120' and year_offset between -4 and 0"
            ).project(",".join(["doc_id","year_offset","fiscal_year"] + fields)).df()
        assert not facts.duplicated(["doc_id","year_offset"]).any()
        return facts

    if key == "BF02":
        facts = load_facts(mod.FIELDS)
        mod.load = lambda ignored: (frame[["entry","code","doc"]], facts)
        model = mod.setup()
        mod.matching.panels = engine.panels
        match = mod.matching.Matched(market, lambda day: mod.feature(day, model, key))
        scorer = match.predict
    elif key == "DN05":
        facts = load_facts(["ordinary_income"])
        profits = facts.pivot(index="doc_id",columns="year_offset",values="ordinary_income").reindex(columns=[-4,-3,-2,-1,0])
        record = profits[0].eq(profits.max(axis=1)).where(profits.gt(0).all(axis=1))
        groups = mod.group(frame[["entry","code","doc"]].assign(record=frame.doc.map(record)))
        scorer = lambda day: mod.predict(day,(groups,None,None),key)
    elif key in ("VM01","VM02"):
        def load_for_claim(fields):
            facts=load_facts(fields)
            current=facts[facts.year_offset.eq(0)].set_index("doc_id")
            merged=frame.drop(columns=fields,errors="ignore").join(current[fields],on="doc")
            for name in ("previous_operating_cash_flow","previous_net_sales"):
                merged[name]=np.nan
            return merged,facts
        mod.load=load_for_claim
        prepared=mod.prepare(market)
        scorer=lambda day:mod.signals(day,prepared)[key]
    else:
        # QV3 only uses CF and the preceding volume/return. Use the identical frozen expression.
        books = {k: f.set_index("code") for k,f in frame.groupby("entry")}
        def scorer(day):
            f = books[day.entry].reindex(day.codes)
            cf = f.operating_cash_flow.to_numpy()
            invest = f.investing_cash_flow.to_numpy()
            need = (cf + invest) / day.va[-20:].mean(0)
            relative = day.neutral(day.i[-1])
            return np.where((cf * invest > 0) & (abs(need) >= 10) & (need * relative < 0), need, np.nan)

    lookup = {}
    def signal(day):
        if day.entry not in doc_book:
            return np.full(len(day.ids),np.nan)
        scores = scorer(day)
        chosen = day.codes[scores > 0]
        for code, doc in doc_book[day.entry].reindex(chosen).items():
            if pd.isna(doc):
                raise ValueError(f"{key} {day.entry} {code} no verified EDINET original")
            lookup[(day.entry, code)] = str(doc)
        return scores

    save(outputs / "queria-original-evidence.json", verified)
    return signal, event_data(events, lookup, verified)


def model(key, mod, market, outputs):
    if key in PAYOUT_PERIODS:
        return earning_period(key, mod, market, outputs)
    return annual_assets(key, mod, market, outputs)
