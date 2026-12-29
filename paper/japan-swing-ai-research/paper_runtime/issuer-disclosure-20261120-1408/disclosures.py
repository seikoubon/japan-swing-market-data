"""Read archived issuer releases and reconstruct the values known at each disclosure."""

from collections import Counter
from datetime import time
from itertools import groupby
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
REPORTS = OUT.parent
DATA = Path.home() / "japan-swing-trading/data"
sys.path.insert(0, str(REPORTS / "hour-2m-20261119-2213"))
import engine

FIN_FIELDS = (
    "Sales", "OP", "NP", "EPS", "CFO", "DivAnn", "DivUnit", "Div2Q", "DivFY",
    "FDivAnn", "FDivUnit", "FDiv2Q", "FDivFY", "FSales", "FOP", "FNP", "FEPS", "FOP2Q",
    "NxFDivAnn", "NxFDivUnit", "NxFDiv2Q", "NxFDivFY", "NxFSales", "NxFOP", "NxFNp",
    "NxFEPS", "NxFOP2Q", "TrShFY", "ShOutFY", "TA", "CashEq", "CFI",
)
KEYS = ("Code", "DiscNo", "DocType", "CurPerType", "CurFYSt", "CurFYEn", "CurPerEn",
        "DiscDate", "DiscTime", "NxtFYSt", "NxtFYEn")
FLAGS = ("MatChgSub", "SigChgInC", "ChgByASRev", "ChgNoASRev", "ChgAcEst", "RetroRst")
DATES = {"CurFYSt", "CurFYEn", "CurPerEn", "DiscDate", "NxtFYSt", "NxtFYEn"}
FORECASTS = {
    "sale": ("FSales", "NxFSales"), "op": ("FOP", "NxFOP"), "np": ("FNP", "NxFNp"),
    "eps": ("FEPS", "NxFEPS"), "half_op": ("FOP2Q", "NxFOP2Q"),
    "dps": ("FDivAnn", "NxFDivAnn"), "dps_unit": ("FDivUnit", "NxFDivUnit"),
    "half_dps": ("FDiv2Q", "NxFDiv2Q"), "year_end_dps": ("FDivFY", "NxFDivFY"),
}
EARNINGS = {"sale", "op", "np", "eps", "half_op"}
DIVIDENDS = set(FORECASTS) - EARNINGS


def raw_value(field):
    key = f"json_extract_string(payload_json, '$.{field}')"
    if field in DATES:
        return f"try_cast({key} as date)"
    if field in FIN_FIELDS:
        return f"try_cast({key} as double)"
    if field == "DiscTime":
        return f"strftime(try_cast(concat('2000-01-01 ', {key}) as timestamp), '%H:%M:%S')"
    if field in FLAGS:
        return f"nullif(lower({key}), '')"
    return key


def partitions(kind):
    return sorted(path for path in (DATA / "clean" / kind).glob("*.parquet")
                  if "2020-01" <= path.stem <= "2023-12")


def load_verified():
    financial = partitions("financials")
    prices = partitions("prices")
    archive = sorted((DATA / "raw/financials").glob("*.json.parquet"))
    fields = KEYS + FIN_FIELDS + FLAGS
    names = ",".join(f'"{column}"' for column in fields)
    select = ",".join(f'{raw_value(column)} as "{column}"' for column in fields)
    with duckdb.connect(config={"threads": 2}) as con:
        clean = con.read_parquet(list(map(str, financial)), union_by_name=True).project(names).df()
        raw = con.execute(f"""
            select distinct {select}
            from read_parquet(?, union_by_name=true)
            where _observed_at < '2026-11-16'
                and {raw_value("DiscDate")} between '2020-01-01' and '2023-12-31'
            """, [list(map(str, archive))]).df()
        versions = con.execute(f"""
            select filename, max(_observed_at) as capture, count(*) as n
            from read_parquet(?, union_by_name=true, filename=true)
            where _observed_at < '2026-11-16'
                and {raw_value("DiscDate")} between '2020-01-01' and '2023-12-31'
            group by filename order by filename
            """, [list(map(str, archive))]).fetchall()
        action_frames = con.read_parquet(list(map(str, prices)), union_by_name=True).filter(
            "AdjFactor is not null and AdjFactor > 0 and AdjFactor <> 1"
        ).project("Code,Date,AdjFactor").df()
    for col in FIN_FIELDS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    for col in FLAGS:
        clean[col] = clean[col].astype("string").str.lower().replace("", pd.NA).astype(object)
        clean[col] = clean[col].where(clean[col].notna(), None)
    clean["DiscTime"] = pd.to_datetime("2000-01-01 " + clean.DiscTime.fillna(""),
                                      errors="coerce", format="%Y-%m-%d %H:%M:%S").dt.strftime("%H:%M:%S")
    ambiguous = raw.duplicated(["Code", "DiscNo"], keep=False)
    unique = raw.loc[~ambiguous & raw.DiscNo.notna() & raw.DiscTime.notna()].copy()
    unique["verified"] = True
    rows = clean.drop_duplicates().merge(unique, how="left", on=list(fields), validate="many_to_one")
    rows["stamp"] = pd.to_datetime(rows.DiscDate.dt.strftime("%Y-%m-%d") + " " + rows.DiscTime, errors="coerce")
    rows["verified"] = rows.verified.eq(True) & rows.stamp.notna()
    rows["kind"] = np.select(
        [rows.DocType.eq("EarnForecastRevision"), rows.DocType.eq("DividendForecastRevision"),
         rows.DocType.str.fullmatch(r"(?:[123]Q|FY)FinancialStatements_Consolidated_JP", na=False),
         rows.DocType.str.contains("FinancialStatements|EarnForecastRevision|DividendForecastRevision", na=False)],
        ["earn", "dividend", "report", "other"], default="")
    rows = rows.loc[rows.kind.ne("")].copy()
    selected = rows.DiscDate.dt.year.isin([2022, 2023])
    source = {
        "scope": "JPX J-Quants financials summaries through 2023-12-31",
        "spec": "https://jpx-jquants.com/ja/spec/fin-summary",
        "first_material": "J-Quants記載のTDnet開示日・時刻・番号。2026-11-16より前の保存済み生データで対象フィールドが一致した版のみ。",
        "limitations": "原本PDFとの全件照合は未実施。同一番号で2026-11-14の取得以前に上書きされた訂正は独立識別できない。PDFのみの開示は網羅しない。",
        "archive_rows": len(raw), "ambiguous_archive_rows": int(ambiguous.sum()),
        "rows_2022_2023": int(selected.sum()), "matched_2022_2023": int((selected & rows.verified).sum()),
        "coverage_by_kind": rows.loc[selected].groupby("kind").verified.agg(["size", "sum"]).to_dict("index"),
        "clean": {p.relative_to(DATA).as_posix(): engine.sha(p) for p in financial + prices},
        "raw": {Path(f).name: {"sha256": engine.sha(f), "capture": t, "count": n} for f, t, n in versions},
    }
    return rows, action_frames, source


def period(first, last):
    if pd.isna(first) or pd.isna(last) or not 345 <= (last - first).days <= 385:
        return None
    return first, last


def safe_value(v):
    return float(v) if pd.notna(v) and np.isfinite(v) else np.nan


def reported_flags(r):
    return any(getattr(r, f) == "true" for f in FLAGS if pd.notna(getattr(r, f)))


def entry_day(stamp, dates):
    """Use the first open after the prior session's close, before the chosen 08:30 cutoff."""
    date = stamp.date().isoformat()
    pos = int(dates.searchsorted(date))
    if pos == len(dates):
        return None
    if dates[pos] != date:
        return str(dates[pos])
    if stamp.time() < time(8, 30):
        return str(dates[pos])
    if stamp.time() >= time(15) and pos + 1 < len(dates):
        return str(dates[pos + 1])
    return None


def candidates(rows, dates):
    records = []
    for code, filings in rows.groupby("Code", sort=False):
        forecast = {}
        op_history = {}
        op_ever = set()
        actual = {}
        annual_begin = {}
        unknown = filings.loc[filings.stamp.isna(), "DiscDate"].dropna().sort_values().to_numpy(dtype="datetime64[D]")
        ordered = filings.loc[filings.stamp.notna()].sort_values("stamp", kind="stable")
        for stamp, same_time in groupby(ordered.itertuples(index=False), key=lambda row: row.stamp):
            bunch = list(same_time)
            unknown_pos = unknown.searchsorted(np.datetime64(stamp.date()))
            disputed_time = unknown_pos < len(unknown) and unknown[unknown_pos] == np.datetime64(stamp.date())
            updates = {}
            firsts = {}
            by_kind = Counter(r.kind for r in bunch)
            for r in bunch:
                fiscal = period(r.CurFYSt, r.CurFYEn)
                if fiscal is None:
                    continue
                valid = bool(r.verified) and not disputed_time and by_kind[r.kind] == 1
                if r.kind == "report":
                    valid &= (pd.notna(r.CurPerEn) and pd.notna(r.CurPerType)
                              and r.CurPerType in {"FY", "1Q", "2Q", "3Q"}
                              and stamp.normalize() >= r.CurPerEn)
                old = forecast.get(fiscal, {})
                if old and unknown_pos and np.datetime64(old.get("clock", stamp).date()) <= unknown[unknown_pos - 1]:
                    old = {}
                    op_history.pop(fiscal, None)
                previous_op = op_history.get(fiscal, [])
                tag = fiscal, r.CurPerType if pd.notna(r.CurPerType) else ""
                initial = r.kind == "report" and tag not in actual
                following = period(r.NxtFYSt, r.NxtFYEn)
                adjacent = following is not None and (following[0] - fiscal[1]).days == 1
                bad_comparison = reported_flags(r)
                if valid and r.kind != "other" and (r.kind != "report" or initial):
                    previous_year = [(p, a) for (p, t), a in actual.items() if t == "FY" and p[1] < fiscal[0]]
                    previous_year.sort(reverse=True)
                    previous = previous_year[0] if previous_year and (fiscal[0] - previous_year[0][0][1]).days == 1 else None
                    two_back = previous_year[1] if previous and len(previous_year) > 1 and (previous[0][0] - previous_year[1][0][1]).days == 1 else None
                    q_prev = {"2Q": "1Q", "3Q": "2Q"}.get(r.CurPerType)
                    same_period_last = actual.get((previous[0], r.CurPerType)) if previous else None
                    previous_period_last = actual.get((previous[0], q_prev)) if previous else None
                    previous_period_this = actual.get((fiscal, q_prev)) if q_prev else None
                    at_fy_start = annual_begin.get(fiscal)
                    record = {f: getattr(r, f) for f in KEYS + FIN_FIELDS}
                    record.update(code=str(code), stamp=stamp, kind=r.kind, fiscal_end=fiscal[1], initial=initial,
                                  adjacent_next=adjacent, contaminated=bad_comparison,
                                  same_clock_docs=len(bunch), currency_parent=old.get("clock"),
                                  op_older=previous_op[-2][0] if len(previous_op) > 1 else np.nan,
                                  op_older_doc=previous_op[-2][1] if len(previous_op) > 1 else "",
                                  old_op_doc=old.get("op_doc"), old_dps_doc=old.get("dps_doc"),
                                  old_half_op_doc=old.get("half_op_doc"), old_op_stamp=old.get("op_stamp"),
                                  old_dps_stamp=old.get("dps_stamp"), old_half_op_stamp=old.get("half_op_stamp"),
                                  old_dps_start=old.get("dps_start"),
                                  had_explicit_op=fiscal in op_ever,
                                  first_target_doc=str(at_fy_start.DiscNo) if at_fy_start else "",
                                  first_target_OP=at_fy_start.NxFOP if at_fy_start else np.nan,
                                  first_target_sales=at_fy_start.NxFSales if at_fy_start else np.nan,
                                  first_target_EPS=at_fy_start.NxFEPS if at_fy_start else np.nan,
                                  first_target_OP2Q=at_fy_start.NxFOP2Q if at_fy_start else np.nan,
                                  first_target_actual_OP=at_fy_start.OP if at_fy_start else np.nan,
                                  quarter_ytd_prev_OP=same_period_last.OP if same_period_last else np.nan,
                                  quarter_ytd_prev_previous_OP=previous_period_last.OP if previous_period_last else np.nan,
                                  quarter_ytd_this_previous_OP=previous_period_this.OP if previous_period_this else np.nan,
                                  prev_year_transition_flag=reported_flags(previous[1]) if previous and previous[1] else True)
                    record.update({f"old_{k}": old.get(k, np.nan) for k in FORECASTS})
                    for label, prior in (("prev", previous), ("prev2", two_back)):
                        p = prior[1] if prior else None
                        for f in ("Sales", "OP", "NP", "CFO", "CFI", "EPS", "DivAnn", "DivUnit", "TrShFY", "ShOutFY"):
                            record[f"{label}_{f}"] = getattr(p, f) if p is not None else np.nan
                        record[f"{label}_stamp"] = p.stamp if p is not None else None
                        record[f"{label}_doc"] = str(p.DiscNo) if p is not None else ""
                    records.append(record)
                if initial:
                    # The actual is known from that filing even if its comparison against the year
                    # before was flagged. A rule spanning that boundary checks the flag separately.
                    firsts[tag] = r if valid else None
                    if r.CurPerType == "FY" and adjacent:
                        annual_begin.setdefault(following, r if valid else None)

                changes = []
                if r.kind == "report":
                    if r.CurPerType == "FY" and adjacent:
                        changes.append((following, set(FORECASTS), 1))
                    elif r.CurPerType in ("1Q", "2Q", "3Q"):
                        changes.append((fiscal, set(FORECASTS), 0))
                elif r.kind == "earn":
                    changes.append((fiscal, EARNINGS | {k for k in DIVIDENDS if pd.notna(getattr(r, FORECASTS[k][0]))}, 0))
                elif r.kind == "dividend":
                    changes.append((fiscal, DIVIDENDS, 0))
                elif r.kind == "other":
                    # Prevent a known but out-of-scope statement from leaving a stale comparable forecast.
                    if "REIT" not in r.DocType:
                        target = following if r.CurPerType == "FY" and adjacent else fiscal
                        for field in FORECASTS:
                            updates.setdefault(target, {}).setdefault(field, []).append((np.nan, "", False))
                for target, changed, prefix in changes:
                    slot = updates.setdefault(target, {})
                    for field in changed:
                        value = safe_value(getattr(r, FORECASTS[field][prefix])) if valid else np.nan
                        slot.setdefault(field, []).append((value, str(r.DiscNo), valid))
            actual.update(firsts)
            for fiscal, fields in updates.items():
                state = forecast.setdefault(fiscal, {})
                state["clock"] = stamp
                for field, versions in fields.items():
                    available = [(value, number) for value, number, _ in versions if pd.notna(value)]
                    distinct = {value for value, _ in available}
                    value, number = available[0] if len(distinct) == 1 and all(x[2] for x in versions) else (np.nan, "")
                    state[field] = value
                    if field in {"op", "dps", "half_op"}:
                        if field == "dps" and (pd.isna(value) or value != state.get("last_dps", np.nan)):
                            state["dps_start"] = stamp
                        if field == "dps":
                            state["last_dps"] = value
                        state[f"{field}_doc"] = number
                        state[f"{field}_stamp"] = stamp
                    if field == "op":
                        history = op_history.setdefault(fiscal, [])
                        if not pd.notna(value):
                            history.clear()
                        elif not history or history[-1][0] != value:
                            history.append((value, number))
                            op_ever.add(fiscal)
    feature = pd.DataFrame(records)
    feature["entry"] = [entry_day(date, dates) for date in feature.stamp]
    windows = rows.loc[rows.stamp.notna(), ["Code", "stamp", "kind", "verified"]].copy()
    windows["entry"] = [entry_day(date, dates) for date in windows.stamp]
    windows = windows.dropna(subset=["entry"])
    group = windows.groupby(["entry", "Code"])
    last = group.stamp.max().rename("window_last_stamp")
    earnings = windows.kind.ne("dividend").groupby([windows.entry, windows.Code]).sum().rename("window_earn_count")
    unsafe = (~windows.verified).groupby([windows.entry, windows.Code]).sum().rename("window_unverified")
    unknown = rows.loc[rows.stamp.isna(), ["Code", "DiscDate"]].dropna().drop_duplicates()
    feature = feature.dropna(subset=["entry"]).merge(
        pd.concat([last, earnings, unsafe], axis=1).reset_index(), left_on=["entry", "code"],
        right_on=["entry", "Code"], how="left", suffixes=("", "_window"), validate="many_to_one")
    if len(unknown):
        unknown["date"] = unknown.DiscDate.dt.strftime("%Y-%m-%d")
        keys = set(zip(unknown.Code, unknown.date))
        previous = dict(zip(dates[1:], dates[:-1]))
        feature = feature.loc[[
            (code, date) not in keys and (code, previous[date]) not in keys
            for code, date in zip(feature.code, feature.entry)]]
    feature["on_last_stamp"] = feature.stamp.eq(feature.window_last_stamp)
    return feature.loc[feature.entry.ge("2022-01-04")].copy()


def prepare(dates):
    cache = OUT / "verified-features-v2.parquet"
    actions = OUT / "share-actions-through-2023.parquet"
    source_path = OUT / "source-audit-v2.json"
    if cache.is_file() and actions.is_file() and source_path.is_file():
        with duckdb.connect(config={"threads": 2}) as con:
            frame = con.read_parquet(str(cache)).df()
            # DuckDB distinguishes the original metadata Code from the derived lower-case code.
            if "code_1" in frame:
                assert frame.Code.astype(str).eq(frame.code_1.astype(str)).all()
                frame = frame.rename(columns={"code_1": "code"})
            return frame, con.read_parquet(str(actions)).df()
    rows, split, source = load_verified()
    frame = candidates(rows, dates)
    with duckdb.connect(config={"threads": 2}) as con:
        con.from_df(frame).write_parquet(str(cache))
        if not actions.is_file():
            con.from_df(split).write_parquet(str(actions))
    source["feature_rows_in_eligible_release_windows"] = len(frame)
    engine.save(source_path, source)
    return frame, split
