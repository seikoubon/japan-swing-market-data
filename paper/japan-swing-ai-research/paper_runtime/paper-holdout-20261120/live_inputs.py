"""Load only the observations needed for the next paper session."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from html import unescape
import importlib
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unicodedata
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REPORTS = ROOT / "paper_runtime"
EARLY = REPORTS / "holdout-open-close-20261120"
STUDY = REPORTS / "holdout-90min-20261120-1145"
CACHE = HERE / "source-cache"
DESK = HERE.parent / "paper-2m-h206-r076-20261119"
sys.path[:0] = [str(EARLY), str(STUDY), str(DESK), str(EARLY / "dependencies")]

from core import DATA, read, save, sha
from holdout_market import labels
import replay
from sessions import extended

JST = timezone(timedelta(hours=9))
engine = replay.engine
JPX = "https://www.jpx.co.jp/markets/statistics-equities/price/t13vrt000000c99j-att/st_202511.pdf"
TEPCO = "https://www4.tepco.co.jp/forecast/html/images/AREA_{}.zip"
BOJ = "https://www.boj.or.jp/statistics/boj/fm/juq/"
STRATEGIES = ("NY003", "NZ003", "QH002", "JG04")
MARKET_CODES = ("0111","0112","0113","0101","0102","0104","0106","0107")


class WaitForData(ValueError):
    pass


def fetched(url, path, refresh=False):
    if path.is_file() and path.stat().st_size and not refresh:
        return
    try:
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as response:
            body = response.read()
    except (URLError, TimeoutError, OSError) as exc:
        raise WaitForData(f"公式資料を取得できません {url} ({exc})") from exc
    if not body.strip():
        raise WaitForData(f"公式資料の応答が空でした {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".download")
    temp.write_bytes(body)
    temp.replace(path)


def batch_module(key):
    folder = STUDY / "candidates" / key
    spec = read(folder / "frozen-input.json")["registered"]
    archive = REPORTS / spec["archive"]
    sys.path.insert(0, str(archive))
    mod = importlib.import_module(spec["module"])
    assert sha(Path(mod.__file__)) == spec["source_sha256"]
    assert spec["slots"] == 5
    return mod, spec


def query(kind, start, end, columns, pins):
    date_col = "DiscDate" if kind == "financials" else "Date"
    paths = [DATA / "clean" / kind / (month + ".parquet")
             for month in pd.period_range(start[:7], end[:7], freq="M").astype(str)]
    for p in paths:
        relative = p.relative_to(DATA).as_posix()
        published = pins.get(relative)
        if not p.is_file() or not published or sha(p) != published:
            raise WaitForData(f"R2のマニフェストと一致する {relative} が必要です")
    with duckdb.connect(config={"threads": 2}) as db:
        return db.read_parquet([str(p) for p in paths], union_by_name=True).filter(
            f"{date_col} BETWEEN '{start}' AND '{end}'").project(columns).df()


def receipt_ranges(state, kind):
    span = [(r["start"], r["end"]) for r in state["bulk"].values()
            if r["dataset"] == kind and r.get("start") and r.get("end")]
    span.extend((r["params"]["date"], r["params"]["date"]) for r in state["requests"].values()
                if r["dataset"] == kind and "count" in r and r.get("params", {}).get("date"))
    return span


def covered(state, kind, days):
    spans = receipt_ranges(state, kind)
    missing = [day for day in days if not any(lo <= day <= hi for lo, hi in spans)]
    if missing:
        raise WaitForData(f"{kind}の取得記録なし {', '.join(missing[:5])}")


def jpx_sectors(decision_year):
    if decision_year <= 2025:
        prior = labels()
        return prior[prior.use_year.eq(decision_year)].set_index("code").sector
    saved = CACHE / f"sectors-{decision_year}.json"
    pin=YEAR_SOURCE.get(decision_year)
    if pin is None or not saved.is_file() or sha(saved)!=pin[0]:
        raise WaitForData(f"{decision_year}年の業種対応表が未確認")
    cached=read(saved)
    if cached["pdf_sha256"]!=pin[1] or len(cached["rows"])!=pin[2]:
        raise WaitForData("JPX業種対応表の原本不一致")
    return pd.Series(cached["rows"],dtype=str)


YEAR_SOURCE={2026: (Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[0], Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[1], int(Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[4])), 2027: (Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[2], Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[3], int(Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[5]))}


def sector_source_hash(year):
    if year not in YEAR_SOURCE:
        raise WaitForData("対象年のJPX原本確認待ち")
    jpx_sectors(year)
    return YEAR_SOURCE[year][1]


def axis(context, kind, start, end, columns):
    return query(kind, start, end, columns, context.pins)


def inputs_for(entry, schedule=None):
    manifest = DATA / ".remote.json"
    stamp = sha(manifest)
    pins = read(manifest)["files"]
    state = read(DATA / "state.json")
    start = (pd.Timestamp(entry) - pd.DateOffset(months=14)).strftime("%Y-%m-01")
    observed_to = min(entry, state.get("planned_scope", {}).get("end", ""))
    days = query("calendar", start, observed_to, "Date,HolDiv", pins)
    actual = days.loc[days.HolDiv.astype(str).isin(["1", "2"]), "Date"].dt.strftime("%Y-%m-%d").sort_values().tolist()
    calendar = extended(actual)
    if schedule is not None and entry not in calendar:
        calendar.extend(day for day in schedule if calendar[-1] < day <= entry)
    if entry not in calendar:
        raise WaitForData(f"{entry} は既知の東証営業日ではありません")
    i = calendar.index(entry)
    return SimpleNamespace(pins=pins, state=state, manifest_sha=stamp, calendar=calendar[:i+1],
                           decision=calendar[i-1], entry=entry, observed_to=observed_to)


def market_for(context):
    decision = context.decision
    if context.observed_to < decision:
        raise WaitForData(f"前営業日 {decision} のR2市場データ待ち（取込は {context.observed_to} まで）")
    hist_days = context.calendar[-61:-1]
    decision_year = int(decision[:4])
    anchor = next(d for d in reversed(context.calendar) if d < f"{decision_year-1}-12-01")
    universe = jpx_sectors(decision_year)
    master_days = [d for d in context.calendar if anchor <= d <= decision]
    covered(context.state, "master", master_days)
    covered(context.state, "prices", hist_days)
    master = axis(context, "master", anchor, decision, "Date,Code,CoName,Mkt,ProdCat")
    master["day"] = master.Date.dt.strftime("%Y-%m-%d")
    if master.duplicated(["day", "Code"]).any() or set(master.day) != set(master_days):
        raise WaitForData("銘柄一覧の日次行が不足または重複しています")
    names = master.loc[master.day.eq(decision)].set_index("Code").CoName.to_dict()
    ordinary = master.Mkt.isin(MARKET_CODES) & master.ProdCat.eq("011")
    continuity = master.loc[ordinary & master.Code.isin(universe.index)].groupby("Code").day.nunique()
    codes = np.array(sorted(continuity[continuity.eq(len(master_days))].index))
    if len(codes) < 1000:
        raise WaitForData("前年11月末からの普通株の継続上場を確認できません")
    bars = axis(context, "prices", hist_days[0], decision, "Date,Code,O,H,L,C,Vo,Va,AdjFactor,ExRT")
    bars["day"] = bars.Date.dt.strftime("%Y-%m-%d")
    latest_codes = set(bars.loc[bars.day.eq(decision), "Code"])
    if bars.duplicated(["day", "Code"]).any() or set(names) - latest_codes:
        raise WaitForData(f"前営業日 {decision} の日足が欠落または重複しています")
    matrix = bars[bars.Code.isin(codes)].set_index(["day", "Code"]).reindex(
        pd.MultiIndex.from_product([hist_days, codes], names=["day", "Code"]))
    def values(key):
        return pd.to_numeric(matrix[key], errors="coerce").to_numpy(float).reshape(len(hist_days), len(codes))
    b = {"o": values("O"), "c": values("C"), "v": values("Vo"), "f": values("AdjFactor")}
    x = {"h": values("H"), "l": values("L"), "va": values("Va")}
    valid = ((b["o"] > 0) & (b["c"] > 0) & (b["v"] > 0) & (b["f"] > 0)
             & (x["l"] > 0) & (x["h"] >= x["l"]) &
             ~matrix.ExRT.eq("3").fillna(False).to_numpy().reshape(len(hist_days), len(codes)))
    liq = np.median(x["va"][-20:], axis=0)
    keep = valid.all(axis=0) & (liq >= 1e8) & (b["c"][-1] * 100 <= 500_000)
    eligible = np.zeros_like(valid)
    eligible[-1] = keep
    market = SimpleNamespace(codes=codes, dates=np.array(hist_days + [context.entry]), b=b, x=x,
                             eligible=eligible, liq=np.broadcast_to(liq, valid.shape),
                             names=names, sectors={decision_year: universe.reindex(codes).to_numpy()})
    with np.errstate(divide="ignore", invalid="ignore"):
        day = engine.Day(market, len(hist_days), market.sectors)
    return day, market


def grid_score(day, context, refresh):
    mod, _ = batch_module("QH002")
    target = (pd.Timestamp(context.entry) - pd.Timedelta(days=2)).date().isoformat()
    date_key = target.replace("-", "")
    filename = f"AREA_{date_key[:6]}.zip"
    path = CACHE / filename
    url = TEPCO.format(date_key[:6])
    historical = STUDY/"sources"/"grid"/f"area-{target[:7]}.zip"
    if target < "2026" and historical.is_file() and not refresh:
        path = historical
    else:
        fetched(url, path, refresh=refresh)
    parts = {}
    try:
        with ZipFile(path) as archive:
            for kind in mod.SOURCE_KIND:
                members = [m for m in archive.infolist() if Path(m.filename).name == f"AREA_{kind}_{date_key}.csv"]
                if len(members) != 1:
                    raise WaitForData(f"東京電力の {target} {kind} が未配信または複数版")
                member = members[0]
                parts[kind] = mod.file_read(archive.read(member), date_key, kind, member)
    except (AssertionError, ValueError, UnicodeError, OSError) as exc:
        raise WaitForData(f"東京電力の {target} の3ファイルを公表日時付きで照合できません ({exc})") from exc
    published = max(v[1] for v in parts.values()).replace(tzinfo=JST)
    if published >= datetime.fromisoformat(context.entry + "T09:00:00+09:00") or published > datetime.now(JST):
        raise WaitForData(f"東京電力の {target} の最終版は発注時刻までに未公表")
    values = np.array([mod.effect(parts)])
    scores = mod.signals(day, (np.array([target]), values))["QH002"]
    return scores, {"target": target, "source": url, "sha256": sha(path), "score": float(values[0, 1]),
                    "publications_jst": {k: v[1].replace(tzinfo=JST).isoformat() for k, v in parts.items()}}


def bank_publications(context, refresh):
    index_path = CACHE / "boj-jd-2026.html"
    if not context.entry.startswith("2026-"):
        raise WaitForData("対象年の日銀確報目録を指定してください")
    url = BOJ + "d_release/jd/2026/index.htm"
    fetched(url, index_path, refresh=refresh)
    index = index_path.read_text(encoding="utf-8")
    published = {}
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", index, flags=re.I | re.S):
        file = re.search(r'href="(/statistics/boj/fm/juq/d_release/jd/2026/jd(2026\d{4})\.xlsx)"', tr)
        column = re.search(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日",
                           unescape(re.sub("<[^>]*>", "", tr.split("</td>", 1)[0])))
        if file and column:
            observed = pd.Timestamp(datetime.strptime(file[2], "%Y%m%d")).date().isoformat()
            released = datetime(*map(int, column.groups()), 10, tzinfo=JST)
            published[observed] = ("https://www.boj.or.jp" + file[1], released)
    return published, url


def bank_score(day, context, refresh):
    mod, _ = batch_module("NZ003")
    from openpyxl import load_workbook
    published, url = bank_publications(context, refresh)
    observations = context.calendar[-66:-2]
    decision_end = datetime.fromisoformat(context.decision + "T23:59:59+09:00")
    def first_value(observed):
        location = published.get(observed)
        if not location or location[1] > min(decision_end, datetime.now(JST)):
            return None
        source, release = location
        path = CACHE / "boj" / f"{observed}.xlsx"
        try:
            fetched(source, path)
            book = load_workbook(path, read_only=True, data_only=True)
            try:
                ws = book.active
                ws.reset_dimensions()
                rows = list(ws.values)
            finally:
                book.close()
        except (OSError, WaitForData) as exc:
            return {"missing": str(exc)}
        fields = {key: float(row[7]) for row in rows for label, key in mod.LABELS.items()
                  if label in row and len(row)>7 and isinstance(row[7], (int, float))}
        if len(fields) != len(mod.LABELS) or any("訂正" in str(v) or "修正" in str(v) for row in rows for v in row):
            return {"missing": "確報の欄不足または訂正表示", "source": source}
        return {**fields, "source": source, "publication_jst": release.isoformat(), "sha256": sha(path)}
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = dict(zip(observations, pool.map(first_value, observations)))
    table = pd.DataFrame.from_dict({key: val or {} for key, val in records.items()}, orient="index")
    table = table.reindex(index=observations, columns=["eligible", "other"])
    p = table.eligible.pct_change(3, fill_method=None)
    b = table.other.pct_change(3, fill_method=None)
    magnitude = np.minimum(p.abs(), b.abs())
    center = magnitude.shift().rolling(60, min_periods=45).median()
    last = observations[-1]
    if not all(np.isfinite(v.loc[last]) for v in (p, b, center)):
        raise WaitForData(f"日銀 {last} の確報、3観測前または過去60観測の中央値（最低45）の入力不足")
    weight = (np.sign(p.loc[last])*magnitude.loc[last]
              if p.loc[last]*b.loc[last] < 0 and magnitude.loc[last] > center.loc[last] else 0.)
    route = np.where(day.sec == "銀行業", weight, np.where(day.sec == "証券、商品先物取引業", -weight, 0.))
    rel = day.neutral(np.log1p(day.i[-5:]).sum(0))
    scores = np.where(route*rel < 0, route*abs(rel), np.nan)
    return scores, {"observation": last, "score": weight, "median": center.loc[last],
                    "source_index": url, "observations": records}


def financial_score(day, market, context, out):
    mod, _ = batch_module("JG04")
    import fundamentals_adapter as original
    window = [d for d in context.calendar if day.dates[-12] <= d <= day.dates[-2]]
    covered(context.state, "financials", window)
    # The frozen Events object accepts disclosures only through the session
    # before the decision day. Gate the source before identifying first reports.
    last_disclosure = str(day.dates[-2])
    metadata = "Code,DiscDate,DiscTime,DiscNo,DocType,CurFYSt,CurFYEn,CurPerType,CurPerEn"
    first_cache = {}
    def live_input(ignored, outputs):
        def first(kind, columns):
            assert kind == "financials"
            requested = columns.split(",")
            selected = ",".join(dict.fromkeys(requested + metadata.split(",")))
            start = (pd.Timestamp(last_disclosure) - pd.DateOffset(years=3)).strftime("%Y-%m-01")
            frame = axis(context, kind, start, last_disclosure, selected).drop_duplicates()
            frame = frame[frame.DocType.str.endswith("FinancialStatements_Consolidated_JP", na=False)].copy()
            keys = ["Code", "CurFYSt", "CurPerType"]
            ordered = frame.sort_values(["DiscDate","DiscTime","DiscNo"], na_position="first")
            initial = ordered.drop_duplicates(keys).copy()
            duplicates = ordered[ordered.duplicated("DiscNo", keep=False)].DiscNo.dropna()
            timestamps = keys + ["DiscDate","DiscTime"]
            ties = ordered[ordered.duplicated(timestamps, keep=False)]
            ambiguous = pd.MultiIndex.from_frame(initial[timestamps]).isin(pd.MultiIndex.from_frame(ties[timestamps]))
            no_time = initial.DiscNo.isna() | initial.DiscTime.isna() | ~initial.DiscTime.astype(str).str.match(r"^(?:[01]\d|2[0-3]):[0-5]\d")
            initial["exclusion"] = np.select(
                [initial.DiscNo.isin(duplicates), ambiguous, no_time, initial.DiscDate.lt(initial.CurPerEn)],
                ["同一開示IDで値に相違", "初回が同時刻の複数資料", "開示IDまたは時刻がない", "会計期間終了前の開示日"], default="")
            missing = initial[["Sales","OP","FSales","FOP"]].apply(pd.to_numeric, errors="coerce").isna().any(axis=1)
            initial.loc[initial.exclusion.eq("") & initial.CurPerType.isin(["2Q","3Q"]) & missing,
                        "exclusion"] = "対象項目なし"
            first_cache["first"] = initial
            unavailable = initial.exclusion.ne("") & initial.exclusion.ne("対象項目なし")
            excluded = pd.MultiIndex.from_frame(initial.loc[unavailable, keys])
            return frame.loc[~pd.MultiIndex.from_frame(frame[keys]).isin(excluded), requested].copy()
        mod.read = first
        return first_cache
    saved_input, saved_source, saved_writer = original.first_annual_input, mod.read, mod.save
    original.first_annual_input = live_input
    mod.save = lambda p, obj: save(out / p.name, obj)
    try:
        signal, evidence = original.earning_period("JG04", mod, market, out)
        scores = signal(day)
    finally:
        original.first_annual_input, mod.read, mod.save = saved_input, saved_source, saved_writer
    lookup = {code: item for (entry, code), item in evidence["lookup"].items() if entry == day.entry}
    by_event = {r["release_id"]: r for r in evidence["events"]}
    return scores, {"cutoff_date": last_disclosure, "source": original.FINANCIAL_SPEC,
                    "events": {code: by_event[item] for code, item in lookup.items()}}


def score(key, day, market, context, out, refresh):
    if key == "QH002":
        return grid_score(day, context, refresh)
    if key == "NZ003":
        return bank_score(day, context, refresh)
    if key == "JG04":
        return financial_score(day, market, context, out)
    if key == "NY003":
        from ny003_inputs import ny_score
        return ny_score(day, context, refresh)
    raise ValueError(f"Unknown strategy: {key}")
