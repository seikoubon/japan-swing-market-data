"""Point-in-time JEPX and EDINET input for NY003."""

from datetime import datetime
from io import BytesIO
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import duckdb
import numpy as np
import pandas as pd

from live_inputs import CACHE, JST, REPORTS, STUDY, WaitForData, batch_module
from core import read, sha

JEPX = "https://www.jepx.jp/_download.php"
SPOT = "https://www.jepx.jp/electricpower/market-data/spot/"
COLUMNS = ["受渡日", "時刻コード", "約定総量(kWh)", "売りブロック入札総量(kWh)",
           "売りブロック約定総量(kWh)", "買いブロック入札総量(kWh)", "買いブロック約定総量(kWh)"]
AMOUNTS = ("total_assets", "cash_and_equivalents", "operating_cash_flow")
DOCUMENT_KEYS = ["doc_id", "edinet_code", "sec_code", "submitted", "period_end"]


def power_state(entry, refresh):
    target = pd.Timestamp(entry) - pd.Timedelta(days=2)
    first = target - pd.Timedelta(days=64)
    bodies = []
    pins = {}
    for year in sorted({target.year, first.year}):
        path = CACHE / f"spot-{year}.csv"
        historical = STUDY / "sources" / "jepx" / path.name
        if year < 2026 and historical.is_file() and not refresh:
            path = historical
            parsed = pd.read_csv(path, usecols=COLUMNS)
        elif refresh or not path.is_file() or not path.stat().st_size:
            form = urlencode({"dir": "spot_summary", "file": f"spot_summary_{year}.csv"}).encode()
            try:
                request = Request(JEPX, data=form, headers={"User-Agent": "Mozilla/5.0", "Referer": SPOT})
                with urlopen(request, timeout=25) as handle:
                    payload = handle.read()
                parsed = pd.read_csv(BytesIO(payload), encoding="cp932", usecols=COLUMNS)
            except (URLError, OSError, ValueError) as exc:
                raise WaitForData(f"JEPX公式CSVのブロック約定を取得できません ({exc})") from exc
            tmp = path.with_suffix(".download")
            tmp.write_bytes(payload)
            tmp.replace(path)
        else:
            parsed = pd.read_csv(path, encoding="cp932", usecols=COLUMNS)
        pins[path.name] = sha(path)
        bodies.append(parsed)
    frame = pd.concat(bodies, ignore_index=True)
    frame[COLUMNS[0]] = pd.to_datetime(frame[COLUMNS[0]], errors="raise")
    frame = frame[frame[COLUMNS[0]].between(first, target)]
    totals = frame.groupby(COLUMNS[0])
    valid = totals[COLUMNS[1]].agg(lambda x: len(x) == 48 and set(x) == set(range(1,49)))
    counts = totals[COLUMNS[2:]].sum(min_count=48).where(valid, axis=0).reindex(pd.date_range(first, target))
    # The frozen input excludes the JEPX incident day with uncertain
    # block composition, including when it is inside a rolling window.
    counts.loc[counts.index == "2025-03-14"] = np.nan
    volume, sell_in, sell_hit, buy_in, buy_hit = [counts[col] for col in COLUMNS[2:]]
    if (sell_hit.gt(sell_in) | buy_hit.gt(buy_in)).any():
        raise WaitForData("JEPXのブロック約定量が入札量を超えています")
    sell_ratio = sell_hit / sell_in.where(sell_in.gt(0))
    buy_ratio = buy_hit / buy_in.where(buy_in.gt(0))
    def typical(values):
        return values.shift(5).rolling(60, min_periods=45).median()
    sell = sell_ratio.rolling(5).mean() - typical(sell_ratio)
    buy = buy_ratio.rolling(5).mean() - typical(buy_ratio)
    recent_volume, median_volume = volume.rolling(5).mean().iloc[-1], typical(volume).iloc[-1]
    s, b = sell.iloc[-1], buy.iloc[-1]
    if not all(np.isfinite(v) for v in (s,b,recent_volume,median_volume)):
        raise WaitForData(f"JEPX受渡 {target.date()} までの48コマ・5日集計または先行60日（最低45）の入力不足")
    weight = (-np.sign(b)*min(abs(s), abs(b)) if s*b < 0 and recent_volume >= median_volume else 0.)
    return weight, {"source": SPOT, "csv_sha256": pins, "delivery_date": target.date().isoformat(),
                    "sell_ratio_change": float(s), "buy_ratio_change": float(b), "weight": weight}


def snapshot_for(decision, entry=None):
    local = CACHE / "queria-snapshot"
    pinned = REPORTS / "hour-2m-20261119" / "queria-snapshot"
    path = local if (local/"receipt.json").is_file() else pinned
    manifest = read(path/"manifest.json")
    receipt = read(path/"receipt.json")
    if manifest["end"] < decision:
        # The morning job refreshes the same immutable R2 releases for NY003 and NZ001.
        if entry is not None:
            from paper_inputs import snapshot_for as shared_snapshot
            deadline = datetime.fromisoformat(entry+"T09:00:00").replace(tzinfo=JST)
            version, proof = shared_snapshot(decision, deadline)
            if version is not None:
                return version, {"snapshot": proof["snapshot"], "scope_end": proof["end"],
                                 "sha256": proof["sha256"]}
        raise WaitForData(f"Queria初回提出・訂正の保存版は {manifest['end']} まで。判定日 {decision} までの版が必要です")
    hashes = {}
    for name in ("manifest.json", "documents.parquet", "business_results.parquet"):
        file = path / name
        if not file.is_file():
            raise WaitForData(f"Queriaのスナップショットに {name} がありません")
        actual = sha(file)
        if actual != receipt["objects"][name]["sha256"] or (
           name.endswith(".parquet") and actual != manifest["files"][name]["sha256"]):
            raise WaitForData(f"Queriaのファイルが受領時の記録と一致しません {name}")
        hashes[name] = actual
    return path, {"snapshot": receipt["snapshot"], "scope_end": manifest["end"], "sha256": hashes}


def annual_facts(path, decision):
    cutoff = pd.Timestamp(decision) + pd.Timedelta(days=1)
    with duckdb.connect(config={"threads": 2}) as db:
        docs = db.execute("""
            SELECT DISTINCT doc_id,edinet_code,sec_code,submit_datetime AS submitted,period_end,period_start,
                doc_type_code,parent_doc_id,is_withdrawn,ope_datetime,doc_info_edit_status,disclosure_status
            FROM read_parquet(?) WHERE submit_datetime < ? AND doc_type_code IN ('120','130')
            """, [str(path/"documents.parquet"), cutoff]).df()
        amounts = db.execute(f"""
            SELECT doc_id,edinet_code,sec_code,filing_submitted_at AS submitted,period_end,filing_sec_code,
                {','.join(AMOUNTS)}
            FROM read_parquet(?) WHERE filing_submitted_at < ? AND filing_type='120' AND year_offset=0
            """, [str(path/"business_results.parquet"), cutoff]).df()
    assert (amounts.sec_code == amounts.filing_sec_code).all()
    metadata = docs.copy()
    ambiguous = docs.groupby("doc_id").period_start.transform("nunique") > 1
    docs.loc[ambiguous,"period_start"] = pd.NaT
    docs = docs[DOCUMENT_KEYS+["period_start","doc_type_code","parent_doc_id"]].drop_duplicates()
    assert not docs.doc_id.duplicated().any() and not amounts.doc_id.duplicated().any()
    original = docs.loc[docs.doc_type_code.eq("120")].merge(amounts[DOCUMENT_KEYS+list(AMOUNTS)],
        on=DOCUMENT_KEYS, how="left", validate="one_to_one", indicator=True)
    assert original._merge.eq("both").sum() == len(amounts)
    roots = {doc_id: doc_id for doc_id in original.doc_id}
    unavailable = {}
    orphan = []
    for row in docs.loc[docs.doc_type_code.eq("130")].sort_values("submitted").itertuples():
        root = roots.get(row.parent_doc_id)
        if root:
            roots[row.doc_id] = root
            unavailable.setdefault(root, row.submitted)
        elif pd.notna(row.sec_code):
            orphan.append(row)
    changed = (metadata.is_withdrawn.eq(True) | metadata.doc_info_edit_status.isin(["1","2"])
               | metadata.disclosure_status.isin(["1","2"]))
    for doc, rows in metadata.loc[changed & metadata.doc_type_code.eq("120")].groupby("doc_id"):
        submitted = rows.submitted.min()
        observed = rows.ope_datetime.dropna().min()
        timestamp = max(observed, submitted) if pd.notna(observed) else submitted
        unavailable[doc] = min(unavailable.get(doc, timestamp), timestamp)
    for row in orphan:
        affected = original[(original.sec_code == row.sec_code) & (original.edinet_code == row.edinet_code)
                            & (original.period_end == row.period_end) & (original.submitted <= row.submitted)]
        for doc in affected.doc_id:
            unavailable[doc] = min(unavailable.get(doc, row.submitted), row.submitted)
    original = original.dropna(subset=["sec_code","period_end","submitted"]).sort_values(["submitted","doc_id"])
    current = original[original.period_end.eq(original.groupby("sec_code").period_end.cummax())]
    current = current.drop_duplicates("sec_code", keep="last").set_index("sec_code")
    length = (current.period_end - current.period_start).dt.days.between(345,380)
    amended = current.doc_id.map(unavailable).lt(cutoff)
    return current.loc[length & ~amended]


def ny_score(day, context, refresh):
    target = (pd.Timestamp(context.entry)-pd.Timedelta(days=2)).date().isoformat()
    spot_error = None
    try:
        weight, power = power_state(context.entry, refresh)
    except WaitForData as exc:
        spot_error = str(exc)
    try:
        path, proof = snapshot_for(context.decision, context.entry)
    except WaitForData as exc:
        raise WaitForData(f"{exc}。{spot_error or ('JEPXの必要範囲は確認済み ' + target)}") from exc
    if spot_error:
        raise WaitForData(spot_error)
    mod, _ = batch_module("NY003")
    facts = annual_facts(path, context.decision).reindex(day.codes)
    available = facts[list(AMOUNTS)].notna().all(axis=1)
    if np.isin(day.sec, mod.INPUTS).any() and not (available & np.isin(day.sec, mod.INPUTS)).any():
        raise WaitForData("対象業種で照合できる年次営業CF・現金同等物・総資産がありません")
    assets = facts.total_assets.where(facts.total_assets.gt(0))
    def ranks(field):
        values = (facts[field]/assets).where(facts.operating_cash_flow.notna())
        peer = values.groupby(day.sec)
        return (peer.rank(pct=True)-.5).where(peer.transform("count")>=8).to_numpy()
    cash, cf = ranks("cash_and_equivalents"), ranks("operating_cash_flow")
    same = np.isin(day.sec,mod.INPUTS) & (cash*cf>0)
    scores = weight*np.where(same, np.sign(cash)*np.minimum(abs(cash),abs(cf)), np.nan)
    proof["usable_annual_filings"] = int(available.sum())
    proof["decision_cutoff"] = context.decision + "T23:59:59+09:00"
    proof["publications_used"] = {str(code): {"document": r.doc_id, "submitted": r.submitted.isoformat()}
                                  for code,r in facts.loc[scores>0].iterrows()}
    return scores, {"power": power, "finance": proof}
