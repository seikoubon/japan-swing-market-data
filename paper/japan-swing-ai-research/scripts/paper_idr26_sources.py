"""Versioned disclosures and official prices for the IDR26 paper account."""

from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import re
import os
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

from execution_bridge import ROOT, original
import ledger
import paper_inputs
from r2_cache import SHARED, metadata

KEY = "IDR26"
FEED = ROOT / "paper_runtime/earnings-max-paper-20261123/live"
TRADING = ROOT.parent / "japan-swing-trading/data"
GROUPS = ("prices", "master", "calendar", "indices", "financials")
OWNER = original.ISSUER
AUDIT = ROOT / "paper_runtime/swing-candidates-2017-2021-20261123/IDR26/evidence.json"
WaitForData = paper_inputs.WaitForData


@lru_cache(maxsize=1)
def rules():
    evidence = original.load(AUDIT)
    builder = OWNER / "disclosures.py"
    scorer = OWNER / "signals_expectations.py"
    frozen = original.load(original.OUT / "cases/IDR26/inputs/code-disclosures.json")
    if (original.sha(scorer) != evidence["signal_sha256"]
            or original.sha(OWNER / "signals_core.py") != evidence["dividend_helper_sha256"]
            or original.sha(builder) != frozen["registered_sha256"]):
        raise ValueError("IDR26の元ルールと保存済みの検証証跡が一致しません")
    with patch.object(sys, "path", [str(OWNER), *sys.path]):
        return original.module("idr26_documents", builder), original.module("idr26_score", scorer)


def time_before(value, cutoff):
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None or timestamp > cutoff:
        raise WaitForData("前夜の確定時点までに受信した版を確認できません")
    return timestamp


def read_sync(day, feed):
    path = feed / "r2/overnight" / f"{day}.json"
    try:
        receipt = original.load(path)
    except FileNotFoundError:
        raise WaitForData("前夜のR2受信証跡がありません") from None
    synced = time_before(receipt["retrieved_at"], ledger.now())
    published = time_before(receipt["remote_created_at"], synced)
    time_before(receipt["checkpoint"]["completed_at"], published)
    eve = (datetime.fromisoformat(day).date() - timedelta(days=1)).isoformat()
    if not ledger.clock(eve, "20:00") <= synced < ledger.clock(day, "00:00"):
        raise WaitForData("R2の公表・読取時刻が対象日の受信証跡と一致しません")
    return receipt


def object_file(receipt, digest):
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("R2のファイル識別子が不正です")
    store = SHARED / "objects"
    if Path(receipt["object_cache"]).resolve() != store.resolve():
        raise ValueError("R2の受信証跡が共有キャッシュを指していません")
    path = store / digest
    stat = metadata(path)
    if stat is None:
        raise WaitForData("記録済みのR2版が共有キャッシュにありません")
    if receipt["object_versions"].get(digest) != stat and original.sha(path) != digest:
        raise ValueError("共有キャッシュがR2の受信証跡と一致しません")
    return path


class Archive:
    """Access a verified local archive, or a view built from immutable R2 blobs."""

    def __init__(self, root, *, receipt=None):
        self.root = root
        self.receipt = receipt
        self.pins = original.load(root / ".remote.json")["files"]
        state = root / "state.json"
        if original.sha(state) != self.pins.get("state.json"):
            raise WaitForData("取得状態とR2の版が一致しません")
        self.state = original.load(state)
        if receipt and self.state["incremental_update"] != receipt["checkpoint"]:
            raise ValueError("受信証跡と取得状態のチェックポイントが一致しません")

    def market(self, through, calendar, evidence):
        with (
            patch.object(paper_inputs, "DATA", self.root / "clean"),
            patch.object(paper_inputs.final_market, "DATA", self.root / "clean"),
        ):
            return paper_inputs.market_at(through, calendar, evidence)

    def index(self, day):
        paths = self.paths("indices", day, day)
        with duckdb.connect(config={"threads": 2}) as db:
            values = db.execute(
                """SELECT O,C FROM read_parquet(?) WHERE Code='0000' AND Date=?::DATE""",
                [[str(p) for p in paths], day],
            ).fetchall()
        if len(values) != 1 or not all(value is not None and np.isfinite(value) and value > 0 for value in values[0]):
            raise WaitForData(f"{day} の公式TOPIX始値・終値が未確認です")
        return {"open": float(values[0][0]), "close": float(values[0][1])}

    def paths(self, kind, start, end):
        files = []
        for month in pd.period_range(start[:7], end[:7], freq="M").astype(str):
            relative = f"clean/{kind}/{month}.parquet"
            path = self.root / relative
            if not path.is_file() or original.sha(path) != self.pins.get(relative):
                raise WaitForData(f"R2の版と一致する {relative} がありません")
            files.append(path)
        return files


@contextmanager
def snapshot(day, feed=None):
    feed = FEED if feed is None else feed
    receipt = read_sync(day, feed)
    with TemporaryDirectory(dir=ROOT / "output", prefix="idr26-r2-") as temp:
        root = Path(temp)
        first = str(int(day[:4]) - 2) + "-01"
        pins = {"state.json": receipt["files"]["state.json"]}
        for group in GROUPS:
            for rel, digest in receipt["files"].items():
                if re.fullmatch(fr"clean/{group}/\d{{4}}-\d{{2}}\.parquet", rel) and first <= Path(rel).stem <= day[:7]:
                    pins[rel] = digest
        for rel, digest in pins.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            source = object_file(receipt, digest)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        original.save(root / ".remote.json", {"files": pins, "etag": receipt["manifest_sha256"]})
        yield Archive(root, receipt=receipt)


def normalize(rows, cutoff, received_at):
    builder, _ = rules()
    fields = list(builder.KEYS + builder.FIN_FIELDS + builder.FLAGS)
    rows = rows.reindex(columns=[*fields, "_observed_at", "_row_hash", "_local_received_at", "_source"]).copy()
    for col in builder.DATES:
        rows[col] = pd.to_datetime(rows[col], errors="coerce")
    for col in builder.FIN_FIELDS:
        rows[col] = pd.to_numeric(rows[col], errors="coerce")
    for col in builder.FLAGS:
        rows[col] = rows[col].astype("string").str.lower().replace("", pd.NA)
    clock = rows.DiscTime.astype("string").str.strip().str.replace(r"^(\d\d:\d\d)$", r"\1:00", regex=True)
    rows["stamp"] = pd.to_datetime(rows.DiscDate.dt.strftime("%Y-%m-%d") + " " + clock,
                                   format="%Y-%m-%d %H:%M:%S", errors="coerce")
    published = rows.stamp.dt.tz_localize(ledger.JST)
    observed = pd.to_datetime(rows._observed_at, format="mixed", utc=True, errors="coerce")
    rows["_local_received_at"] = rows._local_received_at.fillna(received_at)
    rows["_source"] = rows._source.fillna("R2")
    known = observed.le(cutoff) & observed.notna() & (published.isna() | published.lt(cutoff))
    rows = rows.loc[known].drop_duplicates(["Code", "DiscNo", "_row_hash"]).copy()
    rows["verified"] = (
        rows.DiscNo.notna() & rows.stamp.notna() & rows._row_hash.notna()
        & ~rows.duplicated(["Code", "DiscNo"], keep=False)
    )
    doc = rows.DocType.astype("string")
    rows["kind"] = np.select(
        [doc.eq("EarnForecastRevision").fillna(False).to_numpy(bool),
         doc.eq("DividendForecastRevision").fillna(False).to_numpy(bool),
         doc.str.fullmatch(r"(?:[123]Q|FY)FinancialStatements_Consolidated_JP", na=False).to_numpy(bool),
         doc.str.contains("FinancialStatements|EarnForecastRevision|DividendForecastRevision", na=False).to_numpy(bool)],
        ["earn", "dividend", "report", "other"], default="",
    )
    return rows.loc[rows.kind.ne("")]


def financial(archive, day, cutoff, decision, codes):
    from paper_earnings.source import closed_financials_verified

    builder, _ = rules()
    checkpoint = archive.state["incremental_update"]
    state_end = checkpoint["end"]
    received = archive.receipt["retrieved_at"] if archive.receipt else None
    if state_end < decision:
        raise WaitForData(f"R2に前営業日 {decision} の確定日足がまだ届いていません")
    eve = cutoff.astimezone(ledger.JST).date().isoformat()
    missing = [d for d in pd.date_range(decision, eve).strftime("%Y-%m-%d").tolist() if d > decision
               and not closed_financials_verified(checkpoint, d, cutoff, evening=d == eve)]
    if missing:
        raise WaitForData(f"前夜までの財務開示の取得を確認できません {', '.join(missing)}")
    start = f"{int(day[:4])-2}-01-01"
    scope = min(state_end, day)
    paths = archive.paths("financials", start, scope)
    fields = list(builder.KEYS + builder.FIN_FIELDS + builder.FLAGS + ("_observed_at", "_row_hash"))
    with duckdb.connect(config={"threads": 2}) as db:
        finance = db.read_parquet([str(p) for p in paths], union_by_name=True)
        essential = set(builder.KEYS) | {"DivAnn", "FDivAnn", "NxFDivAnn", "_observed_at", "_row_hash"}
        if not essential <= set(finance.columns):
            raise WaitForData("保存済み財務版に必要な配当・開示情報がありません")
        projection = [col if col in finance.columns else f"NULL AS {col}" for col in fields]
        rows = finance.filter(f"DiscDate BETWEEN '{start}' AND '{scope}'").project(",".join(projection)).df()
    rows = rows.loc[rows.Code.isin(codes)].copy()
    if received is None:
        # For retrospective orders use the source observation timestamp, never invent a local receipt.
        rows["_local_received_at"] = rows["_observed_at"]
        rows["_source"] = "R2事後補算・原本観測時刻"
    rows = normalize(rows, cutoff, received or cutoff.isoformat())
    actions = archive.paths("prices", start, decision)
    with duckdb.connect(config={"threads": 2}) as db:
        splits = db.read_parquet([str(p) for p in actions], union_by_name=True).filter(
            f"Date <= '{decision}' AND AdjFactor > 0 AND AdjFactor <> 1"
        ).project("Code, Date, AdjFactor").df()
    return rows, splits


def entry_for_overnight(entry, published, day, previous_cutoff):
    if entry and entry < day and published >= previous_cutoff:
        return day
    return entry


def rank_documents(market, day, cutoff, previous_cutoff, rows, actions, seen):
    builder, strategy = rules()
    n = len(market.dates)
    paper_inputs.ensure_sectors(market, int(market.dates[-1][:4]))
    market.dates = np.append(market.dates, day)
    market.sessions = [n]
    view = original.account.pilot.intraday.Day(market, n, market.sectors)
    if rows.empty or not rows.verified.any():
        return n, np.array([], dtype=np.int16), []
    entry_day = builder.entry_day

    def previous_evening_entry(stamp, dates):
        return entry_for_overnight(entry_day(stamp, dates), stamp.tz_localize(ledger.JST), day, previous_cutoff)

    with patch.object(builder, "entry_day", previous_evening_entry):
        features = builder.candidates(rows, np.insert(market.dates, 0, "1900-01-01"))
    features = features.loc[features.entry.eq(day)]
    signals = strategy.select(features, actions, market)[KEY].set_index("code")
    signals = signals.loc[[(code, str(doc)) not in seen for code, doc in zip(signals.index, signals.DiscNo)]]
    if not signals.index.is_unique:
        raise ValueError("IDR26の開示候補が同一銘柄で重複しています")
    queue = original.rank_day(view, signals.score.reindex(view.codes).to_numpy(), False)
    notices = rows.drop_duplicates(["Code", "DiscNo"], keep=False).set_index(["Code", "DiscNo"])
    ranking = []
    for rank, offset in enumerate(queue, 1):
        code = str(market.codes[offset - 1])
        signal = signals.loc[code]
        notice = notices.loc[(code, str(signal.DiscNo))]
        parent = notices.loc[(code, str(signal.reference_dps_doc))]
        item = {
            "rank": rank, "code": code, "score": float(signal.score),
            "disclosure_id": str(signal.DiscNo), "reference_disclosure_id": str(signal.reference_dps_doc),
            "published_at_jst": signal.stamp.tz_localize(ledger.JST).isoformat(),
            "source_observed_at_jst": pd.Timestamp(notice._observed_at).tz_convert(ledger.JST).isoformat(),
            "received_at_jst": str(notice._local_received_at), "source": str(notice._source),
            "version_sha256": str(notice._row_hash),
            "reference_received_at_jst": str(parent._local_received_at),
            "reference_version_sha256": str(parent._row_hash),
            "fiscal_period_start": signal.CurFYSt.date().isoformat(), "fiscal_period_end": signal.CurFYEn.date().isoformat(),
            "previous_close": float(signal.previous_close_at_decision),
            "old_dividend": float(signal.old_announced_dps), "new_dividend": float(signal.new_announced_dps),
            "old_yield": float(signal.old_yield), "new_yield": float(signal.new_yield),
        }
        if datetime.fromisoformat(item["published_at_jst"]) >= cutoff:
            raise ValueError("前夜の締切以降の公表が順位に含まれています")
        time_before(item["received_at_jst"], cutoff)
        time_before(item["reference_received_at_jst"], cutoff)
        ranking.append(item)
    return n, queue, ranking
