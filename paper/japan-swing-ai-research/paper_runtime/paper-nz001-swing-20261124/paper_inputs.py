"""Validate the morning's input cutoffs and run the frozen NZ001 ranking."""

from datetime import date, timedelta
from html import unescape
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch
import sys
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from execution_bridge import ARCHIVE, CONFIG, HERE, ROOT, original
import boj_sources
import final_market
import final_signals

OLDER = ROOT / "paper_runtime/paper-holdout-20261120"
sys.path.insert(0, str(OLDER))
from live_inputs import CACHE, WaitForData, covered, fetched
from sessions import extended

DATA = final_market.DATA
SOURCES = HERE / "source-cache"
START = "2026-11-24"
QUERIA_NAMES = ("manifest.json", "documents.parquet", "business_results.parquet")
ARCHIVED_SNAPSHOT = ROOT / "paper_runtime/hour-2m-20261119/queria-snapshot"
# JPX cash-market calendar, used beyond the synced J-Quants range for exit dates.
# https://www.jpx.co.jp/corporate/about-jpx/calendar/index.html
JPX_2027 = frozenset("01-01 01-11 02-11 02-23 03-22 04-29 05-03 05-04 05-05 "
                    "07-19 08-11 09-20 09-23 10-11 11-03 11-23 12-31".split())


def recent_rows(kind, target):
    paths = [str(p) for p in sorted((DATA / kind).glob("*.parquet"))
             if "2026-01" <= p.stem <= target[:7]]
    if not paths:
        return []
    with duckdb.connect(config={"threads": 2}) as db:
        return db.execute(
            "SELECT Date::varchar, count(*), count(DISTINCT Code) FROM read_parquet(?) "
            "WHERE Date<=?::DATE GROUP BY 1 ORDER BY 1 DESC LIMIT 1",
            [paths, target],
        ).fetchall()


def local_calendar():
    paths = [str(p) for p in sorted((DATA / "calendar").glob("*.parquet")) if p.stem >= "2025-01"]
    if not paths:
        raise WaitForData("J-Quantsの営業日カレンダーがありません")
    with duckdb.connect(config={"threads": 2}) as db:
        rows = db.execute(
            "SELECT Date::varchar, HolDiv FROM read_parquet(?) ORDER BY 1", [paths],
        ).fetchall()
    actual = [day for day, flag in rows if str(flag) in ("1", "2")]
    if not actual:
        raise WaitForData("J-Quantsカレンダーで東証営業日を確認できません")
    schedule = extended(actual)
    latest = date.fromisoformat(schedule[-1])
    if latest >= date(2026, 12, 30):
        day = max(latest + timedelta(days=1), date(2027, 1, 1))
        while day.year == 2027:
            if day.weekday() < 5 and day.isoformat()[5:] not in JPX_2027:
                schedule.append(day.isoformat())
            day += timedelta(days=1)
    return schedule


def check_prices(through, trade_days):
    issue = []
    evidence = {}
    lake = DATA.parent
    state = original.load(lake / "state.json")
    pins = original.load(lake / ".remote.json")["files"]
    for kind in ("prices", "master"):
        rows = recent_rows(kind, through)
        latest, count, distinct = rows[0] if rows else (None, 0, 0)
        proof = evidence[kind] = {"latest": latest, "rows": count, "required": through}
        if latest != through or count != distinct or not count:
            issue.append(f"J-Quants {kind} は {latest or '未取得'} まで。{through} 分が必要です")
            continue
        path = DATA / kind / f"{through[:7]}.parquet"
        sha = original.sha(path)
        proof["sha256"] = sha
        if pins.get(path.relative_to(lake).as_posix()) != sha:
            issue.append(f"{kind} の {through[:7]} ファイルが同期時マニフェストと一致しません")
        try:
            covered(state, kind, [day for day in trade_days if final_market.WARMUP <= day <= through])
        except WaitForData as exc:
            issue.append(str(exc))
    return evidence, issue


def market_at(through, trade_days, evidence_dir):
    protocol = {"period": [CONFIG["period"][0], through],
                "sessions": sum(CONFIG["period"][0] <= d <= through for d in trade_days)}
    manifest = DATA.parent / ".remote.json"
    pinned = original.sha(manifest)
    pins = original.load(manifest)["files"]
    base = final_market.original.account.pilot.intraday.base
    reference = ROOT / "paper_cloud/historical-overlap"
    with patch.object(final_market, "OUT", evidence_dir), patch.object(
            base, "CACHE", reference if reference.is_dir() else base.CACHE):
        market = final_market.Market(protocol)
    expected = [d for d in trade_days if final_market.WARMUP <= d <= through]
    if list(market.dates) != expected:
        raise WaitForData("株価・銘柄一覧と東証カレンダーの営業日が一致しません")
    if original.sha(manifest) != pinned:
        raise WaitForData("市場データの同期中です。同期後に再度実行してください")
    for location, digest in market.source_info["partitions"].items():
        if location.startswith(("prices/", "master/", "calendar/")):
            if pins.get(f"clean/{location}") != digest:
                raise WaitForData(f"市場データが同期時マニフェストと一致しません {location}")
    return market


def snapshot_for(decision, deadline, override=None):
    folders = [Path(override)] if override else [
        SOURCES / "queria-snapshot", CACHE / "queria-snapshot", ARCHIVED_SNAPSHOT,
        *sorted((SOURCES / "queria-versions").glob("*/")),
    ]
    evidence = []
    for path in folders:
        if not (path / "manifest.json").is_file():
            continue
        try:
            manifest = original.load(path / "manifest.json")
            receipt = original.load(path / "receipt.json")
            hashes = {name: original.sha(path / name) for name in QUERIA_NAMES}
            ok = all(receipt["objects"][name]["sha256"] == hashes[name] and (
                name == "manifest.json" or manifest["files"][name]["sha256"] == hashes[name])
                for name in QUERIA_NAMES)
            time = pd.Timestamp(manifest["observed_at"])
            scope = manifest["end"]
            if pd.isna(time) or time.tzinfo is None:
                raise ValueError("版の観測時刻なし")
            evidence.append({"path": str(path), "end": scope, "last_filing": manifest["last_filing"],
                             "observed_at": time.isoformat(), "checksums_match": ok,
                             "snapshot": receipt["snapshot"], "sha256": hashes})
        except (OSError, KeyError, ValueError) as exc:
            evidence.append({"path": str(path), "error": str(exc)})
            continue
    valid = [row for row in evidence if row.get("checksums_match") and row["end"] >= decision
             and pd.Timestamp(row["observed_at"]) < deadline]
    latest = max((r["end"] for r in evidence if r.get("checksums_match")), default=None)
    if not valid:
        return None, {"checked": evidence, "latest_verified_end": latest}
    chosen = max(valid, key=lambda r: (r["end"], r["observed_at"]))
    return Path(chosen["path"]), chosen


def boj_paths(end, observation, refresh):
    local_index = SOURCES / "boj-jd-2026.html"
    index = local_index if local_index.is_file() else CACHE / local_index.name
    # Keep original index and workbooks untouched. The new folder overlays future releases.
    release = original.module("paper_boj_index", ARCHIVE / "boj_sources.py")
    # The saved parser only needs the directory containing the index.
    with patch.object(release, "CACHE", index.parent):
        facts = release.released(end)
    if observation not in facts and refresh:
        fetched(boj_sources.INDEX_URL, local_index, refresh=True)
        index = local_index
        with patch.object(release, "CACHE", index.parent):
            facts = release.released(end)
    for year in range(2027, int(observation[:4]) + 1):
        url = boj_sources.INDEX_URL.replace("/2026/", f"/{year}/")
        local = SOURCES / f"boj-jd-{year}.html"
        if refresh and (not local.is_file() or observation[:4] == str(year)):
            fetched(url, local, refresh=True)
        if not local.is_file():
            continue
        for row in re.findall(r"<tr\b.*?</tr>", local.read_text(encoding="utf-8"), flags=re.I | re.S):
            workbook = re.search(fr'href="(/statistics/boj/fm/juq/d_release/jd/{year}/jd({year}\d{{4}})\.xlsx)"', row)
            if not workbook:
                continue
            header = unescape(re.sub("<[^>]*>", "", row.split("</td>", 1)[0]))
            stamp = re.search(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日", header)
            if stamp is None:
                continue
            obs = date.fromisoformat(workbook[2]).isoformat()
            published = date(*map(int, stamp.groups())).isoformat()
            if obs < published < end:
                facts[obs] = {"published_date": published, "url": boj_sources.BOJ + workbook[1],
                              "revision_notice_in_row": bool(re.search("訂正|修正", header))}

    def locate(day):
        fresh = SOURCES / "boj" / f"{day}.xlsx"
        return fresh if fresh.is_file() else boj_sources.locate(day)

    item = facts.get(observation)
    path = locate(observation)
    if refresh:
        for missing_day, release_info in sorted(facts.items()):
            if missing_day >= CONFIG["period"][-1] and not locate(missing_day).is_file():
                fetched(release_info["url"], SOURCES / "boj" / f"{missing_day}.xlsx")
        path = locate(observation)
    return facts, locate, item, path


def inspect(day, deadline, *, refresh=False, override=None):
    calendar = local_calendar()
    if day not in calendar or calendar.index(day) < 2:
        raise ValueError(f"{day} は確認済みの東証営業日ではありません")
    i = calendar.index(day)
    decision, obs = calendar[i-1], calendar[i-2]
    market, issues = check_prices(decision, calendar)
    snapshot, version = snapshot_for(decision, deadline, override)
    if snapshot is None:
        latest = version["latest_verified_end"] or "未取得"
        issues.append(f"Queriaの初回提出・訂正履歴は {latest} まで。{decision} までの照合済み保存版が必要です")
    try:
        facts, locate, item, path = boj_paths(day, obs, refresh)
        boj = {"observation": obs, **(item or {}), "file": str(path),
               "sha256": original.sha(path) if path.is_file() else None,
               "usual_release_time_jst": "10:00",
               "release_schedule": "https://www.boj.or.jp/statistics/boj/fm/juq/index.htm"}
        if not item or item["published_date"] > decision or not path.is_file() or item["revision_notice_in_row"]:
            issues.append(f"日銀 {obs} の発注前公表済み確報を確認できません")
        else:
            source = original.load(ARCHIVE / "inputs/NZ001/signal-evidence.json")
            source_archive = ROOT / "paper_runtime/hour-2m-20261120-0041/reserve_compliance.py"
            if original.sha(source_archive) != source["source_sha256"]:
                raise ValueError("確報の読取条件が凍結コードと一致しません")
            labels = {"準備預金残高": "eligible", "積み終了先": "completed", "非準預先残高": "other"}
            with TemporaryDirectory(dir=HERE) as temporary:
                dest = Path(temporary)
                with (
                    patch.object(final_signals, "released", lambda _: {obs: item}),
                    patch.object(final_signals, "locate", locate),
                ):
                    table, _, _ = final_signals.verified_boj(day, labels, dest)
                if table.empty:
                    issues.append(f"日銀 {obs} の確報値・訂正履歴が照合できません")
                else:
                    boj["verified_balances"] = {label: float(value) for label, value in table.loc[obs].items()}
        missing_boj = [d for d in facts if CONFIG["period"][-1] <= d < obs and not locate(d).is_file()]
        if missing_boj:
            issues.append(f"日銀確報の比較履歴に欠損があります {'、'.join(sorted(missing_boj)[:5])}")
    except (OSError, ValueError) as exc:
        facts, locate = {}, None
        issues.append(f"日銀 {obs} の確報確認に失敗しました {exc}")
        boj = {"observation": obs, "error": str(exc)}
    proof = {"day": day, "decision": decision, "market": market, "boj": boj,
             "queria": version, "missing": issues}
    return SimpleNamespace(proof=proof, calendar=calendar, snapshot=snapshot, facts=facts, locate=locate)


def ensure_sectors(market, decision_year):
    if decision_year not in market.sectors:
        labels_file = SOURCES.parent.parent / "paper-holdout-20261120" / "source-cache" / f"sectors-{decision_year}.json"
        pin={2027: (Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[0], Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[1], int(Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[2]))}.get(decision_year)
        if pin is None or not labels_file.is_file() or original.sha(labels_file)!=pin[0]:
            raise WaitForData(f"{decision_year-1}年11月のJPX株式相場表と業種の照合済み名簿が必要です")
        label = original.load(labels_file)
        if label["pdf_sha256"] != pin[1] or len(label["rows"]) != pin[2]:
            raise WaitForData("JPX株式相場表と業種の照合済み名簿が一致しません")
        sectors = pd.Series(label["rows"], dtype=str).reindex(market.codes).fillna("").to_numpy()
        market.sectors[decision_year] = sectors
        ix = np.flatnonzero(np.char.startswith(market.dates, str(decision_year)))
        b = market.b
        anchor = b["ep"][market.dates.searchsorted(f"{decision_year-1}-12-01") - 1]
        market.eligible[ix] = (market.valid[ix] & (market.streak[ix] >= 60) &
                               (market.liq[ix] >= 1e8) & (b["c"][ix] * 100 <= 500_000) &
                               (sectors != "") & (b["ep"][ix] == anchor))


def rank(market, entry, dest, snapshot, facts, locate):
    import holdout_financial as financial

    (dest / "input-evidence").mkdir(parents=True, exist_ok=True)
    prior = original.module("paper_previous_2026", original.PRIOR / "runner.py")
    prior.engine.panels = lambda data: data.sectors
    adapt = original.module("paper_nz001_source_adapter",
                            ROOT / "paper_runtime/swing-practical-holdout-20261121/run.py").adapt
    t = len(market.dates)
    ensure_sectors(market, int(market.dates[-1][:4]))
    market.dates = np.append(market.dates, entry)
    market.sessions = [t]
    with patch.object(financial, "SNAP", snapshot), \
         patch.object(final_signals, "released", lambda end: facts), \
         patch.object(final_signals, "locate", locate):
        scorer, audit = final_signals.bank(market, prior, dest, adapt)
    status = pd.read_csv(dest / "input-evidence/NZ001-boj-days.csv").iloc[0]
    if pd.isna(status["score"]):
        raise WaitForData(f"日銀 {status['obs']} の確報値・公表日または比較履歴が未確認です")
    view = prior.engine.Day(market, t, market.sectors)
    queue = original.rank_day(view, scorer(view), False)
    audit["boj_score"] = float(status["score"])
    original.save(dest / "ranking-evidence.json", audit)
    return t, queue
