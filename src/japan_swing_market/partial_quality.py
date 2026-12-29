"""Checks over immutable monthly Clean partitions. No data is fetched here."""

import gzip
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import duckdb
import pyarrow.parquet as pq

from .catalog import DATASETS, OPTIONS_225
from .lake import atomic, canonical, digest, now
from .market_cap import DEFINITIONS, evaluate, health
from .quality import check_rows
from .quality_cache import CACHE_PATH, ISSUE_LIMIT, rules_signature
from .report import comparable_days, coverage, quarantine, report, save_report
from .research import connect

CACHE = "reports/partition-checks-v1.json.gz"
RELATED = ("master", "prices", "valuation")


def _today():
    return datetime.now(ZoneInfo("Asia/Tokyo")).date()


def _rules():
    files = ("partial_quality.py", "report.py", "market_cap.py", "research.py", "pipeline.py", "lake.py")
    return digest(
        canonical(
            [
                duckdb.__version__,
                rules_signature(),
                *[digest(Path(__file__).with_name(f).read_bytes()) for f in files],
            ]
        )
    )


def _clean(files):
    return {p: sha for p, sha in files.items() if p.startswith("clean/") and p.endswith(".parquet")}


def _load(lake, files):
    sha = files.get(CACHE)
    if not sha:
        return None
    path = lake.root / CACHE
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError("Quality cache differs from pinned manifest")
    payload = json.loads(gzip.decompress(data))
    if payload["rules"] != _rules() or date.fromisoformat(payload["day"]) > _today():
        return None
    if {p: r["sha256"] for p, r in payload["parts"].items()} != _clean(files):
        raise ValueError("Quality cache does not cover pinned Clean files")
    _expand(payload["parts"])
    return payload


def valid(lake, files):
    """False only for bootstrap or explicit invalidation. Corrupt snapshots stop publication."""
    lake._quality_index = _load(lake, files)
    return lake._quality_index is not None


def days(lake):
    """Return only the prior verified sessions. Valuation needs a positive cap on a price key."""
    cached = lake._quality_index
    result = {n: set() for n in DATASETS}
    for path, part in cached["parts"].items():
        name = path.split("/")[1]
        if name != "valuation":
            result[name].update(part["days"])
    for month in cached["cross"].values():
        result["valuation"].update(month["valid"])
    return result


def dependencies(files, touched):
    related = {p.split("/")[-1] for p in touched if p.startswith("clean/") and p.split("/")[1] in RELATED}
    return {
        p
        for p in files
        if p.startswith("clean/") and p.split("/")[1] in RELATED and p.split("/")[-1] in related
    }


def _different(a, b):
    # SQL <> ignores null-vs-value, even across a gap or a code's reappearance.
    return any(x is not None and y is not None and x != y for x, y in zip(a, b, strict=True))


def _statistics(path, sha, today):
    name = path.parent.name
    dataset = DATASETS[name]
    tab = pq.ParquetFile(path).read()
    missing = {k: v.null_count for k, v in zip(tab.column_names, tab.columns, strict=True) if v.null_count}
    rows = tab.to_pylist()
    if any(k not in r or r[k] is None for r in rows for k in dataset.keys):
        raise ValueError("Missing Clean key")
    issued = check_rows(name, rows, as_of=today)
    counts = Counter(i["severity"] for i in issued)
    duplicates = Counter(i["date"] for i in issued if i["check"] in {"duplicate", "conflicting_duplicate"})
    dates = sorted(str(d) for d in tab[dataset.date].unique().to_pylist())
    if any(d[:7] != path.stem for d in dates):
        raise ValueError("Cross-month Clean key")
    out = dict(
        sha256=sha,
        size=path.stat().st_size,
        checked=now(),
        rows=len(rows),
        days=dates,
        missing=missing,
        warnings=counts["warning"],
        errors=counts["error"],
        duplicate=dict(duplicates),
        issues=[i for i in issued if i["severity"] != "info"][:ISSUE_LIMIT],
    )
    if "Code" in tab.column_names:
        out["codes"] = sorted(c for c in tab["Code"].unique().to_pylist() if c is not None)
    if name == "master":
        first, last, changes = {}, {}, 0
        for row in sorted(rows, key=lambda r: r["Date"]):
            code = row["Code"]
            info = [row.get("Mkt"), row.get("CoName")]
            first.setdefault(code, info)
            if code in last and _different(info, last[code]):
                changes += 1
            last[code] = info
        out["edges"] = {
            code: first[code] + (last[code] if last[code] != first[code] else []) for code in first
        }
        out["internal"] = changes
    if name == "calendar":
        out["calendar_fields"] = sorted(tab.column_names)
        out["calendar"] = {str(r["Date"]): r["HolDiv"] for r in rows}
    if name == OPTIONS_225:
        out["iv"] = dict(Counter(str(r["Date"]) for r in rows if r.get("IV") is None))
    return out


def _cross(lake, parts, previous, changed):
    """Refresh all cross-table evidence in each changed month, irrespective of today's planned scope."""
    months = {Path(p).stem for p in changed if p.split("/")[1] in RELATED}
    data = dict(previous)
    if not months:
        return data
    for month in months:
        paths = [f"clean/{n}/{month}.parquet" for n in RELATED]
        if any(p in parts and not (lake.root / p).is_file() for p in paths):
            raise ValueError("Missing monthly dependency")
        data[month] = dict(missing=[], valid=[], bands={n: {} for n in DEFINITIONS})
    con = connect(lake, _base=True)
    try:
        only = ",".join("?" for _ in months)
        ordered = sorted(months)
        if lake.files("master"):
            join = (
                "LEFT JOIN prices p ON p.Date=m.Date AND p.Code=m.Code WHERE p.Code IS NULL AND "
                if lake.files("prices")
                else "WHERE "
            )
            missing = con.execute(
                f"""SELECT m.Date,m.Code FROM master m {join}
                strftime(m.Date,'%Y-%m') IN ({only}) ORDER BY 1,2""",
                ordered,
            ).fetchall()
            for d, c in missing:
                data[str(d)[:7]]["missing"].append([str(d), c])
        if lake.files("prices"):
            valid_days = con.execute(
                f"""SELECT DISTINCT Date FROM market_caps
                WHERE market_cap_net_yen>0 AND strftime(Date,'%Y-%m') IN ({only}) ORDER BY 1""",
                ordered,
            ).fetchall()
            for (d,) in valid_days:
                data[str(d)[:7]]["valid"].append(str(d))
            universe = any(r[0] == "universe" for r in con.execute("SHOW TABLES").fetchall())
            full_bands = health(con, "1900-01-01", "9999-12-31", universe=universe)
            for n, by_day in full_bands.items():
                for day, row in by_day.items():
                    if day[:7] in months:
                        data[day[:7]]["bands"][n][day] = [row["buckets"], row["large_missing_or_small"]]
    finally:
        con.close()
    return data


def _options(options, info, calendar, parts):
    first, end, listed = (options[k] for k in ("start", "end", "listed_through"))
    sessions = {d for d in calendar if first <= d <= end}
    if len(sessions) != (date.fromisoformat(end) - date.fromisoformat(first)).days + 1:
        raise ValueError("Options coverage requires a complete JPX calendar")
    business = {d for d in sessions if calendar[d] in {"1", "2"}}
    found = {d for r in parts for d in r["days"] if first <= d <= end}

    def total(field):
        return sum(k for r in parts for d, k in r[field].items() if first <= d <= end)

    return dict(
        rows=info["rows"],
        start=info["start"],
        end=info["end"],
        expected_sessions=sum(d <= listed for d in business),
        sessions=len(found),
        missing_sessions=sorted(d for d in business - found if d <= listed),
        pending_sessions=sorted(d for d in business - found if d > listed),
        unexpected_sessions=sorted(found - business),
        duplicate_keys=total("duplicate"),
        iv_missing=total("iv"),
    )


def _summary(lake, parts, cross, today):
    planned = lake.state.get("planned_scope")
    summary = dict(
        generated_at=now(),
        inventory={},
        errors=0,
        warnings=0,
        issues=[],
        missing_records=0,
        quarantined_records=0,
        quarantine_examples=[],
        scope=planned,
    )
    by_name = {name: [] for name in DATASETS}
    for path in sorted(parts):
        by_name[path.split("/")[1]].append(parts[path])
    all_days = {}
    counts = summary["inventory"]
    for name, batch in by_name.items():
        all_days[name] = {day for p in batch for day in p["days"]}
        if not batch:
            continue
        for p in batch:
            for k in ("warnings", "errors"):
                summary[k] += p[k]
            summary["issues"].extend(p["issues"][: ISSUE_LIMIT - len(summary["issues"])])
        codes = (
            None
            if name in {"calendar", "short_ratio", "investor_types"}
            else len({c for p in batch for c in p.get("codes", ())})
        )
        counts[name] = dict(
            rows=sum(p["rows"] for p in batch),
            codes=codes,
            start=min(all_days[name], default="None"),
            end=max(all_days[name], default="None"),
        )
    quarantine(lake, summary)
    if "master" in counts and "prices" in counts:
        comparable = set(comparable_days(lake))
        missing = [(d, c) for month in sorted(cross) for d, c in cross[month]["missing"] if d in comparable]
        summary["missing_records"] = len(missing)
        summary["errors"] += len(missing)
        summary["issues"].extend(
            dict(dataset="prices", date=d, code=c, check="missing_price_record", severity="error")
            for d, c in missing[:100]
        )
        last, changed = {}, 0
        for m in by_name["master"]:
            changed += m["internal"]
            for code, edge in m["edges"].items():
                if code in last and _different(last[code], edge[:2]):
                    changed += 1
                last[code] = edge[-2:]
        summary["membership_changes"] = changed

    calendar = {k: v for part in by_name["calendar"] for k, v in part["calendar"].items()}
    if planned and "calendar" in counts:
        business = [
            date.fromisoformat(d)
            for d, v in calendar.items()
            if v == "1" and planned["start"] <= d <= planned["end"]
        ]

        def caps(start, end):
            result = {n: {} for n in DEFINITIONS}
            for month in sorted(cross):
                for n, bands in cross[month]["bands"].items():
                    for day, values in sorted(bands.items()):
                        if start <= day <= end:
                            result[n][day] = dict(buckets=values[0], large_missing_or_small=values[1])
            return evaluate(result)

        coverage(
            lake,
            summary,
            business,
            lambda n: {date.fromisoformat(d) for d in all_days[n]},
            lambda o: _options(o, counts[OPTIONS_225], calendar, by_name[OPTIONS_225]),
            caps,
        )
    latest = max(all_days["prices"], default=None)
    if latest and "calendar" in counts:
        expected = max((d for d, v in calendar.items() if v == "1" and d < str(today)), default=None)
        summary["freshness"] = dict(
            latest_price_date=latest,
            expected_previous_session=str(expected),
            delayed=bool(expected and latest < expected),
        )
    return summary


def _publish(lake, parts, cross, today):
    # Keep the legacy row cache readable by old clients. The compact index additionally
    # binds the cross-month metadata to this exact set of verified files.
    row_files = {
        p: {k: r[k] for k in ("sha256", "warnings", "issues")} for p, r in parts.items() if not r["errors"]
    }
    payload = dict(rules=rules_signature(), validated_on=str(today), files=row_files)
    atomic(lake.root / CACHE_PATH, canonical(dict(payload=payload, sha256=digest(canonical(payload)))))
    index = dict(rules=_rules(), day=str(today), parts=_compact(parts), cross=cross)
    atomic(lake.root / CACHE, gzip.compress(canonical(index), compresslevel=4, mtime=0))


def check(lake, files, *, full=False, timings=None, reread=False):
    """Use prior validated members only by pinned hash. Never infer a deletion from absence."""
    timings = {} if timings is None else timings
    start, today = perf_counter(), _today()
    base = _clean(files)
    if hasattr(lake, "_quality_index"):
        del lake._quality_index
    old = _load(lake, files)
    if old is None and not full:
        raise ValueError("Full Clean validation required")
    if reread and (full or digest((lake.root / "state.json").read_bytes()) != files["state.json"]):
        raise ValueError("Partial report requires the pinned state")
    previous = old["parts"] if old else {}
    parts = {} if full else dict(previous)
    changed = []
    for name in DATASETS:
        for path in lake.files(name):
            rel = path.relative_to(lake.root).as_posix()
            sha = digest(path.read_bytes())
            prior = previous.get(rel)
            reuse = prior is not None and prior["sha256"] == sha
            if reread and not reuse:
                raise ValueError("Unexpected changes to partial report inputs")
            if reuse and not full:
                continue
            part = _statistics(path, sha, today)
            if reuse:
                for key in part:
                    if key != "checked" and part[key] != prior[key]:
                        raise ValueError("Full row audit differs from incremental evidence")
            parts[rel] = part
            changed.append(rel)
    if not base.keys() <= parts.keys():
        raise ValueError("Missing historical Clean files in full scan")
    timings.update(
        files_scanned=len(changed), files_reused=len(parts) - len(changed), row_checks=perf_counter() - start
    )
    start = perf_counter()
    cross = _cross(lake, parts, {} if full else old["cross"], changed)
    if full and old:
        for month, item in cross.items():
            related = [p for p in parts if p.split("/")[1] in RELATED and Path(p).stem == month]
            if all(base.get(p) == parts[p]["sha256"] for p in related) and old["cross"].get(month) != item:
                raise ValueError("Full cross-check differs from cached dependencies")
    result = _summary(lake, parts, cross, today)
    timings["summary"] = perf_counter() - start
    if reread:
        return result
    if not result["errors"]:
        _publish(lake, parts, cross, today)
    if full:
        expected = report(lake, use_row_cache=True)
        common = (result.keys() | expected.keys()) - {"generated_at"}
        for k in common:
            if result.get(k) != expected.get(k):
                raise ValueError("Delta validation differs from full report: " + k)
    return save_report(lake, result)


def _compact(parts):
    """Only the serialized index is differential. Adjacent months often have identical universes."""
    result, codes, edges = {}, {}, {}
    for path, part in sorted(parts.items()):
        row = dict(part)
        name = path.split("/")[1]
        if "codes" in part:
            prior = codes.get(name, set())
            current = set(row.pop("codes"))
            row["code_diff"] = [sorted(current - prior), sorted(prior - current)]
            codes[name] = current
        if "edges" in part:
            current = row.pop("edges")
            row["edge_diff"] = {k: v for k, v in current.items() if edges.get(k) != v}
            edges = current
        result[path] = row
    return result


def _expand(parts):
    codes, edges = {}, {}
    for path, row in sorted(parts.items()):
        name = path.split("/")[1]
        if "code_diff" in row:
            added, removed = row.pop("code_diff")
            members = codes.setdefault(name, set())
            members.difference_update(removed)
            members.update(added)
            row["codes"] = sorted(members)
        if "edge_diff" in row:
            edges = {**edges, **row.pop("edge_diff")}
            edges = row["edges"] = {code: edges[code] for code in row["codes"]}
