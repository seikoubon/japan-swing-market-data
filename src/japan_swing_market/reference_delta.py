"""Price reference checks bound to the pinned partition hashes.

Use the same validation windows, API payloads, scale anchor and rounding
tolerance as the full audit. Persist only price-factor events and validation
results. No reporting of security codes outside the existing private log.
"""
from datetime import date, timedelta
import json
import math
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .lake import atomic, canonical, digest, iso, now, write_parquet
from .research import reconcile_prices as full_reconcile
from .vintage import Receipt

CACHE = "references/price-evidence.json"
REFERENCE = "references/prices-api.parquet"


def _version():
    # Include both sides of the comparison, even if only a tolerance changed.
    return digest(canonical([duckdb.__version__, pa.__version__, *[
        digest(Path(__file__).with_name(n).read_bytes()) for n in ("reference_delta.py", "research.py")
    ]]))


def _restore(lake, partial, rels):
    wanted = [p for p in sorted(rels) if not (lake.root / p).is_file()]
    if wanted:
        if partial is None or set(wanted) - partial["files"].keys():
            raise ValueError("Price evidence is unavailable in the pinned snapshot")
        partial["restore"](wanted)
    if partial is not None:
        for rel in rels:
            if digest((lake.root / rel).read_bytes()) != partial["files"][rel]:
                raise ValueError("Unverified price evidence")


def _month(path):
    schema = pq.read_schema(path)
    if not {"Date", "Code", "AdjFactor"} <= set(schema.names):
        raise ValueError("Missing price factor columns")
    data = pq.read_table(path, columns=["Date", "Code", "AdjFactor"], filters=[("AdjFactor", "!=", 1)])
    result = []
    for r in data.to_pylist():
        value = r["AdjFactor"]
        if not math.isfinite(value) or value <= 0 or str(r["Date"])[:7] != path.stem:
            raise ValueError("Invalid price adjustment event")
        result.append([str(r["Date"]), str(r["Code"]), value])
    return {"sha": digest(path.read_bytes()), "events": sorted(result)}


def _index(lake, partial):
    if partial is not None and "_reference_index" in partial:
        return partial["_reference_index"]
    files = partial["files"] if partial is not None else {}
    dirty = set(partial["dirty"]) if partial is not None else set()
    old = {Path(k).stem: v for k, v in files.items() if k.startswith("clean/prices/") and k.endswith(".parquet")}
    local = {path.stem: path for path in lake.files("prices")}
    if dirty - local.keys():
        raise ValueError("Changed price partition was not materialized")
    # Never trust a stale hash when a caller omitted a touched month.
    if partial is not None:
        for m, path in local.items():
            if m not in dirty and old.get(m) != digest(path.read_bytes()):
                raise ValueError("Unregistered local price change")
    cache = {}
    if CACHE in files:
        _restore(lake, partial, [CACHE])
        cache = json.loads((lake.root / CACHE).read_bytes())
        if {m: r["sha"] for m, r in cache["prices"].items()} != old:
            raise ValueError("Prior price index does not cover the pinned snapshot")
    version = _version()
    audit = partial is None or partial["audit"]
    rebuild = cache.get("version") != version or audit
    if rebuild:
        _restore(lake, partial, [f"clean/prices/{m}.parquet" for m in old.keys() - dirty])
        local = {path.stem: path for path in lake.files("prices")}
        if partial is not None:
            partial["reference_rebuild"] = "audit" if audit else "version" if cache else "initialize"
    changed = sorted(local if rebuild else dirty)
    prices = {} if rebuild else dict(cache["prices"])
    for m in changed:
        prices[m] = _month(local[m])
        if audit and m not in dirty and cache.get("version") == version and prices[m] != cache["prices"][m]:
            raise ValueError("Price event index diverged from full audit")
    if not prices or set(prices) != old.keys() | local.keys():
        raise ValueError("Incomplete price event index")
    info = {"version": version, "prices": prices}
    if partial is not None:
        partial["_reference_index"] = info
        partial["reference_months_checked"] = len(changed)
        partial["reference_months_reused"] = len(prices) - len(changed)
        if not changed and cache.get("reference") == files.get(REFERENCE):
            result = cache.get("result", {})
            if result.get("status") == "passed" and result.get("checked", 0) and not result.get("mismatches"):
                partial["_prior_reference_result"] = result
    return info



def refresh_references(client, lake, start, end, corrections=(), *, partial=None):
    """Fresh, uniform API adjustment basis; don't mix references from different runs."""
    info = _index(lake, partial)
    codes = sorted({"86970", "72030"} | {
        code for section in info["prices"].values()
        for day, code, _ in section["events"] if start <= day <= end
    })
    if len(set(codes) | {code for code, _ in corrections}) > 100:
        raise ValueError("More than 100 corporate-action codes require bounded manual review")
    rows = []
    windows = [(code, start, end) for code in codes]
    for code, day in corrections:
        action = date.fromisoformat(day)
        windows.append((code, str(action - timedelta(days=7)), str(action + timedelta(days=7))))
    for security, first, last in windows:
        reference = Receipt(lake, "validation_prices", "reference", now(),
                            scope=(first, last), codes=[security])
        for page in client.pages("/equities/bars/daily", {"code": security, "from": first, "to": last}):
            received = getattr(client, "received_at", None) or now()
            path = lake.raw("validation_prices", canonical(page), page["data"], now())
            reference.page(path, received, getattr(client, "body_sha256", None))
            for row in page["data"]:
                if row.get("AdjC") is not None and row.get("C") is not None:
                    rows.append({"Code": str(row["Code"]), "Date": date.fromisoformat(iso(row["Date"])),
                                 "C": float(row["C"]), "AdjC": float(row["AdjC"])})
        reference.reference()
    if not rows:
        raise ValueError("API adjustment references empty")
    missing = set(codes) - {r["Code"] for r in rows if start <= str(r["Date"]) <= end}
    for code, day in corrections:
        action = date.fromisoformat(day)
        if not all(any(r["Code"] == code and low <= r["Date"] <= high for r in rows)
                   for low, high in ((action - timedelta(days=7), action - timedelta(days=1)),
                                     (action, action + timedelta(days=7)))):
            raise ValueError("Incomplete rights correction references")
    if missing:
        raise ValueError("Corporate-action API reference unavailable")
    path = lake.root / "references/prices-api.parquet"
    write_parquet(path, pa.Table.from_pylist(rows))
    if partial is not None:
        partial["_reference_hash"] = digest(path.read_bytes())
    return path


def _compare(lake, ref, prices, partial):
    rows = pq.read_table(ref, columns=["Code", "Date", "AdjC", "C"]).to_pylist()
    wanted = {str(r["Date"])[:7] for r in rows} & prices.keys()
    if not wanted:
        raise ValueError("No price reference overlap")
    missing = wanted - set(partial["dirty"])
    _restore(lake, partial, [f"clean/prices/{m}.parquet" for m in missing])
    for m in wanted:
        if digest((lake.root / f"clean/prices/{m}.parquet").read_bytes()) != prices[m]["sha"]:
            raise ValueError("Price input changed after event validation")
    codes = {r["Code"] for r in rows}
    actions = [
        {"Code": code, "Date": date.fromisoformat(day), "Factor": value}
        for section in prices.values() for day, code, value in section["events"] if code in codes
    ]
    events = pa.Table.from_pylist(actions, schema=pa.schema([
        ("Code", pa.string()), ("Date", pa.date32()), ("Factor", pa.float64()),
    ]))
    paths = [str(lake.root / f"clean/prices/{m}.parquet") for m in sorted(wanted)]
    with duckdb.connect(config={"threads": 2, "memory_limit": "512MB"}) as con:
        con.register("events", events)
        con.register("refs", pa.Table.from_pylist(rows))
        # The event interval is open at the observation date, including all
        # subsequent factors, even those in months without any API reference.
        checked = con.execute("""
        WITH observations AS (
          SELECT p.Code,p.Date,p.C,
            coalesce(product(e.Factor ORDER BY e.Date),1.) AS factor
          FROM read_parquet(?,union_by_name=true) p
          SEMI JOIN refs r USING(Code,Date)
          LEFT JOIN events e ON e.Code=p.Code AND e.Date>p.Date
          GROUP BY p.Code,p.Date,p.C
        )
        SELECT r.Code,r.Date,r.AdjC,round(p.C*p.factor,1) AS calc
        FROM refs r JOIN observations p USING(Code,Date)
        WHERE r.AdjC IS NOT NULL AND r.C>0 AND calc>0 ORDER BY r.Code,r.Date""", [paths]).fetchall()
    if not checked:
        raise ValueError("No usable adjustment references")
    anchors = {code: (a, b) for code, _, a, b in checked}
    errors = 0
    for code, day, api, calc in checked:
        a, b = anchors[code]
        scale = a / b
        tolerance = 0.11 + 0.051 * abs(calc / b) + 0.051 * abs(scale)
        if not all(map(math.isfinite, (api, calc, scale))) or abs(api - calc * scale) > tolerance:
            errors += 1
            lake.log({"dataset": "prices", "date": str(day), "code": code,
                      "check": "api_relative_adjustment_mismatch", "severity": "error"})
    if errors:
        raise ValueError(f"API adjustment reconciliation failed for {errors} rows")
    return {"checked": len(checked), "mismatches": 0, "status": "passed",
            "basis": "relative_to_last_common_close"}


def reconcile_prices(lake, reference_path, *, partial=None):
    if partial is None:
        return full_reconcile(lake, reference_path)
    info = _index(lake, partial)
    fresh = partial.get("_reference_hash")
    if not fresh and "_prior_reference_result" in partial:
        partial["reference_reused"] = True
        return partial["_prior_reference_result"]
    if not fresh:
        _restore(lake, partial, [REFERENCE])
    sha = digest(reference_path.read_bytes())
    if sha != (fresh or partial["files"].get(REFERENCE)):
        raise ValueError("Invalid price reference digest")
    result = _compare(lake, reference_path, info["prices"], partial)
    if partial["audit"]:
        if result != full_reconcile(lake, reference_path):
            raise ValueError("Partial reconciliation diverged from full audit")
    lake.log({"event": "adjustment_reconciliation", **result})
    atomic(lake.root / CACHE, canonical({**info, "reference": sha, "result": result}))
    return result
