import calendar
import csv
import gzip
import io
import re
import time
from datetime import date, timedelta

from .catalog import DATASETS, OPTIONS_225, OPTIONS_225_COLUMNS
from .client import APIError
from .lake import canonical, code, digest, iso, normalize, now
from .market_cap import valid_million
from .quality import assert_valid, quarantine_financial_periods
from .vintage import Receipt


def days(start, end):
    current = date.fromisoformat(iso(start))
    end = date.fromisoformat(iso(end))
    while current <= end:
        yield current
        current += timedelta(days=1)


def bulk_dates(key):
    match = re.search(r"_(\d{8}|\d{6})\.csv\.gz$", key)
    if not match:
        return None
    text = match[1]
    if len(text) == 8:
        return {date.fromisoformat(iso(text))}
    year, month = int(text[:4]), int(text[4:])
    return set(
        days(
            date(year, month, 1).isoformat(),
            date(year, month, calendar.monthrange(year, month)[1]).isoformat(),
        )
    )


class Pipeline:
    def __init__(self, client, lake):
        self.client, self.lake = client, lake
        self.meter = None

    def _transform(self, operation, *args, **kwargs):
        if self.meter is None:
            return operation(*args, **kwargs)
        with self.meter.timed("transform_s"):
            return operation(*args, **kwargs)

    def _replace(self, receipt, name, rows, **scope):
        from .lake import MissingKeys
        try:
            return self._transform(self.lake.replace, name, rows, **scope, from_provider=True)
        except MissingKeys as exc:
            receipt.complete(rows, scope.get("dates") or receipt.info["scope"], exc.count, status="failed")
            raise

    def fetch(self, name, params, *, refresh=False, dates=None, codes=None, require_valuation=False):
        try:
            return self._fetch(name, params, refresh=refresh, dates=dates, codes=codes,
                               require_valuation=require_valuation)
        except Exception as exc:
            self.lake.log(
                {
                    "event": "fetch_failed",
                    "dataset": name,
                    "params": params,
                    "error_type": type(exc).__name__,
                    "status": "failed",
                }
            )
            raise

    def _fetch(self, name, params, *, refresh=False, dates=None, codes=None, require_valuation=False):
        spec = DATASETS[name]
        key = digest(canonical({"dataset": name, "params": params}))
        previous = self.lake.state["requests"].get(key)
        if previous and not refresh:
            return previous["count"]
        observed, raw_paths, records = now(), [], []
        receipt = Receipt(self.lake, name, "api", observed, scope=dates, codes=codes)
        # Commit/checkpoint only after the final page and quality validation.
        for page in self.client.pages(spec.endpoint, params):
            received = getattr(self.client, "received_at", None) or now()
            raw_paths.append(self.lake.raw(name, canonical(page), page["data"], observed))
            receipt.page(raw_paths[-1], received, getattr(self.client, "body_sha256", None))
            records.extend(page["data"])
        if require_valuation and not any(valid_million(row.get("MktCap")) for row in records):
            raise APIError("Daily valuation has no valid market capitalization")
        try:
            normalized = self._transform(normalize, name, records, observed)
        except (TypeError, ValueError) as exc:
            if not require_valuation:
                raise
            raise APIError("Invalid daily valuation data") from exc
        if name == "calendar":
            requested = set(days(params["from"], params["to"]))
            found = {r["Date"] for r in normalized}
            if found != requested:
                raise ValueError("Calendar range is incomplete; do not infer holidays")
        if spec.required_daily and not records:
            raise ValueError(f"{name}: required dataset empty; update may be delayed")
        if dates is not None and any(r[spec.date] not in set(dates) for r in normalized):
            error = APIError if require_valuation else ValueError
            raise error(f"{name}: response outside requested scope")
        if codes is not None and any(r.get("Code") not in codes for r in normalized):
            raise ValueError(f"{name}: response outside requested security scope")
        normalized = quarantine_financial_periods(name, normalized, self.lake, key)
        try:
            assert_valid(name, normalized, self.lake)
        except ValueError as exc:
            if not require_valuation:
                raise
            raise APIError("Daily valuation failed data quality validation") from exc
        self.lake.state["derived_stale"] = True
        self.lake.state.pop("research_view_version", None)
        to_apply, selected = normalized, dates
        if name == "calendar":
            self._business = sorted(r["Date"] for r in normalized if r["HolDiv"] == "1")
            verified = getattr(self.lake, "_quality_index", None)
            if verified:
                # This already requested response also detects historical corrections.
                # The verified calendar covers every prior day, not just recent sessions.
                columns = {"Date", "HolDiv", "_row_hash", "_observed_at"}
                prior = {day: flag for part in verified["parts"].values()
                         if set(part.get("calendar_fields", ())) == columns
                         for day, flag in part["calendar"].items()}
                to_apply = [r for r in normalized if set(r) != columns
                            or prior.get(str(r["Date"])) != r["HolDiv"]]
                selected = {r["Date"] for r in to_apply}
        missing = self._replace(receipt, name, to_apply, dates=selected, codes=codes)
        scope = dates if dates is not None else {r[spec.date] for r in normalized}
        receipt.complete(normalized, scope, missing)
        entry = {
            "dataset": name,
            "params": params,
            "count": len(records),
            "observed_at": observed,
            "raw": raw_paths,
            "status": "complete",
        }
        self.lake.state["requests"][key] = entry
        if require_valuation:
            self.lake.state.get("valuation_daily_failures", {}).pop(params["date"], None)
        self.lake.save()
        self.lake.log({"event": "fetch_complete", **entry})
        return len(records)

    def calendar(self, start, end, refresh=False):
        self._business = None
        self.fetch("calendar", {"from": iso(start), "to": iso(end)}, refresh=refresh)
        if self._business is not None:
            return self._business
        import pyarrow.parquet as pq

        selected = []
        for path in self.lake.files("calendar"):
            selected.extend(
                r for r in pq.read_table(path).to_pylist() if iso(start) <= str(r["Date"]) <= iso(end)
            )
        return sorted(r["Date"] for r in selected if r["HolDiv"] == "1")

    def api_range(self, names, start, end, refresh=False, *, daily_valuation=False, skip_valuation=()):
        business_days = self.calendar(start, end, refresh=refresh)
        for name in names:
            if name == "calendar":
                continue
            # Financial statements / publication datasets can have non-business-day disclosures.
            target_days = (
                business_days
                if name in {"master", "prices", "indices", "valuation", "short_ratio"}
                else list(days(start, end))
            )
            if name == "investor_types":
                self.fetch(
                    name, {"from": iso(start), "to": iso(end)}, refresh=refresh, dates=set(days(start, end))
                )
                continue
            for day in target_days:
                params = {DATASETS[name].query_date: str(day)}
                if name != "valuation":
                    self.fetch(name, params, refresh=refresh, dates={day})
                elif str(day) not in skip_valuation:
                    if daily_valuation:
                        self.fetch_daily_valuation(day, refresh=refresh)
                    else:
                        self.fetch(name, params, refresh=refresh, dates={day}, require_valuation=True)

    def fetch_daily_valuation(self, day, *, refresh=True):
        day = iso(day)
        try:
            self.fetch("valuation", {"date": day}, refresh=refresh, dates={date.fromisoformat(day)},
                       require_valuation=True)
        except APIError as exc:
            self.lake.state.setdefault("valuation_daily_failures", {})[day] = {"at": now(), "reason": str(exc)}
            self.lake.save()
            self.lake.log({"event": "valuation_daily_unavailable", "date": day, "status": "degraded"})
            return False
        return True

    def bulk_catalog(self, names, start, end):
        catalog = {}
        for name in names:
            if name == "calendar" and start is not None:
                continue
            files = []
            query = {"endpoint": DATASETS[name].endpoint}
            if start is not None:
                query.update({"from": iso(start), "to": iso(end)})
            for page in self.client.pages("/bulk/list", query):
                files.extend(page["data"])
            if not files and DATASETS[name].required_daily:
                raise ValueError(f"No bulk files for {name}")
            keys = [f["Key"] for f in files]
            if len(keys) != len(set(keys)):
                raise ValueError(f"Duplicate bulk catalog keys for {name}")
            catalog[name] = files
        return catalog

    def bulk_pending(self, catalog, start, end, *, starts=None):
        starts = starts or {}
        pending = []
        for name, files in catalog.items():
            first_day = starts.get(name, start)
            for info in files:
                key = digest(canonical({"dataset": name, "key": info["Key"]}))
                previous = self.lake.state["bulk"].get(key)
                scope = bulk_dates(info["Key"])
                selected = {d for d in scope if iso(first_day) <= str(d) <= iso(end)} if scope else None
                first = str(min(selected)) if selected else iso(first_day)
                last = str(max(selected)) if selected else iso(end)
                fingerprint = {k: info[k] for k in ("Key", "LastModified", "Size")}
                if not (previous and previous["file"] == fingerprint
                        and previous["start"] <= first and previous["end"] >= last):
                    pending.append({"dataset": name, **fingerprint})
        return pending

    def bulk(self, names, start, end, max_files=10, deadline=None, *, catalog=None,
             restore_raw=None, payloads=None, starts=None, defer_valuation=False, prefetch_times=None):
        """Resume unchanged files using Key + LastModified + Size; refresh changed archives."""
        starts = starts or {}
        count = 0
        applied_scopes = {}
        valuation_deferred = False
        for name in names:
            if name == "calendar" and (catalog is None or name not in catalog):
                self.calendar(start, end, refresh=True)
                continue
            first_day = starts.get(name, start)
            spec = DATASETS[name]
            touched = set()
            files = (catalog if catalog is not None else self.bulk_catalog([name], start, end))[name]
            if not files and spec.required_daily:
                raise ValueError(f"No bulk files for {name}")
            # Older snapshots first; newer generated daily files win if scopes overlap.
            for info in sorted(files, key=lambda f: (f["LastModified"], f["Key"])):
                key = info["Key"]
                state_key = digest(canonical({"dataset": name, "key": key}))
                fingerprint = {k: info[k] for k in ("Key", "LastModified", "Size")}
                previous = self.lake.state["bulk"].get(state_key)
                raw_previous = self.lake.state.get("bulk_raw", {}).get(state_key) or previous
                file_scope = bulk_dates(key)
                requested_scope = (
                    {d for d in file_scope if iso(first_day) <= str(d) <= iso(end)} if file_scope else None
                )
                scope_start = str(min(requested_scope)) if requested_scope else iso(first_day)
                scope_end = str(max(requested_scope)) if requested_scope else iso(end)
                raw_known = bool(
                    raw_previous
                    and raw_previous["file"] == fingerprint
                )
                cached = bool(
                    previous
                    and previous["file"] == fingerprint
                    and previous["start"] <= scope_start
                    and previous["end"] >= scope_end
                )
                if cached and not (requested_scope and requested_scope & touched):
                    continue
                if not cached and (count >= max_files or (deadline and time.monotonic() >= deadline)):
                    return {"processed_files": count, "more_pending": True,
                            "applied_scopes": applied_scopes, "valuation_bulk_deferred": valuation_deferred}
                if raw_known and restore_raw:
                    restore_raw(raw_previous["raw"])
                raw_cached = bool(raw_known and (self.lake.root / raw_previous["raw"]).exists())
                observed = raw_previous["observed_at"] if raw_cached else now()
                started, received = (prefetch_times or {}).get((name,key), (now(),None))
                receipt = Receipt(self.lake, name, "cache" if raw_cached else "bulk",
                                  now() if raw_cached else started, file=fingerprint, scope=requested_scope)
                self.lake.log({"event": "bulk_started", "dataset": name, "key": key, "cached": cached})
                try:
                    payload = (
                        gzip.decompress((self.lake.root / raw_previous["raw"]).read_bytes())
                        if raw_cached
                        else payloads[(name, key)] if payloads and (name, key) in payloads
                        else self.client.download(key)
                    )
                    if raw_cached or (payloads and (name,key) in payloads and not received):
                        received = None
                    else:
                        received = received or now()
                except APIError:
                    if name != "valuation" or not defer_valuation:
                        raise
                    valuation_deferred = True
                    self.lake.log({"event": "valuation_bulk_unavailable", "status": "degraded"})
                    break
                # Preserve bytes before validation; malformed CSV remains available for inspection.
                raw_ref = self.lake.raw(name, payload, [], observed, kind="csv-gzip")
                receipt.page(raw_ref, received, digest(payload))
                self.lake.state.setdefault("bulk_raw", {})[state_key] = {
                    "file": fingerprint,
                    "raw": raw_ref,
                    "observed_at": observed,
                    "dataset": name,
                }
                self.lake.save()
                if len(payload) != info["Size"]:
                    raise ValueError(f"Bulk size mismatch for {name}")
                if (previous and previous["raw"] == raw_ref
                        and previous["start"] <= scope_start and previous["end"] >= scope_end
                        and not (requested_scope and requested_scope & touched)):
                    # Metadata-only regeneration: keep original row observation times.
                    self.lake.state["bulk"][state_key] = {**previous, "file": fingerprint}
                    receipt.identical()
                    self.lake.save()
                    count += 1
                    continue
                try:
                    reader = csv.DictReader(io.StringIO(gzip.decompress(payload).decode("utf-8-sig")))
                    records = list(reader)
                except (OSError, UnicodeError):
                    raise ValueError(f"Invalid gzip CSV for {name}") from None
                # A companion raw parquet retains every source row, as JSON, without type inference.
                self.lake.raw(name, canonical({"data": records, "file_key": key}), records, observed)
                if name == OPTIONS_225:
                    columns = reader.fieldnames or []
                    if not records or not OPTIONS_225_COLUMNS <= set(columns) or len(columns) != len(set(columns)):
                        raise ValueError("Options bulk CSV is empty or has an invalid column set")
                normalized = self._transform(normalize, name, records, observed)
                normalized = [r for r in normalized if iso(first_day) <= str(r[spec.date]) <= iso(end)]
                scope = bulk_dates(key)
                if scope is not None:
                    scope = {d for d in scope if iso(first_day) <= str(d) <= iso(end)}
                    if any(r[spec.date] not in scope for r in normalized):
                        raise ValueError(f"Bulk filename date disagrees with rows for {name}")
                else:
                    # Unknown filenames must not imply an authoritative deletion scope.
                    scope = {r[spec.date] for r in normalized}
                    self.lake.log({"event": "bulk_scope_inferred_from_rows", "dataset": name, "key": key})
                if name == "calendar" and {r["Date"] for r in normalized} != set(days(first_day, end)):
                    raise ValueError("Bulk calendar range is incomplete; do not infer holidays")
                if name == "valuation":
                    valid_dates = {r["Date"] for r in normalized if valid_million(r.get("MktCap"))}
                    if {r["Date"] for r in normalized} - valid_dates or not valid_dates:
                        if not defer_valuation:
                            raise ValueError("Valuation Bulk has dates without valid market capitalization")
                        valuation_deferred = True
                        self.lake.log({"event": "valuation_bulk_without_market_cap", "status": "degraded"})
                        break
                    # A partial month may omit sessions still present in the daily archive.
                    scope &= valid_dates
                normalized = quarantine_financial_periods(name, normalized, self.lake, state_key)
                assert_valid(name, normalized, self.lake)
                self.lake.state["derived_stale"] = True
                self.lake.state.pop("research_view_version", None)
                missing = self._replace(receipt, name, normalized, dates=scope)
                receipt.complete(normalized, scope, missing, status="applied" if received else "reused")
                if name == "valuation":
                    failures = self.lake.state.get("valuation_daily_failures", {})
                    for day in scope:
                        failures.pop(str(day), None)
                applied_scopes[name] = sorted(set(applied_scopes.get(name, [])) | {str(d) for d in scope})
                self.lake.state["bulk"][state_key] = {
                    "file": fingerprint,
                    "raw": raw_ref,
                    "count": len(normalized),
                    "dataset": name,
                    "start": scope_start,
                    "end": scope_end,
                    "observed_at": observed,
                }
                self.lake.save()
                print(
                    canonical(
                        {
                            "event": "bulk_file_complete",
                            "dataset": name,
                            "key": key,
                            "rows": len(normalized),
                            "reused_raw": raw_cached,
                        }
                    ).decode(),
                    flush=True,
                )
                touched.update(scope)
                if not cached:
                    count += 1
        return {"processed_files": count, "more_pending": False, "applied_scopes": applied_scopes,
                "valuation_bulk_deferred": valuation_deferred}

    def smoke(self, start, end, codes=("86970", "72030")):
        business = self.calendar(start, end, refresh=True)
        if not business:
            raise ValueError("Smoke range has no business days")
        counts = {}
        for security in codes:
            security = code(security)
            for name in ("master", "prices", "financials"):
                if name == "master":
                    params = {"code": security, "date": str(business[-1])}
                    scope = {business[-1]}
                elif name == "prices":
                    params = {"code": security, "from": iso(start), "to": iso(end)}
                    scope = set(business)
                else:
                    # Summary supports code or date, not from/to. Fetch all allowed history for two stocks.
                    params, scope = {"code": security}, None
                n = self.fetch(name, params, refresh=True, dates=scope, codes={security})
                counts[f"{name}:{security}"] = n
                if not n:
                    raise ValueError(f"Smoke expected non-empty {name}:{security}")
        return counts

