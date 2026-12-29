"""Metadata-first market updates; validate pinned partitions and defer historical Raw.

All R2 writes use Storage's pinned manifest and optimistic lock. The probe and
shadow modes never publish. No task dispatch or scheduler is created here.
"""

import gzip
import json
import os
import shutil
import time
from calendar import monthrange
from datetime import date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import DATASETS, DEFAULT_DATASETS, INCREMENTAL_DATASETS, OPTIONS_225
from .client import APIError
from .lake import Lake, atomic, canonical, digest, iso, now
from .pipeline import Pipeline, bulk_dates, days
from .meter import Meter, get
from .vintage import repeat_evidence
from . import integrity, partial_quality
from .reference_delta import CACHE as PRICE_INDEX, REFERENCE, refresh_references, reconcile_prices
from .research import MATERIALIZED, build as build_research, connect, derived_stale


def build(lake):
    return build_research(lake, virtual=True)


def data_signature(files):
    return digest(canonical({p: h for p, h in files.items()
                             if p.startswith(("clean/", "research/", "quarantine/", "references/"))}))


# SHA-256 of [Key, LastModified, Size] for the schema-only reissues. The
# three changed CSVs below are deliberately absent. No raw prices in this list.
REISSUES = frozenset(Path(__file__).with_name("reissue_20261228.sha256").read_text("ascii").splitlines())
RIGHTS_CORRECTIONS = {
    "b01db36f084458e3be909967517354657d40210b3e27021a0dd2994165c8198d": ("87370", "2017-05-18"),
    "87d72ef3d45e119f815c6fd5f22bc8d03e0794365707e3eb1407d119f7090203": ("87370", "2018-07-23"),
    "4ba259e1b934b1c53d50c0170aa6b15308ef7639c9796ea3e318394e12224115": ("32440", "2018-09-26"),
}


def reissue_fingerprint(info):
    return digest(canonical([info["Key"], info["LastModified"], int(info["Size"])]))


def retain_december_archives(catalog, lake, files, start, end):
    """Keep verified inputs across the 2026-12-28 schema-only Bulk reissues.

    Do not mark unseen bytes as downloaded. Later corrections and missing
    coverage must still pass through the normal acquisition path.
    """
    retained = {}
    for name in ("prices", "margin"):
        for i, info in enumerate(catalog.get(name, [])):
            if reissue_fingerprint(info) not in REISSUES:
                continue
            scope = bulk_dates(info["Key"])
            if not scope:
                continue
            key = digest(canonical({"dataset": name, "key": info["Key"]}))
            old = lake.state["bulk"].get(key)
            if (not old or old["raw"] not in files or old["file"]["LastModified"] >= info["LastModified"]
                    or f"clean/{name}/{str(min(scope))[:7]}.parquet" not in files
                    or old["start"] > max(start, str(min(scope))) or old["end"] < min(end, str(max(scope)))):
                continue
            catalog[name][i] = old["file"]
            retained[name] = retained.get(name, 0) + 1
    return retained


def price_reference_work(lake, price_work):
    """Narrow only the three byte-verified rights corrections, never ordinary revisions."""
    scopes, corrections = [], []
    for item in price_work:
        scope = bulk_dates(item["Key"])
        if item["LastModified"] in {"2026-12-28T03:26:40+00:00", "2026-12-28T03:26:46+00:00"}:
            key = digest(canonical({"dataset": "prices", "key": item["Key"]}))
            entry = lake.state["bulk"][key]
            correction = RIGHTS_CORRECTIONS.get(Path(entry["raw"]).name.split(".")[0])
            if correction and scope and date.fromisoformat(correction[1]) in scope:
                corrections.append(correction)
                continue
        scopes.append(scope)
    return scopes, corrections


def calendar_probe(client, start, end):
    rows = []
    for page in client.pages("/markets/calendar", {"from": iso(start), "to": iso(end)}):
        rows.extend(page["data"])
    if {iso(r["Date"]) for r in rows} != {str(d) for d in days(start, end)}:
        raise ValueError("Calendar range is incomplete; do not infer holidays")
    return {iso(r["Date"]): str(r["HolDiv"]) for r in rows}


def observed_days(lake, previous, business, failures, latest, end):
    """Load changed months only, substituting them for the verified prior day sets."""
    full = bool(lake.storage.full_reason)
    result = {}
    con = connect(lake)
    try:
        for name in ("master", "prices", "indices", "valuation", "short_ratio"):
            target = set(business)
            names = {name}
            source = f'"{name}"'
            condition = ""
            if name == "valuation":
                names.add("prices")
                source = "market_caps"
                condition = " AND market_cap_net_yen>0"
                target.update(failures)
            changed = {Path(p).stem for p in lake.touched if p.split("/")[1] in names}
            found = {d for d in previous.get(name, ()) if d[:7] not in changed}
            if full or changed:
                # The cross-dataset dependencies for these months were restored first.
                rows = con.execute(f"SELECT DISTINCT Date FROM {source} WHERE Date BETWEEN ? AND ?"
                                   + condition, [min(target, default=latest), end]).fetchall()
                found.update(str(r[0]) for r in rows if full or str(r[0])[:7] in changed)
            result[name] = target - found
    finally:
        con.close()
    result["valuation"].update(failures)
    return result


class DailyUpdate:
    def __init__(self, storage, client, today, *, end=None, maximum=500, mode="publish", jst_hour=4,
                 require_established=False):
        if mode not in {"publish", "shadow", "probe"}:
            raise ValueError("Invalid incremental update mode")
        self.storage, self.client = storage, client
        self.root, self.today = storage.root, date.fromisoformat(iso(today))
        self.end = iso(end) if end is not None else str(self.today - timedelta(days=1))
        self.maximum, self.mode = maximum, mode
        self.require_established = require_established
        self.options_due = str(self.today - timedelta(days=1 if jst_hour >= 3 else 2))
        self.final_financial_end = str(self.today - timedelta(days=1 if jst_hour >= 1 else 2))
        self.evening_financial_day = str(self.today) if jst_hour >= 19 else None
        self.result = {"started_at": now(), "mode": mode, "status": "running", "timings": {}}
        self.materialized = False
        self.baseline = None
        self.publishing = False
        self.first_migration = False

    def record(self):
        atomic(self.root / "reports/incremental-update.json", canonical(self.result))
        atomic(self.root / "last-run.json", canonical({"at": now(), "mode": "incremental",
               "status": self.result["status"], "exit_code": 0 if self.result["status"] in
               {"succeeded", "unchanged", "probed", "shadow_passed"} else 1}))
        print(json.dumps({k: self.result.get(k) for k in (
            "mode", "status", "timings", "restore_mode", "full_reason", "quality_reuse",
            "total_seconds", "measurement_saved", "paper_status")}), flush=True)

    def paper(self, marker):
        if self.mode != "publish":
            return
        try:
            from .paper_market import publish
            phase = "evening" if self.evening_financial_day else "morning"
            self.result["paper_dataset"] = publish(self.storage, marker, self.end, phase, expected=self.result["expected_session"])
            self.result["paper_status"] = self.result["paper_dataset"]["status"]
        except Exception as exc:
            self.result["paper_status"] = "failed"
            self.result["paper_error"] = type(exc).__name__
            print("::warning::Derived market dataset unavailable. Source market unchanged.", flush=True)

    def run(self):
        started = time.monotonic()
        meter = self.storage.meter = Meter()
        partial = {}
        try:
            self.baseline = self.storage.open_snapshot()
            required = {"state.json", "reports/latest.json"}

            if not required <= set(self.baseline["files"]):
                raise ValueError("Existing verified market snapshot required")
            self.storage.restore(sorted(required))
            lake = Lake(self.root)
            if lake.state.get("research_view_version") == 1:
                self.storage.restore(["research/build.json"])
            if not lake.state.get("smoke_passed"):
                raise ValueError("Existing smoke acceptance required")
            previous_report = json.loads((self.root / "reports/latest.json").read_text())
            if self.require_established and not all(
                previous_report["inventory"].get(name, {}).get("rows", 0) > 0
                for name in INCREMENTAL_DATASETS
            ):
                raise ValueError("Existing verified market inventory required")
            end = self.end
            start_year = self.today.year - 10
            start_day = min(self.today.day, monthrange(start_year, self.today.month)[1])
            start = self.today.replace(year=start_year, day=start_day).isoformat()
            previous = lake.state.get("incremental_update", {})
            self.first_migration = not previous.get("version")
            latest = previous_report.get("inventory", {}).get("prices", {}).get("end")
            if not latest or latest == "None" or latest > end:
                raise ValueError("Previous price inventory unavailable or ahead of target")
            options_latest = previous_report["inventory"].get(OPTIONS_225, {}).get("end")
            calendar_start = min(latest, options_latest) if options_latest not in (None, "None") else latest
            recent_calendar = calendar_probe(self.client, calendar_start, end)
            business = sorted(d for d, div in recent_calendar.items() if d >= latest and div == "1")
            expected = business[-1] if business else latest
            closed_financials = dict(previous.get("closed_financials", {}))
            financial_days = []
            for day in sorted(d for d in recent_calendar if d > expected):
                if day == self.evening_financial_day:
                    earliest = f"{day}T18:00:00+09:00"
                elif day <= self.final_financial_end:
                    following = date.fromisoformat(day) + timedelta(days=1)
                    earliest = f"{following}T00:30:00+09:00"
                else:
                    continue
                observed = closed_financials.get(day)
                if not observed or datetime.fromisoformat(observed) < datetime.fromisoformat(earliest):
                    financial_days.append(day)
            pipe = Pipeline(self.client, lake)
            pipe.meter = meter
            catalog = pipe.bulk_catalog(tuple(name for name in DEFAULT_DATASETS if name != "valuation"), start, end)
            try:
                catalog.update(pipe.bulk_catalog(("valuation",), start, end))
            except APIError:
                catalog["valuation"] = []
                self.result["valuation_catalog_deferred"] = True
            options_catalog = pipe.bulk_catalog((OPTIONS_225,), None, None)[OPTIONS_225]
            options_files = []
            for item in options_catalog:
                scope = bulk_dates(item["Key"])
                if scope is None:
                    raise ValueError("Unknown options bulk date format")
                first, last = str(min(scope)), str(max(scope))
                if first <= end:
                    options_files.append((first, min(last, end), item))
            if not options_files:
                raise ValueError("No options bulk files for target")
            options_start = min(first for first, _, _ in options_files)
            listed_through = max(last for _, last, _ in options_files)
            catalog[OPTIONS_225] = [item for _, _, item in options_files]
            starts = {OPTIONS_225: options_start}
            source_catalog = catalog
            catalog = {name: list(items) for name, items in source_catalog.items()}
            self.result["retained_december_archives"] = retain_december_archives(
                catalog, lake, self.baseline["files"], start, end)
            pending = pipe.bulk_pending(catalog, start, end, starts=starts)
            self.result.update({"start": start, "end": end, "expected_session": expected,
                                "catalog_files": sum(map(len, catalog.values())),
                                "datasets_checked": len(catalog) + 1,
                                "pending_files": len(pending), "planned_files": pending,
                                OPTIONS_225: {
                                    "catalog_start": options_start, "listed_through": listed_through,
                                    "publication_due_through": min(self.options_due, end),
                                    "pending_sessions": sorted(d for d, div in recent_calendar.items()
                                        if div in {"1", "2"} and listed_through < d <= end),
                                }})
            self.result["timings"]["preflight"] = time.monotonic() - started
            valuation_failures = lake.state.get("valuation_daily_failures", {})
            recent_start = str(date.fromisoformat(expected) - timedelta(days=14))
            recent_failures = {day for day in valuation_failures if recent_start <= day <= expected}
            fresh = all(previous_report.get("inventory", {}).get(n, {}).get("end", "") >= expected
                        for n in ("master", "prices", "indices", "valuation", "short_ratio")) and not recent_failures
            quality = (previous_report.get("errors") == 0
                       and previous_report.get("core_coverage_complete",
                                               previous_report.get("coverage_complete")) is True)
            verified = (previous.get("data_signature") == data_signature(self.baseline["files"])
                        and previous.get("quality_sha") == digest((self.root / "reports/latest.json").read_bytes())
                        and not derived_stale(lake) and not lake.state.get("incremental_pending"))
            audit = integrity.plan(self.baseline["files"], self.baseline.get("integrity"), self.today)
            audit_due = audit.due
            self.result["integrity_audit_due"] = audit_due
            self.result["raw_audit_due"] = audit.raw
            self.result["preflight_checks"] = {
                "fresh": fresh, "quality": quality,
                "data_signature_matches": previous.get("data_signature") == data_signature(
                    self.baseline["files"]),
                "quality_sha_matches": previous.get("quality_sha") == digest(
                    (self.root / "reports/latest.json").read_bytes()),
                "derived_stale": derived_stale(lake),
                "incremental_pending": bool(lake.state.get("incremental_pending")),
            }
            print(json.dumps({"event": "incremental_preflight", "pending_files": len(pending),
                              "audit_due": audit_due, **self.result["preflight_checks"]}), flush=True)
            prefetched, content_unchanged = {}, False
            prefetch_times, repeats = {}, []
            # A regenerated archive can have a new timestamp but identical source bytes.
            # Check small, already-applied candidates before restoring gigabytes of Clean.
            if (pending and len(pending) <= self.maximum and fresh and quality and verified
                    and not audit_due and self.mode != "shadow"
                    and sum(p["Size"] for p in pending) <= 10_000_000):
                candidates = []
                for info in pending:
                    state_key = digest(canonical({"dataset": info["dataset"], "key": info["Key"]}))
                    prior = lake.state["bulk"].get(state_key)
                    scope = bulk_dates(info["Key"])
                    selected = sorted(str(d) for d in (scope or ()) if starts.get(info["dataset"], start) <= str(d) <= end)
                    if (not prior or prior["raw"] not in self.baseline["files"] or not selected
                            or prior["start"] > selected[0] or prior["end"] < selected[-1]):
                        break
                    candidates.append((info, prior))
                if len(candidates) == len(pending):
                    stage = time.monotonic()
                    content_unchanged = True
                    for info, prior in candidates:
                        try:
                            started_request = now()
                            payload = self.client.download(info["Key"])
                            received = now()
                            prefetch_times[(info["dataset"], info["Key"])] = started_request, received
                        except APIError:
                            if info["dataset"] != "valuation":
                                raise
                            content_unchanged = False
                            break
                        prefetched[(info["dataset"], info["Key"])] = payload
                        same = (len(payload) == info["Size"] and digest(payload)
                                == (self.root / prior["raw"]).name.split(".")[0])
                        exact = same
                        if same:
                            same = lake.raw(info["dataset"], payload, [], prior["observed_at"],
                                            kind="csv-gzip") == prior["raw"]
                        elif len(payload) == info["Size"]:
                            try:
                                csv_bytes = gzip.decompress(payload)
                                saved = self.storage.restore_file(prior["raw"]).read_bytes()
                                same = digest(csv_bytes) == digest(gzip.decompress(gzip.decompress(saved)))
                            except (OSError, EOFError):
                                # Let normal acquisition retain and reject invalid source bytes.
                                same = False
                        content_unchanged = content_unchanged and same
                        if same:
                            repeats.append(dict(dataset=info["dataset"], file={k:info[k] for k in
                                                ("Key","LastModified","Size")}, started_at=started_request,
                                                received_at=received, payload_sha256=digest(payload),
                                                prior_raw=prior["raw"], kind="identical" if exact else "repacked"))
                    self.result["content_probe"] = {"files": len(prefetched),
                        "bytes": sum(map(len, prefetched.values())), "unchanged": content_unchanged}
                    self.result["timings"]["content_probe"] = time.monotonic() - stage
                    print(json.dumps({"event": "incremental_content_probe",
                                      **self.result["content_probe"]}), flush=True)
            if self.mode == "probe":
                self.result["status"] = "probed"
                return self.result
            if ((not pending or content_unchanged) and not financial_days
                    and fresh and quality and verified and not audit_due):
                if saved_options := previous_report.get(OPTIONS_225):
                    summary = {k: v for k, v in saved_options.items() if k != "pending_sessions"}
                    self.result[OPTIONS_225].update(summary)
                self.result.update({"status": "unchanged", "validation": "reused_verified_snapshot",
                                    "last_full_quality_at": previous_report["generated_at"],
                                    "valuation_degraded": previous_report.get("valuation_degraded", False)})
                if self.mode == "publish" and repeats:
                    repeat_evidence(self.storage, self.baseline["snapshot"], repeats)
                self.result["restore_mode"] = "metadata"
                self.paper(self.baseline)
                return self.result

            stage = time.monotonic()
            base = self.baseline["files"]
            self.storage.ensure(p for p in ("reports/incremental-update.json", "last-run.json")
                                if (self.root / p).is_file())
            self.storage.ensure([partial_quality.CACHE, PRICE_INDEX, "research/build.json"])
            cached = partial_quality.valid(lake, base)
            reason = None
            if audit_due:
                reason = "weekly_integrity"
            elif self.mode == "shadow":
                reason = "shadow_comparison"
            elif not cached or not lake.state.get("research_view_version") or self.first_migration:
                reason = "bootstrap_or_rules_changed"
            elif not quality or not all(self.result["preflight_checks"][k] for k in (
                    "data_signature_matches", "quality_sha_matches")) or derived_stale(lake):
                raise ValueError("Unverified baseline, explicit repair required")
            self.result["audit"] = integrity.verify(self.storage, audit)
            self.storage.begin_update(reason)
            self.result.update(restore_mode="full" if reason else "partial", full_reason=reason)
            if reason:
                self.storage.ensure(p for p in base if not p.startswith("raw/") and p not in MATERIALIZED)
            else:
                self.storage.ensure(p for p in base if p.startswith("quarantine/"))
            self.storage.replace_files([
                                       "reports/latest.md", partial_quality.CACHE_PATH,
                                       *(f"reports/catalog-{n}.json" for n in source_catalog)])
            self.materialized = True
            self.result["timings"]["restore"] = time.monotonic() - stage
            stage = time.monotonic()
            before = previous_report["inventory"]
            self.result["timings"]["before_inventory"] = time.monotonic() - stage
            baseline_clean = self.root.parent / (self.root.name + "-shadow-baseline")
            compare_before_publication = (self.mode == "shadow" or self.first_migration
                                          or options_latest in (None, "None"))
            if compare_before_publication:
                for path in (self.root / "clean").rglob("*.parquet"):
                    target = baseline_clean / path.relative_to(self.root / "clean")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.unlink(missing_ok=True)
                    try:
                        os.link(path, target)
                    except OSError:
                        shutil.copyfile(path, target)
            atomic(self.root / ".daily-baseline.json", canonical(self.baseline))
            lake.storage = self.storage
            prior_days = {} if reason else partial_quality.days(lake)
            pipe = Pipeline(self.client, lake)
            pipe.meter = meter
            lake.state["planned_scope"] = {"mode": "incremental", "start": start, "end": end,
                                            "datasets": list(INCREMENTAL_DATASETS),
                                            OPTIONS_225: {"start": options_start, "end": end,
                                                          "listed_through": listed_through}}
            lake.save()
            stage = time.monotonic()
            for name, files in source_catalog.items():
                atomic(self.root / f"reports/catalog-{name}.json", canonical(files))
            outcome = pipe.bulk(INCREMENTAL_DATASETS, start, end, max_files=self.maximum,
                                catalog=catalog, restore_raw=self.storage.restore_file,
                                payloads=prefetched, starts=starts, defer_valuation=True,
                                prefetch_times=prefetch_times)
            self.result.update(outcome)
            # Monthly bulk data can start before the rolling API entitlement date.
            # Use the official full calendar CSV for just that older edge.
            first_calendar_day = before["calendar"]["start"]
            if options_start < start and first_calendar_day in ("None", None):
                first_calendar_day = start
            if options_start < start and options_start < first_calendar_day:
                calendar_catalog = pipe.bulk_catalog(("calendar",), None, None)
                previous_day = str(date.fromisoformat(start) - timedelta(days=1))
                pipe.bulk(("calendar",), options_start, previous_day, max_files=1,
                          catalog=calendar_catalog, restore_raw=self.storage.restore_file)
            if outcome["more_pending"]:
                raise ValueError("Bulk update incomplete; pending work retained for the next run")
            # CSV arrival isn't proof of daily completeness. Patch only missing sessions.
            price_days = []
            applied_scopes = outcome["applied_scopes"]
            for day in financial_days:
                pipe.fetch("financials", {"date": day}, refresh=True, dates={date.fromisoformat(day)})
                closed_financials[day] = now()
                applied_scopes["financials"] = sorted(set(applied_scopes.get("financials", [])) | {day})
            self.storage.ensure(partial_quality.dependencies(base, lake.touched))
            retry_days = recent_failures & lake.state.get("valuation_daily_failures", {}).keys()
            for name, needed in observed_days(lake, prior_days, business, retry_days, latest, end).items():
                for day in sorted(needed):
                    if name == "valuation":
                        if not pipe.fetch_daily_valuation(day):
                            continue
                    else:
                        pipe.fetch(name, {"date": day}, refresh=True, dates={date.fromisoformat(day)})
                    applied_scopes[name] = sorted(set(applied_scopes.get(name, [])) | {day})
                    if name == "prices":
                        price_days.append(date.fromisoformat(day))
            self.storage.ensure(partial_quality.dependencies(base, lake.touched))
            self.result["timings"]["acquire"] = time.monotonic() - stage
            price_work = [p for p in pending if p["dataset"] == "prices"]
            partial = dict(files=base, restore=self.storage.ensure, audit=bool(reason),
                           dirty={Path(p).stem for p in lake.touched if p.startswith("clean/prices/")})
            if price_work or price_days or REFERENCE not in base:
                self.storage.replace_files([REFERENCE])
                scopes, corrections = price_reference_work(lake, price_work)
                dates = price_days + [d for scope in scopes if scope for d in scope if start <= str(d) <= end]
                reference_start = str(min(dates) - timedelta(days=7)) if dates else str(
                    date.fromisoformat(latest) - timedelta(days=35))
                refresh_references(self.client, lake, max(start, reference_start), end, corrections, partial=partial)
            stage = time.monotonic()
            with meter.timed("transform_s"):
                build(lake)
            self.result["timings"]["build"] = time.monotonic() - stage
            adjustment_started = time.monotonic()
            with meter.timed("quality_s"):
                reconciliation = reconcile_prices(lake, self.root / REFERENCE, partial=partial)
            self._record_references(partial)
            if reconciliation.get("checked", 0) == 0 or reconciliation.get("mismatches"):
                raise ValueError("Adjustment reconciliation must have checked references")
            self.result["timings"]["reconcile_prices"] = time.monotonic() - adjustment_started
            profile = self.result["quality_profile"] = {}
            with meter.timed("quality_s"):
                quality_result = partial_quality.check(lake, base, full=bool(reason), timings=profile)
            self.result.update(quality_reuse=profile["files_reused"], recomputed=sorted(lake.touched))
            if quality_result["errors"] or not quality_result.get("core_coverage_complete") or (
                quality_result.get("freshness", {}).get("delayed")
            ):
                raise ValueError("Market quality, coverage or freshness validation failed")
            self.result[OPTIONS_225].update(quality_result[OPTIONS_225])
            self.result.update({"reconciliation": reconciliation, "before_inventory": before,
                                "inventory": quality_result["inventory"],
                                "quality_errors": quality_result["errors"],
                                "valuation_degraded": quality_result["valuation_degraded"],
                                "valuation_daily_failures": quality_result["valuation_daily_failures"]})
            self.result["timings"]["build_validate"] = time.monotonic() - stage
            if compare_before_publication:
                self.result["semantic_comparison"] = compare_clean(
                    baseline_clean, self.root / "clean", applied_scopes)
            files = self.storage.files()
            lake.state["incremental_update"] = {
                "version": 1, "completed_at": now(), "end": end,
                "data_signature": data_signature(files),
                "quality_sha": digest((self.root / "reports/latest.json").read_bytes()),
                # Legacy readers must never treat a Clean-only audit as full Raw verification.
                "full_integrity_at": now() if audit.raw else previous.get("full_integrity_at"),
                "closed_financials": closed_financials,
            }
            lake.state.pop("incremental_pending", None)
            lake.save()
            if self.mode == "shadow":
                self.result["status"] = "shadow_passed"
            else:
                stage = time.monotonic()
                self.storage.replace_files(["reports/incremental-update.json", "last-run.json"])
                self.result["status"] = "succeeded"
                self.record()
                self.publishing = True
                self.storage.push()
                self.result["push"] = dict(self.storage.metrics)
                self.verify_publication()
                self.paper(json.loads(self.storage.marker.read_bytes()))
                self.result["timings"]["publish"] = time.monotonic() - stage
            return self.result
        except Exception as exc:
            self.result.update({"status": "failed", "error_type": type(exc).__name__,
                                "error": str(exc) if isinstance(exc, (ValueError, RuntimeError)) else
                                "See sanitized acquisition logs"})
            # Retain validated per-file progress and failed Raw, like the legacy workflow.
            # Rebuild first so an old Research table can never masquerade as current.
            if (self.materialized and self.mode == "publish" and not self.publishing
                    and not self.first_migration):
                try:
                    self.storage.checkpoint()
                    self.result["failed_checkpoint"] = "persisted"
                except Exception as checkpoint_error:
                    self.result["failed_checkpoint"] = type(checkpoint_error).__name__
            raise
        finally:
            self._record_references(partial)
            self.result["total_seconds"] = time.monotonic() - started
            self.result["download"] = getattr(self.storage, "download_metrics", None) or (
                self.storage.metrics if self.storage.metrics.get("operation") == "pull" else
                self.result.get("download", {}))
            self.result["manifest_bytes"] = getattr(self.storage, "manifest_bytes", 0)
            self.storage.meter = None
            if self.mode == "publish" and self.baseline:
                try:
                    meter.save(self)
                except Exception:
                    # Telemetry failure cannot roll back an accepted publication.
                    self.result["measurement_saved"] = False
                else:
                    self.result["measurement_saved"] = True
            self.record()

    def _record_references(self, partial):
        # Never copy the event index, keys, callables or scope into telemetry.
        if "reference_rebuild" in partial or "reference_months_checked" in partial:
            self.result["reference_rebuild"] = partial.get("reference_rebuild", "incremental")
            for key in ("reference_months_checked", "reference_months_reused"):
                if key in partial:
                    self.result[key] = partial[key]
        if "reference_months_checked" in partial:
            self.result["reference_reused"] = partial.get("reference_reused", False)

    def verify_publication(self):
        response, published = get(self.storage, "latest.json")
        remote = json.loads(published)
        marker = json.loads(self.storage.marker.read_text())
        if (digest(published) != marker["snapshot"] or remote["files"] != marker["files"]
                or response["ETag"] != marker["etag"]
                or remote.get("history") != marker.get("history")):
            raise ValueError("Published snapshot changed")
        if any(remote["files"].get(p) != sha for p, sha in self.baseline["files"].items()
               if p.startswith("raw/")):
            raise ValueError("Previous Raw snapshot changed")
        prices = max(p for p in remote["files"] if p.startswith("clean/prices/") and p.endswith(".parquet"))
        options = sorted(p for p in remote["files"] if p.startswith(f"clean/{OPTIONS_225}/")
                         and p.endswith(".parquet"))
        if not options:
            raise ValueError("Options Clean files missing from published manifest")
        checked, transferred = {}, 0
        selected = dict.fromkeys((prices, options[0], options[-1]))
        for path in selected:
            if not self.storage.full_reason and path not in self.storage.changed:
                continue
            body = get(self.storage, "blobs/" + remote["files"][path])[1]
            if digest(body) != remote["files"][path]:
                raise ValueError(f"Published checksum mismatch: {path}")
            rows = pq.read_table(pa.BufferReader(body)).num_rows
            if not rows:
                raise ValueError(f"Published Parquet is empty: {path}")
            checked[path] = rows
            transferred += len(body)
        self.result["published_parquet_rows"] = checked
        self.result["publication_verification_bytes"] = transferred
        self.result["published_snapshot"] = "passed"


def compare_clean(before, after, applied_scopes=None):
    """Require unchanged business rows outside the source scopes actually replaced."""
    import duckdb

    output = {}
    con = duckdb.connect(config={"threads": 4, "memory_limit": "4GB"})
    try:
        for name in INCREMENTAL_DATASETS:
            paths = list((before / name).glob("*.parquet")) + list((after / name).glob("*.parquet"))
            if not paths:
                continue
            con.execute("CREATE OR REPLACE VIEW compared AS SELECT * FROM read_parquet("
                        + "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in paths)
                        + "],union_by_name=true,filename=true)")
            omit = {"_row_hash", "_observed_at", "filename"}
            if name == "prices":
                omit.update({"AdjO", "AdjH", "AdjL", "AdjC", "AdjVo",
                             "_mktcap_row_hash", "_mktcap_observed_at"})
            fields = sorted(r[0] for r in con.execute("DESCRIBE compared").fetchall() if r[0] not in omit)
            quoted = ",".join('"' + f.replace('"', '""') + '"' for f in fields)
            rows = con.execute("SELECT starts_with(filename,?),count(*),bit_xor(hash(" + quoted
                               + ")) FROM compared GROUP BY 1", [str(before)]).fetchall()
            versions = {r[0]: (r[1], r[2]) for r in rows}
            match = versions.get(True, (0, 0)) == versions.get(False, (0, 0))
            scopes = sorted((applied_scopes or {}).get(name, []))
            untouched_match = match
            if scopes:
                placeholders = ",".join("?" for _ in scopes)
                rows = con.execute("SELECT starts_with(filename,?),count(*),bit_xor(hash(" + quoted
                                   + f')) FROM compared WHERE "{DATASETS[name].date}" NOT IN ('
                                   + placeholders + ") GROUP BY 1", [str(before), *scopes]).fetchall()
                untouched = {r[0]: (r[1], r[2]) for r in rows}
                untouched_match = untouched.get(True, (0, 0)) == untouched.get(False, (0, 0))
            output[name] = {"equal": match, "untouched_equal": untouched_match,
                            "applied_dates": scopes, "before": versions.get(True),
                            "after": versions.get(False)}
        differences = [n for n, item in output.items() if not item["untouched_equal"] and n != "calendar"]
        if differences:
            raise ValueError("Shadow business rows differ: " + ",".join(differences))
    finally:
        con.close()
    return output

