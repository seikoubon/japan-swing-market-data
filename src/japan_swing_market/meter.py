"""One private aggregate per daily attempt. No listing, signed URLs or response contents."""

import gzip
import json
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from threading import Lock

from .lake import canonical, digest, now


def activity(result, *, private=False):
    """An allowlist shared by the public completion signal and private transfer record."""
    summary = {}
    for key, choices in (
        ("paper_status", ("published", "unchanged", "disabled", "failed")),
        ("reference_rebuild", ("audit", "version", "initialize", "incremental")),
        ("restore_mode", ("metadata", "full", "partial")),
        ("full_reason", ("weekly_integrity", "shadow_comparison", "bootstrap_or_rules_changed")),
    ):
        if key in result and result[key] is not None:
            if type(result[key]) is not str or result[key] not in choices:
                raise ValueError("Unknown operational status")
            summary[key] = result[key]
    if "reference_reused" in result:
        if type(result["reference_reused"]) is not bool:
            raise ValueError("Invalid reuse indicator")
        summary["reference_reused"] = result["reference_reused"]

    def count(source, key, name, upper=1_000_000):
        if key in source:
            value = source[key]
            if type(value) is not int or not 0 <= value <= upper:
                raise ValueError("Invalid operational counter")
            summary[name] = value

    for key in ("reference_months_checked", "reference_months_reused"):
        count(result, key, key, 12000)
    for key in ("files_scanned", "files_reused"):
        count(result.get("quality_profile", {}), key, "quality_" + key)
    paper = result.get("paper_dataset", {})
    if paper and (paper.get("status") != summary.get("paper_status") or "paper_status" not in summary):
        raise ValueError("Inconsistent publication status")
    count(paper, "files", "paper_files")
    if private:
        for key in ("rows", "data_bytes", "copied_data_bytes", "bytes_written"):
            count(paper, key, "paper_" + key, 2**63 - 1)
    return summary


def get(storage, key):
    meter = getattr(storage, "meter", None)
    with meter.transfer("get") if meter else nullcontext():
        response = storage.s3.get_object(Bucket=storage.bucket, Key=storage.key(key))
        try:
            data = response["Body"].read()
        finally:
            response["Body"].close()
        if meter:
            meter.count("read", key, len(data))
        return response, data


def put(storage, key, data, **condition):
    meter = getattr(storage, "meter", None)
    with meter.transfer("put") if meter else nullcontext():
        response = storage.s3.put_object(Bucket=storage.bucket, Key=storage.key(key), Body=data, **condition)
        if meter:
            meter.count("write", key, len(data), create=condition.get("IfNoneMatch") == "*")
        return response


class Meter:
    def __init__(self):
        self.started_cpu = time.process_time()
        self.lock = Lock()
        self.traffic = Counter(
            read_files=0,
            read_bytes=0,
            write_files=0,
            write_bytes=0,
            get_attempts=0,
            put_attempts=0,
            busy_s=0.0,
        )
        self.active = 0
        self.additions = Counter(
            receipt_bytes=0,
            correction_index_bytes=0,
            baseline_bytes=0,
            repeat_bytes=0,
            confirmed_new_bytes=0,
            latest_net_bytes=0,
        )
        self.latest = None
        self.category = Counter()
        self.top = []
        self.logical = {}
        self.history = {}
        self.datasets = set()
        self.requested = set()
        self.clock = Counter(transform_s=0.0, quality_s=0.0)

    @contextmanager
    def timed(self, label):
        # Short transforms can be below the Windows monotonic clock resolution.
        started = time.perf_counter()
        try:
            yield
        finally:
            self.clock[label] += time.perf_counter() - started

    @contextmanager
    def transfer(self, op):
        """Union of overlapping requests, including body reads and retries inside the SDK."""
        with self.lock:
            if self.active == 0:
                self.started = time.monotonic()
            self.active += 1
            self.traffic[op + "_attempts"] += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1
                if self.active == 0:
                    self.traffic["busy_s"] += time.monotonic() - self.started

    def count(self, op, key, size, *, create=False):
        with self.lock:
            self.traffic[op + "_files"] += 1
            self.traffic[op + "_bytes"] += size
            if op == "read":
                if key == "latest.json" and self.latest is None:
                    self.latest = size
                return
            logical = self.logical.get(key, key)
            kind = logical.split("/", 1)[0]
            if key in self.history:
                kind = "history"
                self.additions.update(self.history[key])
            elif key.startswith("history/repeats/"):
                self.additions["repeat_bytes"] += size
            elif key == "latest.json" and self.latest is not None:
                self.additions["latest_net_bytes"] = size - self.latest
            elif logical.startswith("clean/"):
                self.datasets.add(logical.split("/")[1])
            if create:
                self.additions["confirmed_new_bytes"] += size
            self.category[kind] += size
            self.top = sorted([*self.top, (size, logical)], reverse=True)[:10]

    def save(self, job):
        """Exclude this single put and verification get to avoid a self-referential size."""
        result = job.result
        traffic = dict(self.traffic)
        # Objects outside the current snapshot may already exist. Don't claim an exact net change.
        maximum = traffic["write_bytes"]
        if "latest.json" in self.category:
            maximum -= self.latest or 0
        why = job.storage.full_reason
        months = {}
        for path in sorted(self.requested):
            if path.startswith("clean/") and path.endswith(".parquet"):
                _, dataset, month = path.split("/", 2)
                months.setdefault(dataset, []).append(month[:-8])
        system_peak = None
        try:
            import resource
            import sys

            if sys.platform.startswith("linux"):
                system_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        except (ImportError, OSError):
            pass
        mode = "full" if why else "partial" if job.storage.incremental else "preflight"
        measurement = dict(
            schema=1,
            started_at=result["started_at"],
            finished_at=now(),
            end=job.end,
            status=result["status"],
            checkpoint=result.get("failed_checkpoint"),
            restore_mode=mode,
            full_restore_reason=why,
            requested_months=months,
            requested_members=len(self.requested),
            verified_members=len(job.storage.restored),
            quality_reuse=result.get("quality_reuse"),
            integrity_audit=result.get("audit"),
            recomputed=result.get("recomputed"),
            large_read=traffic["read_bytes"] > 100_000_000 and not why,
            peak_rss_bytes=system_peak,
            previous_snapshot=job.baseline["snapshot"],
            updated_datasets=sorted(self.datasets),
            attempted_datasets=sorted(result.get("applied_scopes", {})),
            provider=getattr(job.client, "traffic", None),
            r2=traffic,
            change_bytes=dict(self.category),
            largest_writes=self.top,
            metadata=dict(self.additions),
            acknowledged_net_upper_bytes=maximum,
            phases=result["timings"],
            durations=dict(self.clock),
            cpu_s=time.process_time() - self.started_cpu,
            total_s=result["total_seconds"],
            metric_overhead={"put": 1, "get": 1},
        )
        measurement.update(activity(result, private=True))
        payload = gzip.compress(canonical(measurement), mtime=0)
        key = "history/metrics/" + job.end + "/" + digest(payload) + ".json.gz"
        from .vintage import create_checked

        create_checked(job.storage, key, payload)


def read_metric(storage, key):
    """Read a known metric, verifying the filename against the received bytes."""
    from .vintage import _get

    if not key.startswith("history/metrics/") or not key.endswith(".json.gz") or ".." in key:
        raise ValueError("Unknown metrics location")
    payload = _get(storage, key)
    if key.rsplit("/", 1)[-1] != digest(payload) + ".json.gz":
        raise ValueError("Transfer record checksum mismatch")
    return json.loads(gzip.decompress(payload))
