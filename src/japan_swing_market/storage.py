"""Private S3/R2 snapshots: immutable blobs + atomic manifest publication with optimistic locking."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import boto3
from . import integrity, vintage
from botocore.exceptions import ClientError
from botocore.config import Config

from .lake import atomic, canonical, digest, now
from .meter import get, put


class Storage:
    def __init__(self, root, client=None, bucket=None, prefix=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.bucket = bucket or os.environ.get("SWING_S3_BUCKET")
        self.prefix = (prefix or os.environ.get("SWING_S3_PREFIX", "japan-swing/v1")).strip("/")
        if not self.bucket:
            raise ValueError("SWING_S3_BUCKET is not configured")
        self.workers = max(1, min(16, int(os.environ.get("SWING_TRANSFER_WORKERS", "8"))))
        self.metrics = {}
        self.meter = None
        self._reset()
        self.s3 = client or boto3.session.Session().client(
            "s3",
            endpoint_url=os.environ.get("SWING_S3_ENDPOINT") or None,
            region_name=os.environ.get("AWS_DEFAULT_REGION", "auto"),
            config=Config(max_pool_connections=self.workers, retries={"max_attempts": 5, "mode": "standard"}),
        )
        self.marker = self.root / ".remote.json"

    def _reset(self):
        self._pin = None
        self._original = {}
        self.remote_verified = {}
        self.audit_ready = None
        self.restored = set()
        self.changed = {}
        self._replace = set()
        self.incremental = False
        self.full_reason = None

    def begin_update(self, reason=None):
        """Opt in to explicit inheritance. Old pull/push callers keep strict full-restore checks."""
        if not self._pin or self.incremental:
            raise RuntimeError("Pin the parent once before starting an incremental update")
        self.incremental = True
        self.full_reason = reason

    def replace_files(self, relatives):
        """A regenerated report/recipe can replace its parent without reading its old content."""
        for relative in relatives:
            self.safe_path(relative)
            if relative.startswith(("clean/", "raw/")):
                raise ValueError("Cannot skip source verification")
            self._replace.add(relative)

    def ensure(self, relatives):
        """First update of a month loads its parent. A second touch keeps the in-progress copy."""
        paths = set(relatives)
        if any(not self.safe_path(k).is_file() for k in paths & self.restored):
            raise ValueError("Restored member disappeared")
        need = (paths & self._original.keys()) - self.restored
        return self.restore(sorted(need)) if need else 0

    def _marker(self):
        raw = self.marker.read_bytes()
        if self._pin and digest(raw) != self._pin:
            raise RuntimeError("Pinned snapshot marker changed")
        return json.loads(raw)

    def progress(self, operation, total):
        lock, state, started = Lock(), {"files": 0, "bytes": 0}, time.monotonic()

        def completed(size):
            with lock:
                state["files"] += 1
                state["bytes"] += size
                if os.environ.get("SWING_TRANSFER_PROGRESS") == "true" and (
                    state["files"] % 100 == 0 or state["files"] == total
                ):
                    print(
                        json.dumps(
                            {
                                "event": "transfer_progress",
                                "operation": operation,
                                "total_files": total,
                                **state,
                                "seconds": time.monotonic() - started,
                            }
                        ),
                        flush=True,
                    )

        return completed

    def key(self, suffix):
        return f"{self.prefix}/{suffix}"

    def open_snapshot(self, allow_empty=False):
        """Pin the manifest before choosing which blobs to restore."""
        self._reset()
        try:
            response, body = get(self, "latest.json")
        except ClientError as e:
            if e.response["Error"]["Code"] in {"NoSuchKey", "404"} and allow_empty:
                atomic(self.marker, canonical({"etag": None, "files": {}}))
                return {"etag": None, "files": {}, "preserve_raw": True}
            raise RuntimeError(
                "Remote snapshot unavailable; check bucket/configuration. Initialize via smoke first."
            ) from None
        self.manifest_bytes = len(body)
        snapshot = json.loads(body)
        marker = {"etag": response["ETag"], "files": snapshot["files"], "preserve_raw": True,
                  "history": snapshot.get("history"), "snapshot": digest(body),
                  "integrity": snapshot.get("integrity")}
        # Runner retries can reuse a directory. Never attach the preceding
        # failed attempt's journal to the newly pinned snapshot.
        marker["journal"] = vintage.new_journal()
        marker["pinned_at"] = now()
        # Validate every path, including deliberately deferred blobs.
        for relative, sha in marker["files"].items():
            self.safe_path(relative)
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError("Invalid remote object hash")
        local = canonical(marker)
        self._original = dict(marker["files"])
        self._pin = digest(local)
        atomic(self.marker, local)
        self.metrics = {"operation": "pull", "files": 0, "bytes": 0, "seconds": 0.0}
        return marker

    def safe_path(self, relative):
        path = self.root / relative
        if (Path(relative).is_absolute() or ".." in Path(relative).parts or "\\" in relative
                or Path(relative).as_posix() != relative or relative in ("", ".", ".remote.json")
                or not path.resolve().is_relative_to(self.root.resolve())):
            raise ValueError("Unsafe remote manifest path")
        return path

    def restore(self, relatives, *, audit=False):
        """Restore only named members of the pinned snapshot, checking cached bytes too."""
        marker = self._marker()
        started = time.monotonic()
        tasks = {}
        requested = set(relatives)
        if self.meter:
            self.meter.requested.update(requested)
        for relative in sorted(requested):
            sha = marker["files"][relative]
            path = self.safe_path(relative)
            if path.exists() and (not audit or sha in self.remote_verified) and digest(path.read_bytes()) == sha:
                continue
            if self.incremental and relative in self.restored:
                raise ValueError("Cannot restore over a local change")
            tasks.setdefault(sha, []).append(path)

        if audit:
            # An alias of a blob already fetched in this run needs no second GET.
            # Check both provenance and current local content before reusing it.
            for source in self.restored:
                sha = marker["files"][source]
                if sha in tasks and sha in self.remote_verified:
                    body = self.safe_path(source).read_bytes()
                    if digest(body) == sha:
                        for alias in tasks.pop(sha):
                            atomic(alias, body)

        completed = self.progress("pull", len(tasks))
        checked = {}

        def restore_blob(task):
            sha, paths = task
            data = get(self, f"blobs/{sha}")[1]
            if digest(data) != sha:
                raise ValueError("Remote checksum mismatch")
            checked[sha] = len(data)
            for path in paths:
                atomic(path, data)
            completed(len(data))
            return len(data)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            transferred_bytes = sum(pool.map(restore_blob, tasks.items()))
        count = len(tasks)
        self.remote_verified.update(checked)
        self.restored.update(requested)
        self.metrics = {
            "operation": "pull",
            "files": self.metrics.get("files", 0) + count,
            "bytes": self.metrics.get("bytes", 0) + transferred_bytes,
            "seconds": self.metrics.get("seconds", 0) + time.monotonic() - started,
        }
        self.download_metrics = dict(self.metrics)
        return count

    def restore_file(self, relative):
        self.restore([relative])
        return self.safe_path(relative)

    def pull(self, allow_empty=False, defer_raw=False):
        marker = self.open_snapshot(allow_empty)
        count = self.restore(p for p in marker["files"] if not (defer_raw and p.startswith("raw/")))
        marker["preserve_raw"] = defer_raw
        local = canonical(marker)
        self._pin = digest(local)
        atomic(self.marker, local)
        return count

    def files(self):
        return self._prepare()[1]

    def _prepare(self, *, checkpoint=False):
        if not self.marker.exists():
            raise RuntimeError("Run storage pull before push (optimistic lock required)")
        old = self._marker()
        partial = old.get("preserve_raw", False)
        state_path = self.root / "state.json"
        omitted = set()
        if (not checkpoint and state_path.is_file()
                and json.loads(state_path.read_bytes()).get("research_view_version") == 1):
            from .research import MATERIALIZED

            recipe = self.root / "research/build.json"
            if not recipe.is_file() or json.loads(recipe.read_bytes()).get("format") != "clean-views-v1":
                raise ValueError("Missing or incompatible virtual research recipe")
            omitted = MATERIALIZED
        if checkpoint:
            if "state.json" not in self.restored or not state_path.is_file():
                raise ValueError("Checkpoint requires the pinned state")
        elif self.incremental:
            required = self.restored | (self._replace & old["files"].keys())
            if any(not self.safe_path(p).is_file() for p in required - omitted):
                raise ValueError("Missing required update member")
        elif partial:
            missing = [p for p in old["files"] if not p.startswith("raw/")
                       and p not in omitted and not self.safe_path(p).is_file()]
            if missing:
                raise ValueError("Partial publication missing non-Raw files")
        manifest = {p: sha for p, sha in old["files"].items()
                    if p not in omitted and (checkpoint or self.incremental or (partial and p.startswith("raw/")))}
        tasks = {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.name.startswith(".") or path.name.endswith((".tmp", ".lock")):
                continue
            relative = str(path.relative_to(self.root)).replace("\\", "/")
            if checkpoint and not relative.startswith("raw/") and relative != "state.json":
                continue
            if relative in omitted:
                continue
            if self.safe_path(relative) != path or path.is_symlink():
                raise ValueError("Unexpected local file")
            data = path.read_bytes()
            sha = digest(data)
            if relative.startswith("raw/") and relative in old["files"]:
                if sha != old["files"][relative]:
                    raise ValueError("Immutable Raw replacement rejected")
            manifest[relative] = sha
            if old["files"].get(relative) != sha:
                if (self.incremental and relative in old["files"] and relative not in self.restored
                        and relative not in self._replace):
                    raise ValueError("Unrestored parent was modified")
                tasks[sha] = path
                if self.meter:
                    self.meter.logical[f"blobs/{sha}"] = relative
                    if relative.startswith("clean/"):
                        self.meter.datasets.add(relative.split("/")[1])

        if any(k not in manifest for k in old["files"] if k.startswith("raw/")):
            raise ValueError("Immutable Raw omission rejected")
        if old["files"].keys() - manifest.keys() - omitted:
            raise ValueError("Unapproved manifest deletion")
        self.changed = {p: sha for p, sha in manifest.items() if old["files"].get(p) != sha}
        return old, manifest, tasks

    def checkpoint(self):
        """Keep only Raw and its retry index. Never publish partial Clean, reports or views."""
        old = self._marker()
        if not self._pin or "state.json" not in self.restored:
            raise ValueError("No parent for checkpoint")
        path = self.root / "state.json"
        state = json.loads(vintage.blob(self, old["files"]["state.json"]))
        work = json.loads(path.read_bytes())
        for key, info in work.get("bulk_raw", {}).items():
            if state.get("bulk_raw", {}).get(key) == info:
                continue
            relative = info["raw"]
            if not relative.startswith("raw/") or (
                    relative not in old["files"] and not self.safe_path(relative).is_file()):
                raise ValueError("Checkpoint refers to missing Raw")
            state.setdefault("bulk_raw", {})[key] = info
        state["incremental_pending"] = True
        atomic(path, canonical(state))
        return self.push(checkpoint=True)

    def push(self, *, checkpoint=False):
        started = time.monotonic()
        old, manifest, tasks = self._prepare(checkpoint=checkpoint)
        partial = old.get("preserve_raw", False)
        if self.incremental:
            # Empty companion parquets in particular often share an existing
            # content ID. Verify only newly referenced IDs, not the whole archive.
            for sha in tasks.keys() & set(old["files"].values()):
                if sha not in self.remote_verified:
                    existing = get(self, f"blobs/{sha}")[1]
                    if digest(existing) != sha:
                        raise ValueError("Existing object checksum mismatch")
                    self.remote_verified[sha] = len(existing)
                del tasks[sha]
        completed = self.progress("push", len(tasks))

        def upload(task):
            sha, path = task
            data = path.read_bytes()
            if digest(data) != sha:
                raise ValueError("Local file changed during publication")
            if self.incremental:
                vintage.create_checked(self, f"blobs/{sha}", data)
                self.remote_verified[sha] = len(data)
            else:
                put(self, f"blobs/{sha}", data)
            completed(len(data))
            return len(data)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            transferred_bytes = sum(pool.map(upload, tasks.items()))
        uploaded = len(tasks)
        head = vintage.stage(self, old, manifest)
        document = {"version": 1, "created_at": now(), "files": manifest}
        if old.get("snapshot"):
            document["parent"] = old["snapshot"]
        if checkpoint:
            document["checkpoint"] = "raw_only"
        elif proof := integrity.publication(self, manifest):
            document["integrity"] = proof
        if head:
            document["history"] = head
        snapshot = canonical(document)
        # Keep a historical manifest for recovery; latest.json is the only mutable remote object.
        recovery = f"snapshots/{digest(snapshot)}.json"
        if self.incremental:
            vintage.create_checked(self, recovery, snapshot)
        else:
            put(self, recovery, snapshot)
        condition = {"IfMatch": old["etag"]} if old["etag"] else {"IfNoneMatch": "*"}
        try:
            response = put(self, "latest.json", snapshot, **condition)
        except Exception:
            # An accepted PUT with a lost acknowledgement is not a reason to publish twice.
            try:
                response, actual = get(self, "latest.json")
                same = actual == snapshot
            except Exception:
                same = False
            if not same:
                raise RuntimeError(
                    "Snapshot publish failed; possible concurrent writer. Pull before retrying."
                ) from None
        incomplete = checkpoint or (self.incremental and any(
            p.startswith("clean/") and p not in self.restored and p not in self.changed for p in manifest
        ))
        local = canonical({"etag": response["ETag"], "files": manifest, "partial_clean": incomplete,
                           "preserve_raw": partial, "history": head, "snapshot": digest(snapshot),
                           "integrity": document.get("integrity"),
                           "journal": old.get("journal"), "pinned_at": now()})
        self.audit_ready = None
        self.remote_verified.clear()
        self._pin = digest(local)
        self._original = dict(manifest)
        atomic(self.marker, local)
        vintage.journal_path(self.root, old.get("journal")).unlink(missing_ok=True)
        self.metrics = {
            "operation": "push",
            "files": uploaded,
            "bytes": transferred_bytes,
            "seconds": time.monotonic() - started,
        }
        return uploaded

    def stats(self):
        total_bytes = count = 0
        for page in self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix + "/"
        ):
            for obj in page.get("Contents", []):
                total_bytes += obj["Size"]
                count += 1
        return {"prefix_objects": count, "prefix_bytes": total_bytes}

