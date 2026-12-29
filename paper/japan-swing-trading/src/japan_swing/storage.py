"""Private S3/R2 snapshots: immutable blobs + atomic manifest publication with optimistic locking."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import boto3
from botocore.exceptions import ClientError
from botocore.config import Config

from .lake import atomic, canonical, digest, now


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
        self.s3 = client or boto3.session.Session().client(
            "s3",
            endpoint_url=os.environ.get("SWING_S3_ENDPOINT") or None,
            region_name=os.environ.get("AWS_DEFAULT_REGION", "auto"),
            config=Config(max_pool_connections=self.workers, retries={"max_attempts": 5, "mode": "standard"}),
        )
        self.marker = self.root / ".remote.json"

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

    def pull(self, allow_empty=False):
        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=self.key("latest.json"))
        except ClientError as e:
            if e.response["Error"]["Code"] in {"NoSuchKey", "404"} and allow_empty:
                atomic(self.marker, canonical({"etag": None, "files": {}}))
                return 0
            raise RuntimeError(
                "Remote snapshot unavailable; check bucket/configuration. Initialize via smoke first."
            ) from None
        snapshot = json.loads(response["Body"].read())
        started = time.monotonic()
        tasks = []
        for relative, sha in snapshot["files"].items():
            path = self.root / relative
            if (
                Path(relative).is_absolute()
                or ".." in Path(relative).parts
                or not path.resolve().is_relative_to(self.root.resolve())
            ):
                raise ValueError("Unsafe remote manifest path")
            if path.exists() and digest(path.read_bytes()) == sha:
                continue
            tasks.append((path, sha))

        completed = self.progress("pull", len(tasks))

        def restore(task):
            path, sha = task
            data = self.s3.get_object(Bucket=self.bucket, Key=self.key(f"blobs/{sha}"))["Body"].read()
            if digest(data) != sha:
                raise ValueError("Remote checksum mismatch")
            atomic(path, data)
            completed(len(data))
            return len(data)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            transferred_bytes = sum(pool.map(restore, tasks))
        count = len(tasks)
        self.metrics = {
            "operation": "pull",
            "files": count,
            "bytes": transferred_bytes,
            "seconds": time.monotonic() - started,
        }
        atomic(self.marker, canonical({"etag": response["ETag"], "files": snapshot["files"]}))
        return count

    def push(self):
        if not self.marker.exists():
            raise RuntimeError("Run storage pull before push (optimistic lock required)")
        old = json.loads(self.marker.read_text())
        started = time.monotonic()
        manifest, tasks = {}, {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.name.startswith(".") or path.name.endswith((".tmp", ".lock")):
                continue
            relative = str(path.relative_to(self.root)).replace("\\", "/")
            data = path.read_bytes()
            sha = digest(data)
            manifest[relative] = sha
            if old["files"].get(relative) != sha:
                tasks[sha] = path

        completed = self.progress("push", len(tasks))

        def upload(task):
            sha, path = task
            data = path.read_bytes()
            if digest(data) != sha:
                raise ValueError("Local file changed during publication")
            self.s3.put_object(Bucket=self.bucket, Key=self.key(f"blobs/{sha}"), Body=data)
            completed(len(data))
            return len(data)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            transferred_bytes = sum(pool.map(upload, tasks.items()))
        uploaded = len(tasks)
        snapshot = canonical({"version": 1, "created_at": now(), "files": manifest})
        # Keep a historical manifest for recovery; latest.json is the only mutable remote object.
        self.s3.put_object(
            Bucket=self.bucket, Key=self.key(f"snapshots/{digest(snapshot)}.json"), Body=snapshot
        )
        condition = {"IfMatch": old["etag"]} if old["etag"] else {"IfNoneMatch": "*"}
        try:
            response = self.s3.put_object(
                Bucket=self.bucket, Key=self.key("latest.json"), Body=snapshot, **condition
            )
        except ClientError:
            raise RuntimeError(
                "Snapshot publish failed; possible concurrent writer. Pull before retrying."
            ) from None
        atomic(self.marker, canonical({"etag": response["ETag"], "files": manifest}))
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
