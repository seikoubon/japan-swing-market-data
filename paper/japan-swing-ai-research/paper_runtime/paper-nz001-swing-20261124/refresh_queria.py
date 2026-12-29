"""Read a complete, checksum-verified Queria release from the existing R2 prefix."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlparse

import boto3
from botocore.config import Config

HERE = Path(__file__).resolve().parent
CACHE = HERE / "source-cache"
PREFIX = "japan-swing/queria/bulk/v1/"
NAMES = ("manifest.json", "documents.parquet", "business_results.parquet")


def get(client, bucket, obj):
    with client.get_object(Bucket=bucket, Key=obj["Key"], IfMatch=obj["ETag"])["Body"] as body:
        raw = body.read()
    if len(raw) != obj["Size"]:
        raise ValueError(f"R2 object size differs from inventory: {PurePosixPath(obj['Key']).name}")
    return raw


def save_json(path, row):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as out:
        temp = Path(out.name)
        json.dump(row, out, indent=2, ensure_ascii=False)
        out.write("\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def manifest_bytes(client,bucket,obj,cache):
    identity=json.dumps([obj["Key"],obj["ETag"],obj["Size"]],separators=(",",":")).encode()
    path=cache/(hashlib.sha256(identity).hexdigest()+".json")
    if path.is_file():
        try:
            cached=json.loads(path.read_bytes())
            raw=cached["text"].encode()
            if len(raw)==obj["Size"] and hashlib.sha256(raw).hexdigest()==cached["sha256"]:
                return raw
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            pass
    raw=get(client,bucket,obj)
    save_json(path,dict(text=raw.decode(),sha256=hashlib.sha256(raw).hexdigest()))
    return raw


def sync(required):
    endpoint = os.environ["SWING_S3_ENDPOINT"]
    url = urlparse(endpoint)
    if (url.scheme != "https" or not (url.hostname or "").endswith(".r2.cloudflarestorage.com")
            or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment
            or url.port not in (None, 443)):
        raise ValueError("Invalid configured R2 endpoint")
    bucket = os.environ["SWING_S3_BUCKET"]
    s3 = boto3.client("s3", endpoint_url=endpoint, region_name="auto",
                      config=Config(connect_timeout=6, read_timeout=45, retries={"max_attempts": 1}))
    versions = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=PREFIX):
        for obj in page.get("Contents", ()):
            key = PurePosixPath(obj["Key"])
            if key.name in NAMES:
                versions.setdefault(str(key.parent), {})[key.name] = obj
    complete = {k: objects for k, objects in versions.items() if set(objects) == set(NAMES)}
    metadata = CACHE / "queria-manifests"
    metadata.mkdir(parents=True,exist_ok=True)
    available = []
    for key, objects in sorted(complete.items()):
        raw = manifest_bytes(s3,bucket,objects["manifest.json"],metadata)
        manifest = json.loads(raw)
        available.append((manifest["end"], key, manifest, raw, objects))
    CACHE.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    save_json(CACHE / "queria-r2-status.json", {
        "checked_at": now, "required": required,
        "complete_snapshots": [{"end": d, "snapshot": k} for d, k, *_ in available],
    })
    usable = [item for item in available if item[0] >= required]
    if not usable:
        last = max((item[0] for item in available), default="none")
        print(f"Queria R2 latest scope: {last}, required: {required}")
        return
    end, key, manifest, raw, objects = max(usable, key=lambda item: (item[0], item[2]["observed_at"]))
    # Immutable version folders let a prepared morning retain its exact inputs.
    digest = hashlib.sha256(raw).hexdigest()
    parent = CACHE / "queria-versions"
    parent.mkdir(exist_ok=True)
    dest = parent / digest
    if dest.is_dir():
        print(f"Queria snapshot already saved through {end}")
        return
    with TemporaryDirectory(dir=parent) as scratch:
        stage = Path(scratch) / "stage"
        stage.mkdir()
        receipt = {"prefix": PREFIX, "snapshot": key, "fetched": now, "objects": {}}
        for name in NAMES:
            payload = raw if name == "manifest.json" else get(s3, bucket, objects[name])
            sha = hashlib.sha256(payload).hexdigest()
            if name != "manifest.json" and sha != manifest["files"][name]["sha256"]:
                raise ValueError(f"Queria file does not match its manifest: {name}")
            (stage / name).write_bytes(payload)
            receipt["objects"][name] = {"sha256": sha, "key": objects[name]["Key"],
                                        "etag": objects[name]["ETag"], "bytes": len(payload)}
        save_json(stage / "receipt.json", receipt)
        stage.replace(dest)
    print(f"Queria R2 snapshot verified through {end}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--required", required=True)
    sync(parser.parse_args().required)
