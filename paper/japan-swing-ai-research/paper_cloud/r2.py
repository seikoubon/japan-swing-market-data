"""Read market inputs and keep shadow paper state in its own private R2 bucket."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from boto3 import client
from botocore.config import Config
from botocore.exceptions import ClientError

from snapshot import digest_file, restore


SHADOW_PREFIX = "paper-shadow/v1"
STATE_BUCKET = "japan-swing-paper-state"
MARKET_PREFIX = "japan-swing/v1"
HASH = re.compile(r"[a-f0-9]{64}")


def connection(endpoint, access_key, secret):
    base = urlsplit(endpoint)
    if (base.scheme != "https" or not base.hostname or not base.hostname.endswith(".r2.cloudflarestorage.com")
            or base.username or base.password or base.query or base.fragment or base.path not in ("", "/")):
        raise ValueError("R2 endpoint is not a private Cloudflare S3 endpoint")
    return client("s3", endpoint_url=endpoint, region_name="auto", aws_access_key_id=access_key,
                  aws_secret_access_key=secret, config=Config(connect_timeout=6, read_timeout=15,
                  retries={"mode": "standard", "total_max_attempts": 3}))


def read_bytes(s3, bucket, key):
    response = s3.get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as body:
        return body.read(), response["ETag"]


def verify_market(s3, bucket):
    manifest_bytes, _ = read_bytes(s3, bucket, f"{MARKET_PREFIX}/latest.json")
    manifest = json.loads(manifest_bytes)
    entries = manifest["files"]
    if not isinstance(entries, dict):
        raise ValueError("Unexpected market manifest shape")
    state_hash = entries.get("state.json")
    if manifest["version"] != 1 or not isinstance(state_hash, str) or not HASH.fullmatch(state_hash):
        raise ValueError("Malformed market manifest state pin")
    state_bytes, _ = read_bytes(s3, bucket, f"{MARKET_PREFIX}/blobs/{state_hash}")
    if sha256(state_bytes).hexdigest() != state_hash:
        raise ValueError("Market state did not match its manifest pin")
    through = json.loads(state_bytes)["incremental_update"]["end"]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", through):
        raise ValueError("Missing market checkpoint date")
    return {"through": through, "manifest_files": len(entries)}


class ShadowBooks:
    def __init__(self, s3, bucket, market_bucket):
        if bucket != STATE_BUCKET or not market_bucket or bucket == market_bucket:
            raise ValueError("Shadow paper books must use the dedicated non-market bucket")
        self.s3 = s3
        self.bucket = bucket

    @property
    def pointer(self):
        return f"{SHADOW_PREFIX}/current.json"

    def read_pointer(self):
        try:
            payload, etag = read_bytes(self.s3, self.bucket, self.pointer)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None, None
            raise
        state = json.loads(payload)
        if state["version"] != 1 or not HASH.fullmatch(state["sha256"]):
            raise ValueError("Invalid shadow paper book pointer")
        return state["sha256"], etag

    def download(self, dest):
        digest, etag = self.read_pointer()
        if digest is None:
            raise ValueError("No shadow state has been seeded")
        payload, _ = read_bytes(self.s3, self.bucket, f"{SHADOW_PREFIX}/objects/{digest}.zip")
        if sha256(payload).hexdigest() != digest:
            raise ValueError("Shadow paper books failed the stored checksum")
        with dest.open("xb") as output:
            output.write(payload)
        return etag

    def publish(self, archive, expected_pointer):
        digest = digest_file(archive)
        blob = f"{SHADOW_PREFIX}/objects/{digest}.zip"
        try:
            with archive.open("rb") as source:
                self.s3.put_object(Bucket=self.bucket, Key=blob, Body=source, IfNoneMatch="*")
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in ("PreconditionFailed", "412"):
                raise
            payload, _ = read_bytes(self.s3, self.bucket, blob)
            if sha256(payload).hexdigest() != digest:
                raise ValueError("Shadow paper book object checksum does not match") from exc
        condition = {"IfMatch": expected_pointer} if expected_pointer is not None else {"IfNoneMatch": "*"}
        body = json.dumps({"version": 1, "sha256": digest}).encode()
        self.s3.put_object(Bucket=self.bucket, Key=self.pointer, Body=body, ContentType="application/json", **condition)
        return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("market-check", "seed-check", "seed", "download"))
    parser.add_argument("value", nargs="?")
    args = parser.parse_args()
    market = os.environ["SWING_S3_BUCKET"]
    if args.operation == "market-check":
        s3 = connection(os.environ["SWING_S3_ENDPOINT"], os.environ["AWS_ACCESS_KEY_ID"],
                        os.environ["AWS_SECRET_ACCESS_KEY"])
        print(json.dumps(verify_market(s3, market)))
        return
    if not args.value:
        parser.error("an archive path or its SHA-256 is required")
    if args.operation == "seed-check":
        if not HASH.fullmatch(args.value):
            parser.error("invalid archive SHA-256")
        if os.environ.get("PAPER_STATE_ACCESS_KEY_ID"):
            s3 = connection(os.environ["PAPER_STATE_ENDPOINT"], os.environ["PAPER_STATE_ACCESS_KEY_ID"],
                            os.environ["PAPER_STATE_SECRET_ACCESS_KEY"])
        else:
            # Migration probe only. These credentials are never used to write state.
            s3 = connection(os.environ["SWING_S3_ENDPOINT"], os.environ["AWS_ACCESS_KEY_ID"],
                            os.environ["AWS_SECRET_ACCESS_KEY"])
        if market == STATE_BUCKET:
            raise ValueError("The shadow and market buckets coincide")
        try:
            data, _ = read_bytes(s3, STATE_BUCKET, f"{SHADOW_PREFIX}/objects/{args.value}.zip")
        except ClientError as exc:
            raise SystemExit(f"Could not read the dedicated shadow bucket ({exc.response['Error']['Code']})") from None
        if sha256(data).hexdigest() != args.value:
            raise ValueError("Cloud restore checksum did not match the copied local books")
        with TemporaryDirectory(dir=Path.cwd(), prefix="paper-shadow-") as path:
            work = Path(path)
            archive = work / "copied-books.zip"
            archive.write_bytes(data)
            print(json.dumps({"files_restored": restore(archive, work / "copy")}))
        return
    archive = Path(args.value)
    s3 = connection(os.environ["PAPER_STATE_ENDPOINT"], os.environ["PAPER_STATE_ACCESS_KEY_ID"],
                    os.environ["PAPER_STATE_SECRET_ACCESS_KEY"])
    books = ShadowBooks(s3, os.environ["PAPER_STATE_BUCKET"], market)
    if args.operation == "seed":
        books.publish(archive, None)
    else:
        books.download(archive)


if __name__ == "__main__":
    main()
