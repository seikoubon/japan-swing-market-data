"""Shared, read-only R2 transfer cache for the local paper-trading workflows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import file_digest, md5
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "output/r2-shared"
TRADING = ROOT.parent / "japan-swing-trading"
from filelock import FileLock, Timeout

AUDIT_INTERVAL = timedelta(days=7)
SHA256 = re.compile(r"[a-f0-9]{64}\Z")
PAPER_INPUT = re.compile(r"clean/(prices|master|calendar|indices|financials|earnings_dates)/([0-9]{4}-[0-9]{2})\.parquet\Z")


class SyncError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def publish(path, value):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name+"-", suffix=".tmp", delete=False) as buffer:
        temp = Path(buffer.name)
        buffer.write(canonical(value))
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def metadata(path):
    try:
        s = path.stat()
    except FileNotFoundError:
        return None
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def valid_paper_path(relative, first_month="2024-01"):
    match = PAPER_INPUT.fullmatch(relative)
    return relative == "state.json" or bool(match and match[2] >= first_month)


def check_manifest(manifest):
    if manifest.get("version") != 1 or not isinstance(manifest.get("files"), dict):
        raise SyncError("R2のマニフェスト形式が異なります")
    files = manifest["files"]
    if not files or "state.json" not in files:
        raise SyncError("R2のマニフェストに取得状態がありません")
    for name, digest in files.items():
        path = PurePosixPath(name)
        if (not path.parts or path.is_absolute() or path.as_posix() != name
                or ".." in path.parts or "\\" in name or ":" in name
                or not isinstance(digest, str) or not SHA256.fullmatch(digest)):
            raise SyncError("R2のマニフェストに無効なファイル参照があります")
    return files


class Cache:
    def __init__(self, root, fetch, cutoff=None):
        self.root = root.resolve()
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.fetch = fetch
        self.cutoff = cutoff
        self.now = utc_now()
        self.records = {}
        self.dirty = False
        self.metrics = dict(transferred_files=0, transferred_bytes=0, hashed_files=0, hashed_bytes=0,
                            reused_objects=0, reused_verified_files=0, restored_files=0)

    def before_cutoff(self):
        if self.cutoff is not None and utc_now() >= self.cutoff:
            raise SyncError("08:30までにR2の取込を確定できませんでした")

    @contextmanager
    def lock(self):
        timeout = 120.0 if self.cutoff is None else min(120., max(0., (self.cutoff-utc_now()).total_seconds()))
        try:
            manager = FileLock(str(self.root/"sync.lock"), timeout=timeout)
            with manager:
                self.before_cutoff()
                index = self.root/"verified.json"
                try:
                    self.records = json.loads(index.read_bytes())
                    if not isinstance(self.records, dict):
                        self.records = {}
                except (FileNotFoundError, ValueError):
                    self.records = {}
                yield
                if self.dirty:
                    publish(index, self.records)
        except Timeout:
            raise SyncError("他のR2取込が終わるまでに待機時間を超えました") from None

    def hash(self, path, signature):
        self.before_cutoff()
        with path.open("rb") as stream:
            result = file_digest(stream, "sha256").hexdigest()
        self.metrics["hashed_files"] += 1
        self.metrics["hashed_bytes"] += signature[2]
        if metadata(path) != signature:
            raise SyncError("ローカルファイルが同期中に変更されました")
        return result

    def mark(self, path, digest, signature=None):
        signature = metadata(path) if signature is None else signature
        if signature is None:
            raise SyncError("検証済みファイルが見つかりません")
        self.records[str(path)] = [digest, signature, self.now.isoformat()]
        self.dirty = True

    def matches(self, path, digest, verify=False):
        signature = metadata(path)
        if signature is None:
            return False
        entry = self.records.get(str(path))
        if not verify and isinstance(entry, list) and len(entry) == 3 and entry[:2] == [digest, signature]:
            try:
                if timedelta(0) <= self.now-datetime.fromisoformat(entry[2]) < AUDIT_INTERVAL:
                    self.metrics["reused_verified_files"] += 1
                    return True
            except (TypeError, ValueError):
                pass
        if self.hash(path, signature) != digest:
            return False
        self.mark(path, digest, signature)
        return True

    def retrieve(self, digest, path):
        self.before_cutoff()
        path.unlink(missing_ok=True)
        self.fetch(f"blobs/{digest}", path)
        return self.verify_download(digest, path)

    def verify_download(self, digest, path):
        self.metrics["transferred_files"] += 1
        self.metrics["transferred_bytes"] += path.stat().st_size
        if not self.matches(path, digest, verify=True):
            raise SyncError("R2ファイルのSHA-256がマニフェストと一致しません")
        self.records.pop(str(path), None)
        return path

    def keep(self, digest, staged):
        blob = self.objects / digest
        staged.replace(blob)
        self.records.pop(str(staged), None)
        self.mark(blob, digest)
        return blob

    def pin(self, digest, scratch, archive_file=None):
        blob = self.objects / digest
        if self.matches(blob, digest):
            self.metrics["reused_objects"] += 1
            return blob
        staged = scratch / digest
        if archive_file is not None and self.matches(archive_file, digest):
            shutil.copyfile(archive_file, staged)
            if not self.matches(staged, digest, verify=True):
                self.retrieve(digest, staged)
        else:
            self.retrieve(digest, staged)
        return self.keep(digest, staged)


def archive_path(root, relative):
    candidate = (root/relative).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise SyncError("マニフェストの保存先がデータフォルダーの外を指しています")
    return candidate


def decision_manifest(storage, prior):
    """Use the first reader's bytes only when R2 confirms the same single-PUT ETag."""
    from botocore.exceptions import ClientError

    request = {"Bucket": storage.bucket, "Key": storage.key("latest.json")}
    if prior is not None and prior.is_file():
        previous = prior.read_bytes()
        tag = '"' + md5(previous, usedforsecurity=False).hexdigest() + '"'
        try:
            response = storage.s3.get_object(**request, IfNoneMatch=tag)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 304:
                raise
            return previous, tag, True
    else:
        response = storage.s3.get_object(**request)
    with response["Body"] as stream:
        return stream.read(), response["ETag"], False


def refresh_gui(archive, storage, shared=SHARED, *, verify=False, prior=None, selected=None):
    archive = archive.resolve()
    if not archive.is_dir():
        raise SyncError("市場データフォルダーが見つかりません")

    def fetch(key, target):
        response = storage.s3.get_object(Bucket=storage.bucket, Key=storage.key(key))
        with response["Body"] as source, target.open("wb") as dest:
            shutil.copyfileobj(source, dest, length=1024*1024)
        return response

    cache = Cache(shared, fetch)
    marker = archive/".remote.json"
    try:
        with cache.lock(), FileLock(str(archive)+".lock",timeout=120), TemporaryDirectory(dir=cache.root) as tmp:
            scratch = Path(tmp)
            raw, etag, reused = decision_manifest(storage, prior)
            manifest = json.loads(raw)
            files = check_manifest(manifest)
            pinned = {"etag": etag, "files": files}
            changes, sources, downloads, keep = [], {}, {}, set()
            for relative, digest in files.items():
                path = archive_path(archive, relative)
                if cache.matches(path, digest, verify=verify):
                    continue
                if digest not in sources:
                    source = cache.objects/digest
                    if cache.matches(source,digest):
                        cache.metrics["reused_objects"] += 1
                    else:
                        source = scratch/digest
                        downloads[digest] = source
                    sources[digest] = source
                if digest in downloads and valid_paper_path(relative):
                    keep.add(digest)
                changes.append((path,digest))
            if downloads:
                with ThreadPoolExecutor(max_workers=getattr(storage,"workers",8)) as pool:
                    pending = {digest:pool.submit(fetch,f"blobs/{digest}",path) for digest,path in downloads.items()}
                    for digest, result in pending.items():
                        result.result()
                        source = cache.verify_download(digest, downloads[digest])
                        if digest in keep:
                            sources[digest] = cache.keep(digest,source)
            was_current = marker.is_file() and marker.read_bytes() == canonical(pinned)
            if changes or not was_current:
                install_gui(cache, ((path,sources[digest],digest) for path,digest in changes), marker, pinned)
            if selected is not None:
                selected.write_bytes(raw)
            return {**cache.metrics,"manifest_bytes":0 if reused else len(raw),
                    "manifest_changed":not was_current,"paths":len(files)}
    except Timeout:
        raise SyncError("既存の市場データ更新がまだ実行中です") from None


def install_gui(cache, changes, marker, pinned):
    # Stage destination copies before changing visible paths. Preserve earlier bytes for rollback.
    staged = []
    installed = []
    backups = {}
    try:
        for path, source, digest in changes:
            path.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=path.parent,prefix=".r2-",suffix=".tmp",delete=False) as f:
                temp = Path(f.name)
            staged.append((path,temp,digest))
            shutil.copyfile(source,temp)
            if not cache.matches(temp,digest,verify=True):
                raise SyncError("展開するファイルのSHA-256が一致しません")
            cache.records.pop(str(temp),None)
            if path.exists():
                with NamedTemporaryFile(dir=path.parent,prefix=".r2-backup-",suffix=".tmp",delete=False) as f:
                    backup = Path(f.name)
                backups[path] = backup
                shutil.copy2(path,backup)
        for path,temp,digest in staged:
            temp.replace(path)
            installed.append(path)
            cache.mark(path,digest)
        publish(marker,pinned)
        cache.metrics["restored_files"] += len(installed)
    except (OSError, SyncError):
        for path in reversed(installed):
            if path in backups:
                backups[path].replace(path)
            else:
                path.unlink()
        raise
    finally:
        for _,temp,_ in staged:
            temp.unlink(missing_ok=True)
        for backup in backups.values():
            backup.unlink(missing_ok=True)


def main():
    from botocore.exceptions import BotoCoreError, ClientError
    from japan_swing.storage import Storage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--prior-manifest",type=Path)
    parser.add_argument("--selected-manifest",type=Path)
    args = parser.parse_args()
    try:
        endpoint = urlsplit(os.environ.get("SWING_S3_ENDPOINT",""))
        if (endpoint.scheme != "https" or not (endpoint.hostname or "").endswith(".r2.cloudflarestorage.com")
                or endpoint.username or endpoint.password or endpoint.path not in ("/","")
                or endpoint.query or endpoint.fragment or endpoint.port not in (None,443)):
            raise SyncError("設定済みのR2 HTTPS接続先が必要です")
        storage = Storage(args.archive)
        if args.selected_manifest and (storage.bucket, storage.prefix) != ("japan-swing-data", "japan-swing/v1"):
            raise SyncError("決算前買いと共通市場のR2保存先が一致しません")
        stats = refresh_gui(args.archive, storage, verify=args.verify,
                            prior=args.prior_manifest, selected=args.selected_manifest)
    except (BotoCoreError, ClientError):
        print("R2 sync failed. Check the saved R2 connection and network.",file=sys.stderr)
        return 2
    except (ValueError, OSError, SyncError) as exc:
        print(f"R2 sync failed: {exc}",file=sys.stderr)
        return 2
    print(json.dumps(stats,ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
