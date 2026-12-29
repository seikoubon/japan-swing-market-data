"""Read the existing private R2 snapshot into an isolated paper-study cache."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from source import ARCHIVE, BASE, InputsUnavailable, jtime, session_days, stamp

BUCKET = "japan-swing-data"
PREFIX = "japan-swing/v1"
sys.path.insert(0,str(BASE/"scripts"))
from r2_cache import Cache, SHARED, SyncError, archive_path, canonical, check_manifest, metadata, publish, valid_paper_path
from paper_drafts import follows_market_closure, tomorrow


def wrangler_command():
    override = os.getenv("PAPER_R2_WRANGLER_ENTRY")
    if override:
        candidate = Path(override)
    else:
        roots = {Path(os.environ.get("LOCALAPPDATA","")), BASE.parent/"AppData/Local"}
        found = [p for root in roots for p in (root/"npm-cache/_npx").glob("*/node_modules/wrangler/bin/wrangler.js")]
        candidate = max(found,key=lambda p:p.stat().st_mtime) if found else None
    node = shutil.which("node")
    if not candidate or not candidate.is_file() or not node:
        raise InputsUnavailable("既存のWrangler CLIが見つからない")
    return [node,str(candidate)]


def reader(root):
    if os.getenv("PAPER_CLOUD_MARKET_MANIFEST"):
        sys.path.insert(0, str(BASE / "paper_cloud"))
        from r2 import connection
        market = None
        def read_blob(key, target):
            nonlocal market
            if not re.fullmatch(r"blobs/[a-f0-9]{64}", key):
                raise InputsUnavailable("Unexpected market object key")
            if market is None:
                market = connection(os.environ["SWING_S3_ENDPOINT"], os.environ["AWS_ACCESS_KEY_ID"],
                                    os.environ["AWS_SECRET_ACCESS_KEY"])
            market.download_file(BUCKET, f"{PREFIX}/{key}", str(target))
        return read_blob
    command = wrangler_command() + ["r2","object","get"]
    environment = dict(os.environ,WRANGLER_SEND_METRICS="false",WRANGLER_LOG_PATH=str(root/"wrangler.log"))

    def fetch(key, target):
        try:
            result = subprocess.run(command+[f"{BUCKET}/{PREFIX}/{key}","--remote","--file",str(target)],
                                    env=environment,capture_output=True,timeout=45,check=False)
        except subprocess.TimeoutExpired:
            raise InputsUnavailable("R2の読取がタイムアウトした") from None
        if result.returncode or not target.is_file():
            raise InputsUnavailable("既存Wrangler認証でR2を読み取れない。ネットワークとログインを確認する")
    return fetch


def sync(root, archive, fetch=None, cutoff=None, shared=SHARED, *, overnight=False, from_manifest=None,
         save_manifest=None):
    if from_manifest is None and (cloud_manifest := os.environ.get("PAPER_CLOUD_MARKET_MANIFEST")):
        from_manifest = Path(cloud_manifest)
    root.mkdir(parents=True,exist_ok=True)
    marker=root/"active.json"
    if fetch is None:
        if from_manifest is None:
            fetch = reader(root)
        else:
            # The full pull has already installed these files under the archive and cache locks.
            def fetch(key, target):
                reader(root)(key, target)
    archive=archive.resolve()
    cache=Cache(shared,fetch,cutoff)
    with cache.lock(), TemporaryDirectory(dir=cache.root) as directory:
        scratch=Path(directory)
        latest=scratch/"latest.json"
        if from_manifest is None:
            fetch("latest.json",latest)
        manifest_bytes=(from_manifest or latest).read_bytes()
        manifest_id=sha256(manifest_bytes).hexdigest()
        old=json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
        cache.before_cutoff()
        manifest=json.loads(manifest_bytes)
        files = check_manifest(manifest)
        if from_manifest is not None and files != json.loads((archive/".remote.json").read_bytes())["files"]:
            raise InputsUnavailable("受信証跡の固定前に共通市場の版が変わりました")
        wanted={p:v for p,v in files.items() if valid_paper_path(p)}
        for rel,key in sorted(wanted.items()):
            cache.pin(key,scratch,archive_path(archive,rel))
        state=cache.objects/wanted["state.json"]
        checkpoint=json.loads(state.read_text(encoding="utf-8")).get("incremental_update",{})
        if not checkpoint.get("end") or not checkpoint.get("completed_at"):
            raise InputsUnavailable("R2に取得完了チェックポイントがない")
        cache.before_cutoff()
        seen=stamp()
        was_current=(old.get("manifest_sha256")==manifest_id
                     and old.get("object_cache")==str(cache.objects)
                     and old.get("objects")==wanted)
        versions={digest:metadata(cache.objects/digest) for digest in set(wanted.values())}
        record=dict(manifest_sha256=manifest_id,remote_created_at=manifest["created_at"],
                    retrieved_at=seen.isoformat(),checkpoint=checkpoint,files=wanted,objects=wanted,
                    object_cache=str(cache.objects),object_versions=versions)
        if not was_current or old.get("object_versions")!=versions:
            publish(marker,{**record,"retrieved_at":old["retrieved_at"] if was_current else record["retrieved_at"]})
        if cutoff is not None:
            receipts=root/("overnight" if overnight else "morning")
            receipts.mkdir(exist_ok=True)
            publish(receipts/(cutoff.date().isoformat()+".json"),record)
        if save_manifest is not None:
            save_manifest.write_bytes(manifest_bytes)
        return {"status":"already_synced" if was_current else "synced","through":checkpoint["end"],
                "manifest_sha256":manifest_id,
                "downloaded":cache.metrics["transferred_files"],"used_partitions":len(wanted)-1,
                "manifest_bytes":len(manifest_bytes),**cache.metrics}


def reuse_overnight(root, through, cutoff, shared=SHARED, *, schedule_logs=None):
    """Prepare the morning receipt locally, keeping the original receive time."""
    path = root/"overnight"/f"{cutoff.date().isoformat()}.json"
    try:
        record = json.loads(path.read_bytes())
        received = datetime.fromisoformat(record["retrieved_at"])
        published = datetime.fromisoformat(record["remote_created_at"])
        completed = datetime.fromisoformat(record["checkpoint"]["completed_at"])
        evening = (cutoff.date()-timedelta(days=1)).isoformat()
        if schedule_logs is not None and (log := schedule_logs/evening/"overnight.json").is_file():
            steps = json.loads(log.read_bytes())["steps"]
            for step in steps:
                if "overnight_receipt_sha256" in step and step["overnight_receipt_sha256"] != record["manifest_sha256"]:
                    return None
        now = stamp()
        if not (now.date() == cutoff.date() and completed <= published <= received <= now < cutoff
                and jtime(evening,"20:00:00") <= received < jtime(cutoff.date().isoformat(),"00:00:00")
                and record["checkpoint"]["end"] >= through):
            return None
        cache = Cache(shared, None, cutoff)
        if record["files"] != record["objects"]:
            return None
        files = check_manifest({"version":1, "files":record["files"]})
        with cache.lock():
            if os.getenv("PAPER_CLOUD_MARKET_MANIFEST") or Path(record["object_cache"]).resolve() != cache.objects:
                # A hosted evening saved the immutable keys on a different filesystem.
                # Recover those exact objects, retaining the original observation time.
                cache.fetch = reader(root)
                with TemporaryDirectory(dir=cache.root) as folder:
                    for relative, digest in files.items():
                        cache.pin(digest, Path(folder), archive_path(ARCHIVE.resolve(), relative))
            elif not all(cache.matches(cache.objects/digest,digest) for digest in set(files.values())):
                return None
            state = json.loads((cache.objects/files["state.json"]).read_bytes())
            if state["incremental_update"] != record["checkpoint"]:
                return None
            cache.before_cutoff()
            morning = root/"morning"
            morning.mkdir(exist_ok=True)
            verified = stamp()
            if verified >= cutoff:
                return None
            versions = {digest:metadata(cache.objects/digest) for digest in set(files.values())}
            publish(morning/path.name, {**record,"object_cache":str(cache.objects),"object_versions":versions,
                                        "reused_overnight":True,"verified_jst":verified.isoformat()})
    except (SyncError, OSError, KeyError, ValueError, TypeError):
        return None
    return {"status":"reused_overnight","through":record["checkpoint"]["end"],
            "retrieved_at":record["retrieved_at"],"downloaded":0}


def stage_local_manifest(root, archive, path, through):
    """A prior observation can supply bytes for a conditional GET, never a new receipt."""
    try:
        receipt = json.loads((root/"active.json").read_bytes())
        if receipt["checkpoint"]["end"] < through:
            return None
        files = json.loads((archive/".remote.json").read_bytes())["files"]
        raw = canonical({"version":1, "created_at":receipt["remote_created_at"], "files":files})
        if sha256(raw).hexdigest() != receipt["manifest_sha256"]:
            return None
    except (OSError, KeyError, TypeError, ValueError):
        return None
    path.write_bytes(raw)
    return {"status":"local_manifest", "manifest_sha256":receipt["manifest_sha256"]}


def restore_morning_inputs(root, archive, day):
    """Reopen exactly the objects observed before 08:30 after a hosted runner restart."""
    path = root / "morning" / f"{day}.json"
    if not path.is_file():
        raise InputsUnavailable("08:30までに固定した当朝の受信証跡がありません")
    receipt = json.loads(path.read_bytes())
    cutoff = jtime(day, "08:30:00")
    received = datetime.fromisoformat(receipt["retrieved_at"])
    observed = datetime.fromisoformat(receipt.get("verified_jst", receipt["retrieved_at"]))
    if not (observed.date() == cutoff.date() and received <= observed < cutoff
            and receipt["objects"] == receipt["files"]):
        raise InputsUnavailable("当朝の締切時点の入力を検証できません")
    files = check_manifest({"version": 1, "files": receipt["files"]})
    cache = Cache(SHARED, reader(root), jtime(day, "09:00:00"))
    with cache.lock(), TemporaryDirectory(dir=cache.root) as folder:
        for name, digest in files.items():
            cache.pin(digest, Path(folder), archive_path(archive.resolve(), name))
        versions = {key: metadata(cache.objects/key) for key in set(files.values())}
        if receipt["object_cache"] != str(cache.objects) or receipt["object_versions"] != versions:
            publish(path, {**receipt, "object_cache": str(cache.objects), "object_versions": versions})


def main():
    from run import OUTPUT
    parser=argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--morning",action="store_true")
    mode.add_argument("--overnight",action="store_true")
    handoff = parser.add_mutually_exclusive_group()
    handoff.add_argument("--stage-manifest", type=Path)
    handoff.add_argument("--from-manifest", type=Path)
    args=parser.parse_args()
    if (args.stage_manifest or args.from_manifest) and not args.overnight:
        parser.error("Manifest handoff is only used for the evening sync")
    now = stamp()
    today = now.date().isoformat()
    days = session_days(ARCHIVE)
    target = tomorrow(today, days) if args.overnight else None
    if not target and today not in days:
        print(json.dumps({"status":"market_closed","day":today},ensure_ascii=False))
        return
    if args.overnight and now < jtime(today, "20:00:00"):
        print(json.dumps({"status":"outside_window","day":today}))
        return
    try:
        receipt_day = target or (today if args.morning else None)
        cutoff = jtime(receipt_day, "08:30:00") if receipt_day else None
        root = OUTPUT/"live/r2"
        data = None
        if args.morning:
            previous = str(days[days.searchsorted(today)-1])
            # Reuse the pinned objects only after the morning fetch has confirmed
            # that the published manifest still matches the previous evening.
            manifest = os.environ.get("PAPER_CLOUD_MARKET_MANIFEST")
            receipt = root / "overnight" / f"{today}.json"
            if not follows_market_closure(previous, today) and manifest and receipt.is_file():
                try:
                    evening_version = json.loads(receipt.read_bytes())["manifest_sha256"]
                except (OSError, ValueError, KeyError, TypeError):
                    evening_version = None
                if evening_version == sha256(Path(manifest).read_bytes()).hexdigest():
                    data = reuse_overnight(root, previous, cutoff, schedule_logs=BASE/"output/paper-schedule")
        if args.stage_manifest:
            if not target:
                parser.error("Evening manifest handoff requires a next-day session")
            data = stage_local_manifest(root, ARCHIVE, args.stage_manifest.with_name("local.json"),
                                        str(days[days.searchsorted(target)-1]))
        if data is None:
            options = {"from_manifest":args.from_manifest} if args.from_manifest else {}
            if args.stage_manifest:
                options["save_manifest"] = args.stage_manifest
            data = sync(root,ARCHIVE,cutoff=cutoff,overnight=args.overnight,**options)
    except (InputsUnavailable, SyncError, OSError, KeyError, ValueError) as exc:
        print(json.dumps({"status":"input_unavailable","reason":str(exc)},ensure_ascii=False))
        raise SystemExit(2) from None
    if args.overnight:
        data.update(day=today,target_session=target)
    print(json.dumps(data,ensure_ascii=False))


if __name__=="__main__":
    main()
