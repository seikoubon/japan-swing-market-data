"""Copy and verify the existing paper books without editing the source ledgers."""

import argparse
from contextlib import closing
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


BOOKS = (
    "reports/earnings-max-paper-20261123/live",
    "workplace/paper-holdout-20261120/desk",
    "workplace/paper-holdout-20261120/overnight",
    "workplace/paper-nz001-swing-20261124/desk",
    "workplace/paper-2m-h206-r076-20261119/desk/refill-live",
    "output/paper-basic-pairs",
    "output/paper-idr26",
    "output/paper-no-rss",
    "output/paper-s2-d",
    "output/paper-topix-friday",
    "output/paper-practical",
    "output/paper-industry-comparison",
    "output/paper-pbr-action",
    "output/paper-buyback-end",
    "output/paper-rotation",
    "output/paper-legacy-shared",
)
RETIRED_BOOK = "output/sector-etf-paper/"


def allowed(name, *, legacy=False):
    path = PurePosixPath(name)
    return (
        path.as_posix() == name and not path.is_absolute() and not {"..", "."}.intersection(path.parts)
        and not any(char in name for char in "\\:\0")
        and (any(name.startswith(folder + "/") for folder in BOOKS)
             or (legacy and name.startswith(RETIRED_BOOK)))
        and path.suffix in {".sqlite3", ".json", ".csv", ".gz", ".parquet"}
        and not any(part.startswith(".") for part in path.parts)
    )


def physical(name):
    # On-disk folders are operational. ZIP member names are an existing persistence contract.
    for folder in BOOKS:
        if name==folder or name.startswith(folder+"/"):
            return "paper_runtime/"+name.split("/",1)[1] if folder.startswith(("reports/","workplace/")) else name
    raise ValueError("Unknown operational book")

def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(root):
    entries = {}
    for folder in BOOKS:
        path = root / physical(folder)
        if not path.is_dir():
            continue
        for source in path.rglob("*"):
            name = folder + "/" + source.relative_to(path).as_posix()
            if source.is_file() and allowed(name):
                if source.resolve() != source or source.is_symlink():
                    raise ValueError(f"Linked paper book file: {name}")
                entries[name] = digest_file(source), source.stat().st_mtime_ns
    return entries


def sqlite_backup(source, dest):
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(dest)) as copy:
            src.backup(copy)
            if copy.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("Paper journal backup failed SQLite integrity check")


def sqlite_content(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return sha256("\n".join(db.iterdump()).encode("utf-8")).hexdigest()


def capture(root, archive):
    root, archive = root.resolve(), archive.resolve()
    if archive.exists():
        raise FileExistsError(archive)
    before = inventory(root)
    if not before:
        raise ValueError("No paper books found")
    with TemporaryDirectory() as sandbox:
        scratch = Path(sandbox)
        staged = scratch / "books.zip"
        entries = {}
        with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=3) as output:
            for name, (digest, mtime) in sorted(before.items()):
                source = root / physical(name)
                if source.suffix == ".sqlite3":
                    copy = scratch / "journal.sqlite3"
                    sqlite_backup(source, copy)
                    if sqlite_content(source) != sqlite_content(copy):
                        raise ValueError(f"Paper journal changed while being copied: {name}")
                    entries[name] = {"sha256": digest_file(copy), "modified_ns": mtime}
                    output.write(copy, name)
                    copy.unlink()
                else:
                    payload = source.read_bytes()
                    if sha256(payload).hexdigest() != digest:
                        raise ValueError(f"Paper book changed while being copied: {name}")
                    entries[name] = {"sha256": digest, "modified_ns": mtime}
                    output.writestr(name, payload)
            output.writestr("manifest.json", json.dumps({"version": 1, "files": entries}, sort_keys=True))
        if before != inventory(root):
            raise ValueError("Paper books changed during the snapshot. Retry between scheduled operations.")
        # The destination is created only after the source and archive have been verified.
        with archive.open("xb") as output, staged.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
    return {"files": len(entries), "bytes": archive.stat().st_size, "sha256": digest_file(archive)}


def restore(archive, dest):
    dest = dest.resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Restore requires an empty, isolated paper books directory")
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        entries = manifest["files"]
        names = bundle.namelist()
        if (manifest["version"] != 1 or not entries or len(names) != len(entries) + 1
                or set(names) != {"manifest.json", *entries}
                or not all(allowed(name, legacy=True) for name in entries)):
            raise ValueError("Invalid paper books bundle manifest")
        for name, record in entries.items():
            if (type(record.get("modified_ns")) is not int
                    or sha256(bundle.read(name)).hexdigest() != record.get("sha256")):
                raise ValueError(f"Invalid paper book hash: {name}")
        active = [name for name in entries if allowed(name)]
        for name in active:
            target = dest / physical(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(name))
            mtime = entries[name]["modified_ns"]
            os.utime(target, ns=(mtime, mtime))
    return len(active)


def compare(source, restored):
    source, restored = source.resolve(), restored.resolve()
    left, right = inventory(source), inventory(restored)
    if left.keys() != right.keys():
        raise ValueError("Restored paper book file set differs")
    for name, expected in left.items():
        matches = (sqlite_content(source / physical(name)) == sqlite_content(restored / physical(name))
                   if name.endswith(".sqlite3") else right[name] == expected)
        if not matches:
            raise ValueError(f"Restored paper book differs: {name}")
    return len(left)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", metavar="ZIP", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.scratch, prefix="paper-shadow-") as sandbox:
        scratch = Path(sandbox)
        archive = args.write or scratch / "books.zip"
        receipt = capture(args.root, archive)
        restore(archive, scratch / "restored")
        receipt["compared"] = compare(args.root, scratch / "restored")
        print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
