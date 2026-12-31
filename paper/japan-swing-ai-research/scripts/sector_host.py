"""Bindings to pinned paper inputs and immutable day files, independent of the broker."""
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from sector_session import VERSION, next_stamp, local, digest

BOOK="output/paper-industry-comparison"


def metadata(day, stamp, raw, history, manifest, rows, counts, started, available):
    """Take the exact byte strings verified in the paper runner, with a complete receipt for each dataset."""
    root=json.loads(raw)
    seq=json.loads(gzip.decompress(history))
    snap=hashlib.sha256(raw).hexdigest()
    clean={k:v for k,v in root["files"].items() if k.startswith("clean/") and k.endswith(".parquet")}
    canonical=json.dumps(clean,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
    if seq["state"]!="published" or seq["clean_sha256"]!=hashlib.sha256(canonical).hexdigest():
        raise ValueError("unpublished or inconsistent clean vintage")
    if (stamp["snapshot"]!=snap or stamp["source"]!="paper-market" or stamp["phase"]!="evening" or
        root["history"]!=hashlib.sha256(history).hexdigest() or seq["schema"]!=1 or
        not seq["code"]["git"] or not stamp["tree"] or not stamp["code"]):
        raise ValueError("unverified source")
    if not local(seq["recorded_at"])<=local(root["created_at"])<=local(available):
        raise ValueError("generation chronology")
    needed={}
    for key in ("prices","financials","master"):
        eligible=[r for r in seq["receipts"] if r["dataset"]==key and day in r["scope"]]
        if len(eligible)!=1:
            raise ValueError("absent or ambiguous daily receipt")
        r=eligible[0]
        if (r["method"] not in ("bulk","api") or len(r["raw"])!=len(r["raw_sha256"]) or
            any(root["files"].get(p)!=h for p,h in zip(r["raw"],r["raw_sha256"],strict=True)) or
            r["status"]!="applied" or (r["method"]=="bulk" and len(r["pages"])!=1)):
            raise ValueError("missing source proof")
        needed[key]=dict(r,complete=True)
    if len(rows)!=counts["financials"] or not manifest or any(root["files"].get(k)!=v for k,v in manifest.items()):
        raise ValueError("different input vintage")
    for dataset in ("financials","master","prices"):
        if "clean/"+dataset+"/"+day[:7]+".parquet" not in manifest:
            raise ValueError("missing monthly source")
    return dict(source=VERSION,phase=stamp["phase"],target=stamp["target"],through=stamp["through"],
                generation=snap,snapshot=stamp["snapshot"],history=root["history"],manifest=manifest,
                version=dict(market=seq["code"],tree=stamp["tree"],paper=stamp["code"]),
                validated=True,started=started,available=available,recorded=seq["recorded_at"],
                counts=counts,receipts=needed,rows=rows)


def persist(root,day,phase,value,previous=None):
    """Write once inside the isolated checkout. Existing hosted snapshot CAS owns remote publication."""
    if phase not in ("decision","plan","closing","confirmation"):
        raise ValueError("unknown phase")
    from datetime import date
    if date.fromisoformat(day).isoformat()!=day:
        raise ValueError("invalid date")
    directory=Path(root)/BOOK/day
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/(phase+".json")
    checksum=digest(value)
    if not path.exists():
        fd,tmp=tempfile.mkstemp(dir=directory,suffix=".part")
        try:
            with os.fdopen(fd,"wb") as f:
                encoded=json.dumps(dict(hash=checksum,recorded=next_stamp(previous),payload=value),
                    allow_nan=False,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
                f.write(encoded)
                f.flush()
                os.fsync(f.fileno())
            try:
                if os.name=="nt":
                    # Windows rename fails when the destination exists.
                    os.rename(tmp,path)
                else:
                    os.link(tmp,path)
            except FileExistsError:
                pass
        finally:
            Path(tmp).unlink(missing_ok=True)
    result=json.loads(path.read_bytes())
    if result["hash"]!=checksum or digest(result["payload"])!=checksum:
        raise ValueError("conflicting immutable ledger")
    if previous and local(result["recorded"])<=local(previous):
        raise ValueError("receipt order")
    return result["recorded"]
