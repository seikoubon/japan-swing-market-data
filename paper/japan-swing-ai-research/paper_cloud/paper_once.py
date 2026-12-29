"""Single-pointer publication of a verified paper ledger and its processing receipts."""
from datetime import date
from hashlib import sha256
import gzip
import io
import json
import re
from zipfile import ZipFile


class Conflict(ValueError):
    """Never reinterpret a conflicting duplicate as an instruction to apply it again."""


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise Conflict("Invalid receipt hash")
    return value


class Events:
    """Only hashes leave the business adapter. ID never includes amount, run UUID, or runtime."""
    def __init__(self, previous=None):
        self.rows = {} if previous is None else {sha(k):sha(v) for k, v in previous.items()}

    def dump(self):
        return self.rows.copy()

    @staticmethod
    def identity(account, strategy, day, kind, key):
        parts = [account, strategy, day, kind, key]
        if not all(isinstance(v, str) and v.strip() for v in parts) or date.fromisoformat(day).isoformat() != day:
            raise ValueError("Invalid business key")
        return digest(encode(parts))

    def add(self, account, strategy, day, kind, key, payload):
        uid = self.identity(account, strategy, day, kind, key)
        body = digest(encode(payload))
        if uid in self.rows:
            if self.rows[uid] != body:
                raise Conflict(f"Conflicting paper {kind} {uid[:16]}")
            return False
        self.rows[uid] = body
        return True

    def correct(self, account, strategy, day, kind, key, old_hash, ticket, payload):
        """Append an explicit, predecessor-bound adjustment. Never replace a settled row."""
        uid = self.identity(account, strategy, day, kind, key)
        if self.rows.get(uid) != sha(old_hash) or not ticket.strip():
            raise Conflict("Incorrect predecessor or missing correction reference")
        return self.add(account, strategy, day, "correction", encode([uid,ticket]).decode(),
                        {"prior":old_hash, "adjustment":payload})


class Store:
    """read(key)->(bytes,etag); conditional(key,bytes,prior_etag_or_None)->new_etag."""
    def __init__(self, read, conditional, prefix="", hook=lambda point:None):
        self.read, self.conditional = read, conditional
        self.prefix, self.hook = prefix, hook

    def immutable(self, path, data):
        try:
            self.conditional(self.prefix + path, data, None)
        except Exception:
            # Retry after an ambiguous response or an object already present only on byte equality.
            if self.read(self.prefix + path)[0] != data:
                raise Conflict("Occupied immutable object")
        else:
            if self.read(self.prefix + path)[0] != data:
                raise Conflict("Incomplete upload")
        return self.prefix + path

    def cas(self, record, etag):
        path, data = self.prefix+"latest.json", encode(record)
        try:
            return self.conditional(path, data, etag)
        except Exception:
            raw, actual = self.read(path)
            if raw == data:
                return actual
            if actual != etag:
                raise Conflict("Stale paper generation. Reload before recalculating.")
            raise

    def events(self, record, projected=None):
        ref = record.get("once")
        if ref is None:
            return None  # old format, seed with the checked prior archive
        name = self.prefix + "events/" + sha(ref["sha256"]) + ".json.gz"
        if ref["key"] != name or type(ref["n"]) is not int or ref["n"] < 1:
            raise Conflict("Invalid generation reference")
        data = self.read(name)[0]
        if digest(data) != ref["sha256"]:
            raise Conflict("Receipt index checksum mismatch")
        log = json.loads(gzip.decompress(data))
        if (log["v"] != 1 or log["n"] != ref["n"] or log["ledger"] != record["sha256"]
                or log["parent"].get("once",{}).get("n",0) + 1 != log["n"]
                or log["parent"]["sha256"] != ref["base"]):
            raise Conflict("Receipt index does not belong to this ledger")
        delta = Events(log["events"])
        if "proof" not in log:
            return delta
        if projected is None or digest(encode(projected.rows)) != sha(log["proof"]):
            raise Conflict("Cannot reproduce receipt index from the committed bundle")
        return extends(delta, projected)

    def prepare(self, parent, record, data, events, previous=None):
        sig = digest(data)
        if sig != record["sha256"]:
            raise Conflict("Wrong ledger digest")
        self.hook("before_upload")
        key = self.immutable(f"objects/{sig}.zip", data)
        self.hook("after_upload")
        n = parent.get("once",{}).get("n",0)+1
        log = dict(v=1, ledger=sig, n=n, parent=parent, events=events.dump())
        if previous is not None:
            extends(previous,events)
            log["proof"] = digest(encode(events.rows))
            if "once" in parent:
                log["events"] = {k:v for k,v in events.rows.items() if k not in previous.rows}
        index = gzip.compress(encode(log),
                              compresslevel=2, mtime=0)
        name = self.immutable(f"events/{digest(index)}.json.gz", index)
        return dict(record, key=key, once=dict(n=n, base=parent["sha256"], key=name, sha256=digest(index)))

    def commit(self, record, etag):
        self.hook("before_cas")
        new = self.cas(record, etag)
        self.hook("after_cas")
        return record, new

    def send(self, record, etag, payload, publish):
        raw, actual = self.read(self.prefix+"latest.json")
        if etag != actual or json.loads(raw)["sha256"] != record["sha256"]:
            raise Conflict("Refuse to publish a stale journal")
        result = publish(payload)
        self.hook("after_journal")
        if result.get("verified") is not True:
            raise Conflict("Unverified journal")
        sha(result["digest"])
        return result


# Per-account day records are the authoritative transaction boundary. Separate sub-receipts
# identify individual effects without creating a second, writable account balance.
KINDS = {
    "orders":"order", "opening_orders":"order", "sell_orders":"order", "confirmed_close_orders":"order",
    "order":"order", "reservations":"reserve", "reserved":"reserve", "reservation":"reserve",
    "releases":"release", "fills":"fill", "trades":"fill", "executions":"fill",
    "partial_fills":"partial", "opening":"fill", "buys":"fill", "sales":"settlement",
    "settled_trades":"settlement", "closed_trades":"settlement", "exits":"settlement",
    "positions":"holding", "held":"holding", "holdings":"holding", "cash":"cash",
    "settle":"unsettled", "rights":"right", "claims":"claim", "nav":"nav", "equity":"nav",
    "realized":"realized", "pnl":"realized", "unrealized":"unrealized", "events":"event",
    "action_history":"action_evidence", "dividends":"dividend", "dividend_income":"dividend",
    "fees":"borrow_fee", "contracts":"contract", "clearing":"clearing",
}
DAY_FILES = {"closing.json", "plan.json", "morning.json", "decision.json", "confirmation.json",
             "buy-confirmation.json", "candidate.json", "confirmed.csv", "fills.csv", "trades.csv"}
MULTI = {"accounts","states","executions","closed_trades","checkpoint"}
DETAIL = {"accounts","states","executions","closed_trades","checkpoint","account","state",
          "logs","opening","close","payload","jg","morning","daily"}


def _effects(out, account, strategy, day, phase, row):
    """Paths include native order/position keys plus a branch per partial execution."""
    def walk(node, acct, strat, path, tag="", category=""):
        if isinstance(node,list):
            match = {}
            for item in node:
                if isinstance(item,dict):
                    fields = ("order_id","position_id","event_id","fill_id","id","code","side","session","entry_day",
                              "entry_date","strategy","account")
                    idpart = encode({k:item[k] for k in fields if k in item}).decode()
                else:
                    idpart = ""
                seq = match.get(idpart,0)
                if seq and isinstance(item,dict) and (category=="action_evidence" or item.get("fill_id")
                        or (category=="order" and item.get("order_id"))):
                    raise Conflict("Duplicate instruction in a single transaction")
                match[idpart] = seq+1
                walk(item,acct,strat,[*path,idpart,seq],category=category)
            return
        if isinstance(node,dict):
            acct = str(node.get("account") or acct) if isinstance(node.get("account"),str) else acct
            strat = str(node.get("strategy") or strat)
        if category:
            out.add(acct,strat,day,category,encode(path).decode(),node)
        if not isinstance(node,dict):
            return
        # Copies of the same history can occur on fills, exits and later checkpoints.
        # The terms are once per account/code/ex-date, sizing remains per position.
        for event in node.get("action_history",[]):
            terms = {k:v for k,v in event.items() if k not in ("before","after","old_lot")}
            out.add(acct,strat,event["date"],"action",event["id"],terms)
            if node.get("position_id") or node.get("entry_day"):
                key = encode([event["id"],node.get("position_id"),node.get("entry_day")]).decode()
                out.add(acct,strat,event["date"],"action_quantity",key,event)
        for name,value in node.items():
            if tag in MULTI and isinstance(value,(dict,list)) and name not in KINDS:
                walk(value,acct+"/"+name,name,[*path,name],category=KINDS.get(tag,""))
            elif name in KINDS or name in DETAIL:
                walk(value,acct,strat,[*path,name],name,KINDS.get(name,"") if name not in MULTI else "")
            elif tag in {"held","rights","settle","claims","positions"} and isinstance(value,dict):
                walk(value,acct,strat,[*path,name],category=KINDS[tag])
    out.add(account,strategy,day,"close" if phase.startswith(("closing","settlement","days")) else "plan",
            phase,row)
    walk(row,account,strategy,[phase])


def _earnings(raw, out, scratch):
    import sqlite3
    from contextlib import closing
    from pathlib import Path
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=scratch) as folder:
        path = Path(folder).resolve()/"readonly.sqlite3"
        path.write_bytes(raw)
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            if db.execute("pragma quick_check").fetchall() != [("ok",)]:
                raise Conflict("Earnings ledger failed validation")
            for day,kind,stamp,sign,content in db.execute("select day,kind,recorded,hash,payload from events"):
                out.add("earnings","earnings",day,"source",kind,[stamp,sign,digest(content)])
                _effects(out,"earnings","earnings",day,kind,json.loads(gzip.decompress(content)))


def project(archive, scratch=None, stats=None):
    """Extract settled rows from a v1 bundle. Never open protected performance as structured data."""
    out = Events()
    if stats is not None:
        def counted(*args):
            if Events.add(out,*args):
                kind = args[3]
                stats[kind] = stats.get(kind,0)+1
                return True
            return False
        out.add = counted
    with ZipFile(io.BytesIO(archive)) as z:
        manifest = json.loads(z.read("manifest.json"))
        table = manifest["files"]
        if (not table or manifest.get("version") != 1 or len(z.namelist()) != len(table)+1
                or set(z.namelist()) != {*table,"manifest.json"}):
            raise Conflict("Incorrect archive membership")
        for path,details in table.items():
            raw = z.read(path)
            if digest(raw) != sha(details["sha256"]) or type(details["modified_ns"]) is not int:
                raise Conflict("Broken paper bundle member")
            if path.endswith("/journal.sqlite3"):
                _earnings(raw,out,scratch)
                continue
            if path in ("output/paper-no-rss/alpha.json","output/paper-no-rss/taiwan.json"):
                book = json.loads(raw)
                for acct,body in book.get("accounts",{"Taiwan":book}).items():
                    for phase in ("plans","days"):
                        for day,row in body[phase].items():
                            _effects(out,path,acct,day,phase,row)
                continue
            if path.startswith(("output/paper-no-rss/","output/paper-basic-pairs/replay/")) or "/r2/" in path:
                continue
            m = re.fullmatch(r"(.+)/(20\d\d-\d\d-\d\d)/([^/]+)",path)
            if m and m[3] in DAY_FILES:
                scope,day,name = m.groups()
                if scope.startswith("output/paper-buyback-end"):
                    out.add(scope,scope,day,"sealed",name,details["sha256"])
                elif name.endswith(".csv"):
                    out.add(scope,scope,day,"audit",name,details["sha256"])
                else:
                    _effects(out,scope,scope,day,name,json.loads(raw))
            elif path.startswith("reports/earnings-max-paper-20261123/live/overnight/"):
                _effects(out,"earnings","earnings",path.rsplit("/",1)[1][:-5],"overnight",json.loads(raw))
    if not out.rows:
        raise Conflict("No settled business evidence in archive")
    return out


def extends(before, after):
    """Old IDs must survive byte-for-business-byte. New branch IDs are allowed."""
    for key,sig in before.rows.items():
        if after.rows.get(key) != sig:
            raise Conflict("Removed or changed sealed paper event "+key[:16])
    return after


def r2(client,bucket,prefix,read_bytes):
    """S3-compatible API; ETags remain opaque including the quote characters."""
    def read(key):
        return read_bytes(client,bucket,key)
    def conditional(key,raw,etag):
        cond = {"IfNoneMatch":"*"} if etag is None else {"IfMatch":etag}
        # Keep the original condition on every retry. R2 can throttle rapid writes to one key.
        import time
        for attempt in range(3):
            try:
                return client.put_object(Bucket=bucket,Key=key,Body=raw,**cond)["ETag"]
            except Exception as exc:
                status = getattr(exc,"response",{}).get("ResponseMetadata",{}).get("HTTPStatusCode")
                if status != 429 or attempt == 2:
                    raise
                time.sleep(1.1+attempt)
    return Store(read,conditional,prefix+"/")


class Live:
    """One hosted run. The authoritative state is always the remote, conditionally written pointer."""
    def __init__(self,store,current,etag,source,source_data,scratch,clock=None):
        import time
        self.clock = clock or time.time
        self.store = store
        self.scratch = scratch
        self.etag = etag
        self.current = json.loads(encode(current))
        if current.get("once_sending_until",0) > self.clock():
            raise Conflict("A journal send is still in flight")
        if digest(source_data) != sha(source["sha256"]):
            raise Conflict("Source archive mismatch")
        self.input = None
        if source["sha256"] == current["sha256"]:
            data = source_data
        else:
            if source.get("parent") != current["sha256"]:
                raise Conflict("Incoming is not based on current")
            data = store.read(current["key"])[0]
            if digest(data) != sha(current["sha256"]):
                raise Conflict("Wrong incoming parent archive")
            self.input = source_data
        self.previous = project(data,scratch)
        if "once" in current:
            store.events(current,self.previous)
        self.source = self.previous if self.input is None else extends(self.previous,project(self.input,scratch))

    def check(self,etag,incoming_etag):
        if self.etag != etag or self.store.read(self.store.prefix+"incoming.json")[1] != incoming_etag:
            raise Conflict("The source ledger changed before commit")

    def _commit(self,record,etag,incoming_etag):
        self.check(etag,incoming_etag)
        record,actual = self.store.commit(record,etag)
        self.current = json.loads(encode(record))
        self.etag = actual
        return record,actual

    def save(self,record,etag,incoming_etag,data=None):
        self.check(etag,incoming_etag)
        record = dict(record)
        record.pop("once_sending_until",None)
        record.pop("once_sending_claim",None)
        if data is None and record["sha256"] != self.current["sha256"]:
            data = self.input
            if data is None:
                raise Conflict("Changing ledgers requires an archive")
        if data is not None:
            proposal = extends(self.source,project(data,self.scratch))
            if record.get("parent") not in (self.current["sha256"],digest(self.input) if self.input else None):
                if data is not self.input:
                    raise Conflict("Unexpected ledger parent")
            if data is self.input:
                record["parent"] = self.current["sha256"]
            record.pop("once_outbox",None)
            record = self.store.prepare(self.current,record,data,proposal,self.previous)
        else:
            if record["key"] != self.current["key"] or record.get("once") != self.current.get("once"):
                raise Conflict("A metadata write cannot replace the active ledger or receipt index")
            proposal = self.previous
        result = self._commit(record,etag,incoming_etag)
        self.previous = self.source = proposal
        self.input = None
        return result

    def deliver(self,record,etag,incoming_etag,payload,publish):
        """Pin the exact JSON (including generated), then send and require a verified full receipt."""
        self.check(etag,incoming_etag)
        if record["sha256"] != self.current["sha256"]:
            raise Conflict("Journal references an uncommitted generation")
        if not (record.get("overnight_journal_pending") or
                any(s.get("journal_pending") for s in record.get("session",{}).get("stages",{}).values())):
            raise Conflict("No journal pending")
        ref = self.current.get("once_outbox")
        if ref:
            name = self.store.prefix+"outbox/"+sha(ref["sha256"])+".json.gz"
            data = self.store.read(name)[0]
            if digest(data) != ref["sha256"] or ref["ledger"] != record["sha256"]:
                raise Conflict("Bad journal outbox")
            payload = json.loads(gzip.decompress(data))
        else:
            # Preserve insertion order, needed by the existing Node receipt digest.
            raw = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
            data = gzip.compress(raw,compresslevel=2,mtime=0)
            ref = {"sha256":digest(data),"ledger":record["sha256"]}
            self.store.immutable(f"outbox/{digest(data)}.json.gz",data)
        record["once_outbox"] = ref
        record["once_sending_until"] = int(self.clock()) + 120
        # Per-attempt fencing only. Business identity remains ledger + payload digest.
        from secrets import token_hex
        record["once_sending_claim"] = token_hex(16)
        self._commit(record,etag,incoming_etag)
        receipt = self.store.send(record,self.etag,payload,publish)
        record["once_delivered"] = {**ref,"digest":receipt["digest"]}
        record.pop("once_outbox")
        record.pop("once_sending_until")
        record.pop("once_sending_claim")
        return receipt
