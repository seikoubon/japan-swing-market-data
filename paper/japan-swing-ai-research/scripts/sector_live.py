"""Single publication boundary for five forward-only cash books."""
from datetime import date,datetime
import gzip,hashlib,json,os
from pathlib import Path
from paper_conditions import assess,verified,next_session
from sector_session import (JST,ACCOUNTS,initial,freeze,compare,plan_night,settle,check_plan,digest,declarations,local)
from sector_host import BOOK,metadata,persist
from sector_market import load_friday
from research_workspace import temporary_duckdb

# One switch for all five. Pausing leaves exits and reconciliation running.
MODE="disabled"
FIRST="2027-01-08"


def load(root):
    path=Path(root)/BOOK/"current.json.gz"
    if not path.is_file():
        return None
    row=json.loads(gzip.decompress(path.read_bytes()))
    if digest(row["state"])!=row["hash"]:
        raise ValueError("ledger hash")
    return row["state"]


def save(root,s):
    folder=Path(root)/BOOK
    folder.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(dict(hash=digest(s),state=s),ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
    p=folder/"current.part"
    p.write_bytes(gzip.compress(raw,mtime=0))
    os.replace(p,folder/"current.json.gz")


def schema():
    import paper_requirements as req
    base=req.load()
    return req.validate(dict(base,strategies=sorted([*base["strategies"],*ACCOUNTS]),
        declarations=base["declarations"]+declarations()))


def quotes(clean,day):
    with temporary_duckdb(threads=1,memory_limit="256MB") as db:
        def path(k):
            return str(clean/k/(day[:7]+".parquet"))
        topix,=db.execute("select C from read_parquet(?) where Date=? and Code='0000'",[path("indices"),day]).fetchall()
        rows=db.execute("""select Code,CoName,ProdCat,O,C,H,L,Vo,Va,UL,LL,ExRT,AdjFactor from read_parquet(?) m
                join read_parquet(?) p using(Date,Code) where Date=?""",[path("master"),path("prices"),day]).fetchall()
    quotes={}
    bars={}
    for c,name,cat,o,cl,h,l,vol,val,ul,ll,kind,factor in rows:
        if c in bars:
            raise ValueError("duplicate quote")
        bars[c]=(o or 0,cl or 0,h or 0,l or 0,vol or 0,val or 0,int(ul or 0),int(ll or 0))
        quotes[c]=dict(close=cl,name=name,domestic=cat=="011" and c.endswith("0"),
                   locked=not cl or (h==l and "1" in (ul,ll)),exrt=kind,factor=factor)
    if not quotes:
        raise ValueError("no marks")
    return topix[0],quotes,bars


def actuals(s,quotes,day,suspended):
    import paper_actions
    out={}
    for c in set(s["terms"])|set(s["pending"]):
        q=quotes.get(c)
        if not q or not q["domestic"]:
            continue
        try:
            event=paper_actions._terms(c,day,q,100)
            ratio=event["ratio"] if event else "1"
            out[c]=dict(lot=100,ratio=ratio,tradable=c not in suspended)
        except paper_actions.Hold:
            continue
    return out


def audit_financials(state,clean,stamp,at,fetch=None):
    for day,decision in sorted(state["frozen"].items(),reverse=True):
        if day>=at.date().isoformat() or not decision.get("meta"):
            continue
        if (at.date()-date.fromisoformat(day)).days>31:
            break
        file=clean/"financials"/(day[:7]+".parquet")
        if not file.is_file():
            continue
        if fetch and not state["reviews"].get(day):
            try:
                morning=json.loads(fetch("paper-market/conditions/"+day+"/first-morning.json"))
                proof=morning.pop("sha256")
                if proof!=hashlib.sha256(json.dumps(morning,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest():
                    raise ValueError("revision hash")
                if morning["day"]!=day or local(morning["observed"])>at:
                    raise ValueError("revision date")
                compare(state,day,morning["snapshot"],morning["observed"],morning["rows"])
            except Exception:
                state["checks"].setdefault("確報の初回受領未確認",day)
        version=stamp["snapshot"]
        if version in state["reviews"].get(day,{}):
            continue
        with temporary_duckdb(threads=1,memory_limit="192MB") as db:
            data=db.execute("select DiscNo,DiscTime,_row_hash from read_parquet(?) where DiscDate=?",[str(file),day]).fetchall()
        rows={str(k):dict(hash=h,published=local(day+"T"+t+"+09:00").isoformat()) for k,t,h in data}
        if len(rows)!=len(data):
            raise ValueError("ambiguous disclosures")
        old=state["reviews"].get(day,{})
        if old and list(old.values())[-1]["rows"]==rows:
            continue
        compare(state,day,version,at.isoformat(),rows)


def evening(state,day,calendar,clean,stamp,bundle,get_meta,clock=None):
    target=next_session(day,calendar)
    if not target or target in state["sessions"]:
        return
    if state["calendar"] and calendar[:calendar.index(day)+1]!=[x for x in state["calendar"] if x<=day]:
        raise ValueError("calendar revision")
    state["calendar"]=calendar
    state["enabled"]=MODE=="active"
    j=calendar.index(day)
    for trade,s in sorted(state["sessions"].items()):
        if trade>day or "ledger" in s:
            continue
        topix,q,bars=quotes(clean,trade)
        halts=((bundle or {}).get("evidence",{}).get("halts",{}).get("data") or [])
        suspended={r["code"] for r in halts if r["effective"]==trade}
        for orders in s["orders"].values():
            for order in orders:
                bars.setdefault(order["code"],(0,)*8)
        settle(state,trade,calendar,bars,calendar.index(trade)+2,topix,actual=actuals(s,q,trade,suspended))
    if state["last"] and state["last"]!=day:
        for missing in calendar[calendar.index(state["last"])+1:j+1]:
            # No prior seal: keep all positions, issue no orders, record a missing night.
            i=calendar.index(missing)
            from sector_books import prepare
            for b in state["books"].values():
                prepare(b,i,None,None,enabled=False)
            gap=dict(status="欠測",as_of=calendar[i-1],at=(clock or datetime.now(JST)).isoformat(),
                     terms={},pending={p["code"]:"未確定" for b in state["books"].values() for p in b["held"]},
                     orders={k:[] for k in state["books"]},sales={k:[] for k in state["books"]},
                     free={k:b["cash"] for k,b in state["books"].items()},skips={k:[] for k in state["books"]},gap=True)
            gap["hash"]=digest(gap)
            state["sessions"][missing]=gap
            topix,q,bars=quotes(clean,missing)
            settle(state,missing,calendar,bars,i+2,topix,actual=actuals(gap,q,missing,set()))
    topix,q,bars=quotes(clean,day)
    if date.fromisoformat(day).weekday()==4 and state["enabled"]:
        try:
            meta,compute=get_meta()
        except Exception:
            meta,compute={},None
        freeze(state,day,calendar,meta,compute,clock=clock)
    signal=state["frozen"].get(day,{}).get("signal") or {}
    codes={c for picks in signal.get("picks",{}).values() for c in picks}
    codes.update(p["code"] for b in state["books"].values() for p in b["held"])
    previous=state.get("special",[])
    terms={c:assess(bundle,target,c,q.get(c,{}),previous_special=c in previous) for c in codes}
    # Missing optional data cannot manufacture a buy. Existing holdings can still
    # submit a conditional exit, matched only if the observed lot and ratio agree.
    if not bundle or not bundle.get("complete"):
        for code in {p["code"] for b in state["books"].values() for p in b["held"]}:
            mark=q.get(code,{})
            if not mark.get("domestic") or not mark.get("close") or mark["close"]<=0:
                continue
            terms[code]=dict(day=target,source=stamp["snapshot"],confirmed=True,
                available=(clock or datetime.now(JST)).isoformat(),company=mark["name"],reference=mark["close"],
                upper=mark["close"],lot=100,ratio="1",action="none",special=False,tradable=True,
                sell_only=True,description="前日評価・権利と取引状況一致時のみ決済",reason="規制未確認")
    if bundle:
        previous=[c for c in previous if c not in q or q[c]["locked"]]
        previous+= [r["code"] for r in (bundle["evidence"]["news"].get("data") or []) if "制限値幅" in r["title"]]
    state["special"]=sorted(set(previous))
    if j+20>=len(calendar) and signal:
        state["stop"].append("保有期限の取引暦不足")
    plan_night(state,day,calendar,terms,clock=clock,market=dict(stamp=stamp,
        jpx=(bundle or {}).get("sha256"),received=(bundle or {}).get("available")))


def registration():
    from sector_session import definitions
    return json.dumps(dict(schema=1,first=FIRST,accounts=definitions(),declarations=declarations(),state=initial()),
        ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()


def register(store):
    template=registration()
    sha=hashlib.sha256(template).hexdigest()
    raw=store.store.read("paper-overnight/v1/resources/"+sha)[0]
    if raw!=template:
        raise ValueError("registration pin")
    return json.loads(raw)["state"]


def stage_conditions(work,market,day):
    """One private read, shared with the existing isolated strategy processes."""
    from paper_market import stamp,BUCKET,MARKET_PREFIX,read_bytes
    path=work/"next-session.json"
    os.environ.pop("PAPER_NEXT_SESSION",None)
    os.environ.pop("PAPER_JPX_INDEX",None)
    os.environ.pop("PAPER_OUTLOOK",None)
    try:
        record=stamp(work)
        if record["through"]!=day or record["phase"]!="evening":
            return None
        if not path.exists():
            raw=read_bytes(market,BUCKET,MARKET_PREFIX+"/paper-market/conditions/"+day+"/"+record["snapshot"]+".json")[0]
            bundle=verified(raw,day,record,datetime.now(JST))
            path.write_bytes(raw)
        else:
            bundle=verified(path.read_bytes(),day,record,datetime.now(JST))
        os.environ["PAPER_NEXT_SESSION"]=str(path)
        from paper_conditions import outlook
        import paper_schedule
        target=next_session(day,paper_schedule.paper.paper_inputs.local_calendar())
        summary=outlook(bundle,target)
        destination=Path(__file__).resolve().parents[1]/"output/paper-no-rss"/day/"conditions.json"
        destination.parent.mkdir(parents=True,exist_ok=True)
        encoded=json.dumps(summary,sort_keys=True,ensure_ascii=False).encode()
        if not destination.exists():
            temp=destination.with_suffix(".part")
            temp.write_bytes(encoded)
            os.replace(temp,destination)
        if destination.read_bytes()!=encoded:
            raise ValueError("different outlook")
        os.environ["PAPER_OUTLOOK"]=str(destination)
        index=bundle["sources"].get("/news/static-archives-00.html")
        if index:
            try:
                dest=work/"jpx-index.html"
                if not dest.exists():
                    blob=read_bytes(market,BUCKET,MARKET_PREFIX+"/blobs/"+index["blob"])[0]
                    if hashlib.sha256(blob).hexdigest()!=index["blob"]:
                        raise ValueError("index hash")
                    dest.write_bytes(gzip.decompress(blob))
                if hashlib.sha256(dest.read_bytes()).hexdigest()==index["sha256"]:
                    os.environ["PAPER_JPX_INDEX"]=str(dest)
            except Exception:
                pass  # Alpha keeps its existing independent fallback.
        return bundle
    except Exception:
        return None


def run(root,day,calendar,work,market,data,session,store):
    if MODE=="disabled":
        return "disabled"
    from paper_market import stamp as stamp_for,BUCKET,MARKET_PREFIX,read_bytes
    def fetch(key):
        return read_bytes(market,BUCKET,MARKET_PREFIX+"/"+key)[0]
    state=load(root)
    now=datetime.now(JST)
    if now.date().isoformat()!=day:
        return "outside"
    stamp=stamp_for(work)
    clean=data/"clean"
    if session=="morning":
        if state:
            if day in state["sessions"]:
                check_plan(state["sessions"][day])
                state["checks"].setdefault("初回朝",day)
            audit_financials(state,clean,stamp,now,fetch)
            save(root,state)
        return "read-only-plan"
    if day not in calendar or now.hour!=20:
        return "outside"
    if state is None:
        if MODE!="active":
            return "paused"
        schema()
        state=dict(register(store),registered=day,calendar=calendar)
    if day<FIRST:
        save(root,state)
        return "ready"
    target=next_session(day,calendar)
    if target in state["sessions"]:
        check_plan(state["sessions"][target])
        return "sealed"
    if stamp["phase"]!="evening" or stamp["target"]!=day or stamp["through"]!=day:
        raise ValueError("market boundary")
    raw=(work/"market.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=stamp["snapshot"]:
        raise ValueError("market hash")
    doc=json.loads(raw)
    bundle=stage_conditions(work,market,day)
    def meta():
        if not bundle:
            raise ValueError("no confirmed sidecar")
        history=fetch("blobs/"+doc["history"])
        pins=json.loads((data/".remote.json").read_bytes())["materialized"]
        files={k:h for k,h in pins.items() if k.startswith(("clean/master/","clean/financials/","clean/prices/"))
               and doc["files"].get(k)==h and k[-15:-8]>="2024-01"}
        rows,counts,compute=load_friday(clean,day,calendar,files,schema=schema())
        return metadata(day,stamp,raw,history,files,rows,counts,bundle["started"],bundle["available"]),compute
    before={d for d,r in state["sessions"].items() if "ledger" in r}
    try:
        audit_financials(state,clean,stamp,now,fetch)
    except Exception:
        state["checks"].setdefault("後着照合保留",day)
    evening(state,day,calendar,clean,stamp,bundle,meta)
    from sector_journal import extend
    json.dumps(extend(dict(records=[],accounts=[],plans=[]),state,calendar,state["registered"]),allow_nan=False)
    for trade,s in state["sessions"].items():
        if "ledger" in s and trade not in before:
            persist(root,trade,"closing",dict(ledger=s["ledger"],exceptions=s["exceptions"],plan=s["hash"]))
    if day in state["frozen"]:
        persist(root,day,"decision",state["frozen"][day])
    plan=state["sessions"][target]
    recorded=persist(root,target,"plan",plan,plan["at"])
    if local(recorded).hour!=20:
        raise ValueError("late ledger")
    save(root,state)
    return "sealed"


def isolated(root,*args):
    if MODE=="disabled":
        return "disabled"
    import tempfile,shutil
    try:
        # All five books join the host's single snapshot commit, or none do.
        with tempfile.TemporaryDirectory(dir=args[2]) as scratch:
            stage=Path(scratch)
            prior=Path(root)/BOOK/"current.json.gz"
            if prior.exists():
                (stage/BOOK).mkdir(parents=True)
                shutil.copyfile(prior,stage/BOOK/prior.name)
            status=run(stage,*args)
            if status in ("outside","paused") or not (stage/BOOK).exists():
                return status
            moves=[]
            for src in (stage/BOOK).rglob("*.json"):
                dst=Path(root)/src.relative_to(stage)
                if dst.exists():
                    if dst.read_bytes()!=src.read_bytes():
                        raise ValueError("duplicate day")
                    continue
                dst.parent.mkdir(parents=True,exist_ok=True)
                moves.append((src,dst))
            prior.parent.mkdir(parents=True,exist_ok=True)
            placed=[]
            try:
                for src,dst in moves:
                    os.link(src,dst)
                    placed.append(dst)
                os.replace(stage/BOOK/prior.name,prior)
            except Exception:
                for dst in placed:
                    dst.unlink(missing_ok=True)
                raise
            return status
    except Exception as exc:
        print("::warning::Industry comparison pending ("+type(exc).__name__+")",flush=True)
        return "pending"
