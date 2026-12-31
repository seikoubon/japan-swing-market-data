"""Atomic five-account session logic for use inside the existing hosted paper snapshot."""
import hashlib
import json
import math
import time
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from sector_books import ACCOUNTS,AUX,create,prepare,observe_open,close,tape
from sector_inputs import FIELDS

JST=timezone(timedelta(hours=9))
GROUP="業種3戦略比較"
VERSION="19時30分更新版"
TITLES={"POOL_10_min":"主検証。ABCの順に既保有込み各3枠を優先し、残りも同順で各5枠まで。共有10枠。",
        "A":"主対照。増益率加速だけで5枠。","SHARE_AC":"Bの効果を比較。ACの順に各3枠優先、各5枠まで。共有10枠。",
        "IND_ABC":"独立複利。A・B各1,666,667円、C 1,666,666円。各5枠。脚間重複可、余力移転なし。",
        "A_N10":"枠数の対照。増益率加速だけで10枠。"}
RULES={"A":"Aは累計営業増益率の前期差の業種中央値上位3業種",
       "B":"Bは増益企業比率の60市場日前からの変化上位3業種。両時点で社数条件を適用",
       "C":"Cは分割調整後の60市場日騰落率の業種平均下位3業種"}
COLUMNS={"prices":"Date Code C O H L Vo Va UL LL AdjFactor ExRT".split(),"master":"Date Code ProdCat S33 CoName".split(),
         "financials":FIELDS+["_row_hash"],"calendar":["Date","HolDiv"],"indices":["Date","Code","C"]}


def definitions():
    return [dict(id=k,group=GROUP,guide=dict(title=TITLES[k],
        signal="営業金曜の19時30分更新版。33業種、直近60市場日に有効5社以上。"+"。".join(RULES[a] for a in arms)+
               "。20日中15日以上の売買代金中央値順に業種を交互に選び、各30候補まで。",
        timing="前営業日20時台に単元・値幅上限で拘束し寄付で仮想買付。買付日を含め"+
               ("A・Cは10、Bは20" if "B" in arms else "10")+"市場日目の引けで決済。不成立の売却は持越し。"))
        for k,arms in ACCOUNTS.items()]


def declarations():
    return [dict(account=k,group=GROUP,version=1,code="sector_session.py",manual=False,optional=[],
        history="株価・業種120市場日以上、財務は比較期を含む初期保有版と訂正履歴、保有中の全権利。",
        minimum="120市場日と前年同期・前四半期の比較期",universe="当時の国内普通株、33業種",
        cutoff="営業金曜19時30分更新版を20時処理で21時前に固定。補完で再選定しない。",
        on_missing="新規保留、保有管理継続。基準値・特別値幅・単元・権利・停止の当日証跡必須。",
        datasets={key:dict(columns=col,min_month="all" if key=="calendar" else "2023-10" if key=="financials" else "2024-01",
                 min_morning="all" if key=="calendar" else "2023-10" if key=="financials" else "2024-01",required=True)
                 for key,col in COLUMNS.items()}) for k in ACCOUNTS]


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def local(value):
    t=datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t.astimezone(JST)


def next_stamp(previous):
    """Never alter a timestamp. Briefly await another real clock tick on a tie."""
    last=local(previous) if previous else None
    for _ in range(10):
        now=datetime.now(JST)
        if not last or now>last:
            return now.isoformat()
        if now<last:
            raise ValueError("clock reversed")
        time.sleep(.004)
    raise ValueError("clock not advancing")


def initial():
    return dict(enabled=False,stop=[],frozen={},reviews={},sessions={},checks={},last=None,
                books={n+suffix:create(n,bool(suffix)) for n in ACCOUNTS|AUX for suffix in ("","_T")})


def receipt(day,meta,now):
    base=local(day+"T00:00:00+09:00")
    cutoff=base+timedelta(hours=21)
    if not (base+timedelta(hours=20)<=now<cutoff and meta["phase"]=="evening" and
            meta["target"]==meta["through"]==day and meta["version"] and
            meta["snapshot"]==meta["generation"] and meta["snapshot"] and meta["history"] and
            meta["validated"] and meta["source"]==VERSION and meta["manifest"]):
        raise ValueError("market generation")
    if not base+timedelta(hours=19,minutes=30)<=local(meta["started"])<local(meta["available"])<=now:
        raise ValueError("market time")
    for key in ("financials","master","prices"):
        r=meta["receipts"][key]
        if (r["dataset"]!=key or not r["raw_sha256"] or len(r["raw_sha256"])!=len(r["pages"]) or
            any(len(v)!=64 for v in r["raw_sha256"]) or day not in r["scope"] or r["grade"]!="A" or r["status"]!="applied"
            or r["missing_keys"] or not r["pages"] or not r["complete"] or not r["normalized_sha256"] or
            r["raw"]!=[p["raw"] for p in r["pages"]] or len(set(r["raw"]))!=len(r["raw"]) or
            r["received_at"]!=r["pages"][-1]["received_at"] or r["count"]!=meta["counts"][key]):
            raise ValueError("incomplete "+key)
        stamps=[local(p["received_at"]) for p in r["pages"]]
        if not (local(meta["started"])<=local(r["started_at"])<=stamps[0] and
                all(x<y for x,y in zip(stamps,stamps[1:])) and stamps[-1]<local(r["saved_at"])<
                local(meta["recorded"])<local(meta["available"])<=now):
            raise ValueError("ambiguous receipt")
    if any(local(r["published"])>=cutoff or local(r["published"])>local(meta["receipts"]["financials"]["received_at"])
           for r in meta["rows"].values()):
        raise ValueError("late publication")


def freeze(state,day,calendar,meta,compute,*,clock=None,session="overnight"):
    if session!="overnight" or day not in calendar or date.fromisoformat(day).weekday()!=4 or not state["enabled"]:
        return None
    if day in state["frozen"]:
        return state["frozen"][day]
    if state["last"] and day<state["last"]:
        raise ValueError("retroactive decision")
    entry=dict(status="欠測",day=day,source=VERSION,signal=None)
    try:
        now=clock or datetime.now(JST)
        receipt(day,meta,now)
        j=calendar.index(day)
        if not calendar[j+1]>day:
            raise ValueError("calendar")
        signal=compute()
        if signal["day"]!=j or set(signal["picks"])!=set("ABC"):
            raise ValueError("invalid signal date")
        finished=clock or datetime.now(JST)
        if finished<now or finished>=local(day+"T21:00:00+09:00"):
            raise ValueError("late calculation")
        entry.update(frozen_at=finished.isoformat(),status="確定" if any(signal["picks"].values()) else "判定なし",
                     next=calendar[j+1],signal=deepcopy(signal),meta=deepcopy(meta))
    except (KeyError,IndexError,ValueError,TypeError) as exc:
        entry["reason"]=type(exc).__name__
    entry["digest"]=digest(entry)
    state["frozen"][day]=entry
    state["checks"].setdefault("初回金曜",day)
    return entry


def compare(state,day,revision,received,rows):
    original=state["frozen"][day]
    if "meta" not in original or local(received)<local(day+"T00:30:00+09:00")+timedelta(days=1):
        return None
    prev=original["meta"]["rows"]
    versions=state["reviews"].setdefault(day,{})
    if revision in versions:
        if versions[revision]["rows"]!=rows:
            raise ValueError("revision changed")
        return versions[revision]
    if versions:
        last=list(versions.values())[-1]
        if local(received)<=local(last["received"]):
            raise ValueError("out of order")
        prev=last["rows"]
    cutoff=local(day+"T21:00:00+09:00")
    added=rows.keys()-prev.keys()
    item=dict(received=received,rows=deepcopy(rows),first=not versions,
              late=sorted(k for k in added if local(rows[k]["published"])<cutoff),
              after=sorted(k for k in added if local(rows[k]["published"])>=cutoff),
              corrected={k:[prev[k],rows[k]] for k in sorted(prev.keys()&rows.keys()) if prev[k]!=rows[k]},
              removed=sorted(prev.keys()-rows.keys()))
    versions[revision]=item
    return item


def valid_term(info,day,at):
    try:
        return bool(info["day"]==day and info["source"] and info["confirmed"] is True and
                    local(info["available"])<=at and type(info["lot"]) is int and info["lot"]>0 and
                    math.isfinite(info["upper"]) and info["upper"]>=info["reference"]>0 and
                    info["action"] in ("none","split","consolidation","lot") and
                    ((info["action"]=="split" and Fraction(info["ratio"])>1) or
                     (info["action"]=="consolidation" and 0<Fraction(info["ratio"])<1) or
                     (info["action"] in ("none","lot") and Fraction(info["ratio"])==1)) and
                    type(info["special"]) is bool and type(info["tradable"]) is bool)
    except (KeyError,TypeError,ValueError,ZeroDivisionError):
        return False


def plan_night(state,previous,calendar,terms,*,clock=None,market=None):
    if previous not in calendar:
        return
    j=calendar.index(previous)+1
    day=calendar[j]
    if day in state["sessions"]:
        return
    if state["last"] and state["last"]!=previous:
        raise ValueError("unsettled prior session")
    at=clock or datetime.now(JST)
    if at.date().isoformat()!=previous or at.hour!=20:
        raise ValueError("outside evening window")
    decision=state["frozen"].get(previous,{})
    if decision and decision["digest"]!=digest({k:v for k,v in decision.items() if k!="digest"}):
        state["stop"].append("確定版改変")
        raise ValueError("changed decision")
    signal=decision.get("signal")
    requested={c for p in (signal or {}).get("picks",{}).values() for c in p}
    held={p["code"] for b in state["books"].values() for p in b["held"]}
    valid={c:terms[c] for c in requested|held if valid_term(terms.get(c),day,at)
           and local(terms[c]["available"]).date().isoformat()==previous}
    status=decision.get("status","判定なし")
    if date.fromisoformat(previous).weekday()==4 and not decision and state["enabled"]:
        status="欠測"
    if signal and (decision.get("next")!=day or not any(c in valid and not valid[c].get("sell_only") for c in requested) and requested):
        status="欠測"
    if state["stop"] or not state["enabled"]:
        status="新規停止"
    books=deepcopy(state["books"])
    def lookup(c):
        t=valid.get(c)
        return (t["upper"],t["lot"]) if t and t["tradable"] and not t.get("sell_only") else None
    sales={}
    for k,b in books.items():
        sales[k]=[]
        for p in b["held"]:
            t=valid.get(p["code"])
            q=Fraction(str(p["qty"]))*Fraction(t["ratio"] if t else 1)
            blocked=not t or not t["tradable"] or p.get("review") or (not b["fractional"] and q%t["lot"]!=0)
            if p["due"]<=j:
                sales[k].append(dict(p,qty=None if blocked else float(q),blocked=bool(blocked)))
        prepare(b,j,signal,lookup,enabled=status=="確定")
    finished=clock or datetime.now(JST)
    if finished<at or finished>=local(previous+"T21:00:00+09:00"):
        raise ValueError("late plan")
    state["books"]=books
    pending={c:terms.get(c,{}).get("reason","条件未確認") for c in sorted(requested|held)
             if c not in valid or not valid[c]["tradable"] or valid[c].get("sell_only")}
    session=dict(status=status,at=finished.isoformat(),as_of=previous,terms=deepcopy(valid),
        market=market,pending=pending,sales=sales,decision=decision.get("digest"),
        orders={k:deepcopy(b["orders"]) for k,b in books.items()},
        skips={k:deepcopy(b["skips"]) for k,b in books.items()},
        inventory={k:dict(cash=b["cash"].copy(),held=deepcopy(b["held"])) for k,b in books.items()},
        free={k:deepcopy(b["available"]) for k,b in books.items()})
    session["hash"]=digest(session)
    state["sessions"][day]=session
    if signal and status in ("確定","判定なし"):
        state["checks"].setdefault("初回前夜",previous)


def check_plan(s):
    if s["hash"]!=digest({k:v for k,v in s.items() if k not in ("hash","ledger","topix","exceptions")}):
        raise ValueError("changed plan")


def settle(state,day,calendar,bars,release,benchmark,*,actual=None):
    session=state["sessions"][day]
    check_plan(session)
    if "ledger" in session:
        return
    j=calendar.index(day)
    if release<=j or release>=len(calendar) or not math.isfinite(benchmark) or benchmark<=0:
        raise ValueError("settlement calendar or TOPIX")
    books=deepcopy(state["books"])
    checks=state["checks"].copy()
    ledger={}
    exceptions={}
    def fill(c,q,buy):
        t=session["terms"].get(c)
        observed=actual.get(c,{}) if actual is not None else t
        if not t or not observed or not observed.get("tradable") or not t["tradable"] or (
            Fraction(observed["ratio"])!=Fraction(t["ratio"]) or observed["lot"]!=t["lot"]):
            exceptions[c]="権利・取引状況の不一致または確認不能"
            return None
        px=tape(bars[c],q,buy)
        if not px or (buy and px>t["upper"]):
            exceptions[c]="未成立・日足で確認不能"
            return None
        return px
    for k,b in books.items():
        if session["orders"][k]!=b["orders"]:
            state["stop"].append("事前数量変更")
            raise ValueError("changed order")
        for entry in b["orders"]:
            if entry["code"] not in bars:
                raise ValueError("missing execution evidence")
        for p in b["held"]:
            c=p["code"]
            t=session["terms"].get(c)
            observed=actual.get(c) if actual is not None else t
            if c not in bars or not observed or p.get("review"):
                p.update(blocked=True,review=True)
                exceptions[c]="権利・評価未確認。直前評価据置"
                continue
            q=Fraction(str(p["qty"]))*Fraction(observed["ratio"])
            if not b["fractional"] and q.denominator!=1:
                p.update(blocked=True,review=True)
                exceptions[c]="端株確認待ち"
                continue
            p.update(qty=float(q),lot=observed["lot"],blocked=not t or not t["tradable"])
            if j>=p["due"] and not any(row["arm"]==p["arm"] and row["code"]==c and row["qty"]==p["qty"]
                                       for row in session["sales"][k]):
                exceptions[c]="前夜の売却予定と不一致・持越し"
                p["blocked"]=True
        buys=observe_open(b,j,fill)
        review={p["code"] for p in b["held"] if p.get("review")}
        sold=close(b,j,lambda c:None if c in review else bars[c][1],fill,release)
        if k in ACCOUNTS:
            for p in sold:
                checks.setdefault("20日決済" if p["arm"]=="B" else "10日決済",day)
            if buys:
                checks.setdefault("初回買付",day)
        ledger[k]=dict(buys=deepcopy(buys),sold=sold,failed=b["failed"],skips=b["skips"],
                       nav=b["nav"],held=deepcopy(b["held"]),cash=b["cash"].copy(),
                       pending=deepcopy(b["pending"]),dd=b["nav"]/b["peak"]-1,
                       utilization=sum(p["mark"] for p in b["held"])/b["nav"],execution="未計測")
    if ledger["POOL_10_min"]["dd"]<=-.25 and "最大DD独立レビュー" not in state["stop"]:
        state["stop"].append("最大DD独立レビュー")
    if "初回前夜" in checks:
        checks.setdefault("初回引け",day)
    session.update(ledger=ledger,topix=benchmark,exceptions=exceptions)
    state.update(last=day,books=books,checks=checks)
    if "evaluation" not in state and j+1<len(calendar) and calendar[j+1][:7]!=day[:7]:
        from sector_journal import metrics
        report=metrics(state,calendar)
        if report["decision"]!="継続":
            state["evaluation"]=dict(day=day,report=report)
