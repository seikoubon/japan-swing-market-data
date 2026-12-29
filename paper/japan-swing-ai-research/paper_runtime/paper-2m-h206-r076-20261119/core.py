"""Shared, deterministic rules for historical accounts and the paper desk (no broker connection)."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
ROOT=WORK.parent
RULES=json.loads((HERE/"rules.json").read_bytes())
PREV=WORK/"h288-paper-pair-review-20261119"
DATA=Path(os.environ.get("SWING_DATA_DIR",str(Path.home()/"japan-swing-trading/data"))).resolve()
CACHE=Path(__file__).resolve().parents[2]/"paper_cloud/historical-overlap"
FIELDS=["strategy","rank","code","reference_close"]
QUOTE=["day","code","open","high","low","close","volume","ul","ll","factor","issue_ok","rights"]

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def now():return datetime.now(timezone.utc).isoformat(timespec="seconds")
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item()),encoding="utf8");tmp.replace(p)
def read(p):return json.loads(Path(p).read_bytes())
def csv(d,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    d.to_csv(p,index=False,encoding="utf-8-sig",compression="gzip" if p.suffix==".gz" else None)
def frame(p):return pd.read_csv(p,dtype={"code":str},keep_default_na=False,na_values=[""])
def upper(price):
    for edge,width in [(100,30),(200,50),(500,80),(700,100),(1000,150),(1500,300),(2000,400),(3000,500),(5000,700),(7000,1000)]:
        if price<edge:return price+width
    raise ValueError("Price exceeds frozen eligible universe")

def plan(watch,principal,nav,buy,short,buy_weight,slots,borrow=None):
    """No entry-day bar is accepted. Only prior-ranked names and broker input."""
    if not np.isfinite(nav) or nav<0:raise ValueError("Invalid previous cash")
    borrow=borrow or {};budget=min(float(principal),float(nav));out=[]
    sides=[("buy",buy,buy_weight)]+([("short",short,1-buy_weight)] if short else [])
    prior={side:[r for r in watch.get(strategy,[]) if r["rank"]<=slots] for side,strategy,_ in sides}
    opposing=({r["code"] for r in prior["buy"]}&{r["code"] for r in prior["short"]}) if short else set()
    for side,strategy,weight in sides:
        remaining=budget*weight;slot=remaining/slots
        for r in prior[side]:
            code=r["code"];ref=float(r["reference_close"]);lim=upper(ref);ticket=borrow.get((side,code),{})
            if not np.isfinite(ref) or ref<=0:raise ValueError("Missing decision close")
            capprice=float(ticket.get("max_open_yen") or lim)
            if not np.isfinite(capprice) or capprice<=0:raise ValueError("Invalid upper price")
            nominal=int(np.floor((slot+1e-8)/(100*ref)))*100
            state=ticket.get("borrow_status","unknown") if side=="short" else "na"
            if state not in ("available","unavailable","unknown","na") or (side=="short" and state=="na"):raise ValueError("Invalid borrow_status")
            rawfee=ticket.get("fee_per_share")
            fee=0. if rawfee in (None,"") else float(rawfee)
            if not np.isfinite(fee) or fee<0 or (side=="buy" and fee):raise ValueError("Invalid fee")
            qty=min(nominal,100*int(np.floor((remaining+1e-8)/(100*(capprice+fee)))))
            if code in opposing:status="opposing";qty=0
            elif nominal==0:status="under_lot";qty=0
            elif ticket.get("exclude",False):status="morning_skip";qty=0
            elif state=="unavailable":status="short_unavailable";qty=0
            elif not qty:status="reserve_shortfall"
            else:status="submit"
            reserve=qty*(capprice+fee);remaining-=reserve
            out.append(dict(strategy=strategy,side=side,rank=int(r["rank"]),code=code,reference_close=ref,slot_yen=slot,
                max_open_yen=capprice,nominal_shares=nominal,shares=qty,reserved_yen=reserve,planned_yen=qty*ref,plan_status=status,
                borrow_status=state,fee_per_share=fee,fee_basis="confirmed" if rawfee not in (None,"") else ("assumed_zero" if side=="short" else "na"),
                broker=ticket.get("broker",""),checked_at=ticket.get("checked_at","")))
        if remaining<-.001:raise AssertionError("Preopen reserve exceeds sleeve")
    return out

def execute(o,q):
    qty=o["shares"];side=o["side"];st=o["plan_status"]
    result=dict(open_yen=None,close_yen=None,filled=0,entry_yen=0.,trading_pnl=0.,special_fee=0.,pnl=0.,locked_exit=False,bound_exception=False)
    if not qty:return dict(**result,status=st)
    if not q or not np.isfinite(q["open"]) or not q["open"]>0 or not q["issue_ok"] or q["rights"] or q["factor"]!=1:
        return dict(**result,status="no_open_or_corporate_action")
    op=float(q["open"]);cl=float(q["close"])
    if not np.isfinite(cl) or cl<=0:raise ValueError("Missing closing print on submitted order "+o["code"])
    flat=op==cl==q["high"]==q["low"]
    if flat and (q["ul"] not in (0,1) or q["ll"] not in (0,1)):raise ValueError("Missing lock flags on flat print "+o["code"])
    result.update(open_yen=op,close_yen=cl)
    if flat and (q["ul"] if side=="buy" else q["ll"]):return dict(**result,status="entry_locked")
    gross=round(qty*op,4);raw=qty*(cl-op)*(1 if side=="buy" else -1)
    if abs(raw-round(raw))>1e-4:raise ValueError("Unexpected fractional yen price P&L")
    pnl=round(raw);fee=round(qty*o["fee_per_share"],4)
    result.update(filled=qty,entry_yen=gross,trading_pnl=pnl,special_fee=fee,pnl=pnl-fee,
        locked_exit=bool(flat and (q["ll"] if side=="buy" else q["ul"])),bound_exception=op>o["max_open_yen"]+1e-7)
    return dict(**result,status="filled")

def account_day(watches,quotes,spec,start,borrow=None):
    principal,b,s,w,k=spec;orders=plan(watches,principal,start,b,s,w,k,borrow)
    done=[dict(**o,**execute(o,quotes.get(o["code"]))) for o in orders]
    cash=start;summary=dict(start_nav=start)
    for side,weight in [("buy",w),("short",(1-w) if s else 0)]:
        rows=[a for a in done if a["side"]==side];gross=sum(a["entry_yen"] for a in rows);reserve=sum(a["reserved_yen"] for a in rows)
        summary[side+"_cap"]=min(start,principal)*weight;summary[side+"_reserved"]=reserve;summary[side+"_gross"]=gross
        summary[side+"_pnl"]=sum(a["pnl"] for a in rows);cash+=summary[side+"_pnl"]
        for key,fn in [("selected",lambda r:True),("under_lot",lambda r:r["plan_status"]=="under_lot"),("reserve_skips",lambda r:r["plan_status"]=="reserve_shortfall"),("submitted",lambda r:r["shares"]>0),("fills",lambda r:r["filled"]>0)]:
            summary[side+"_"+key]=sum(fn(r) for r in rows)
        if gross>summary[side+"_cap"]+1e-5:raise RuntimeError("Opening sleeve breach: frozen share count, account needs review")
    summary.update(nav=cash,pnl=cash-start,filled=sum(r["filled"]>0 for r in done),fees=sum(r["special_fee"] for r in done))
    return summary,done

