"""Two independent cash paper books. Only the previous session enters the rankings."""
import sys
import json
import os
from datetime import datetime, timedelta
from hashlib import sha256
from math import floor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
FILE = "output/paper-no-rss/alpha.json"
FIRST = "2026-12-14"
CAPITAL = 5_000_000
NAMES = ("Alpha #2", "Alpha #26")
REF = "事後補算（参考値）"


def initial():
    return dict(cash=CAPITAL, nav=CAPITAL, realized=0, index_realized=0, positions=[])


def empty():
    return dict(first=FIRST, capital=CAPITAL, accounts={name:dict(plans={}, days={}) for name in NAMES})


def read(root):
    path = root / FILE
    if not path.exists():
        return empty()
    book = json.loads(path.read_bytes())
    if book["first"] != FIRST or book["capital"] != CAPITAL or set(book["accounts"]) != set(NAMES):
        raise ValueError("Alpha ledger mismatch")
    return book


def complete(root, through, target=None):
    try:
        return all((through < FIRST or through in a["days"]) and
                   (not target or target < FIRST or target in a["plans"])
                   for a in read(root)["accounts"].values())
    except (ValueError, KeyError, OSError, TypeError):
        return False


def price_limit(p):
    from bisect import bisect_right
    i = bisect_right((100,200,500,700,1000,1500,2000,3000,5000),p)
    return p + (30,50,80,100,150,300,400,500,700,1000)[i]


def rank_signals(df, sessions, blocked):
    import numpy as np
    import pandas as pd
    from market import MARKETS
    from numpy.lib.stride_tricks import sliding_window_view
    if len(sessions)!=30 or df.duplicated(["day","Code"]).any():
        raise ValueError("Incomplete or duplicate market panel")
    table = df.set_index(["day","Code"]).sort_index()
    def matrix(field):
        return table[field].unstack().reindex(sessions)
    listed = matrix("Mkt").isin(MARKETS) & matrix("ProdCat").eq("011")
    codes = listed.columns
    def array(field):
        return matrix(field).where(listed).to_numpy(dtype=float,na_value=np.nan)
    o,c,h,v,va = map(array, ("O","C","H","Vo","Va"))
    q = np.nan_to_num(array("AdjFactor"),nan=1.).cumprod(0)
    ok = (o>0)&(c>0)&(v>0)&(va>0)&(matrix("ExRT").fillna("").to_numpy()!="3")
    if (ok.sum(1)<1000).any() or not (q>0).all():
        raise ValueError("Missing market session")
    med = pd.DataFrame(va).rolling(20).median().to_numpy()
    use = (pd.DataFrame(ok).rolling(20).sum().to_numpy()==20)&(c>=100)&(med>=50_000_000)
    vol = np.where(ok,v*q,np.nan)
    def rank(x):
        return pd.DataFrame(np.where(use,x,np.nan)).rank(axis=1,pct=True).to_numpy()
    def ts(x):
        z = sliding_window_view(x,5,axis=0)
        return np.where(np.isfinite(z).all(-1),
                        (1+(z[:,:,:4]<z[:,:,4:]).sum(-1)+.5*(z[:,:,:4]==z[:,:,4:]).sum(-1))/5,np.nan)
    def corr(a,b):
        x=a-a.mean(0)
        y=b-b.mean(0)
        good=(a.min(0)<a.max(0))&(b.min(0)<b.max(0))
        return np.where(good,np.clip((x*y).sum(0)/np.sqrt((x*x).sum(0)*(y*y).sum(0)),-1,1).round(9),np.nan)
    with np.errstate(all="ignore"):
        dv = np.log(vol)
        dv[2:] = (dv[2:]-dv[:-2]).round(12)
        a2 = -corr(rank(dv)[-6:],rank((c/q-o/q)/(o/q))[-6:])
        x,y = ts(vol),ts(np.where(ok,h/q,np.nan))
        a26 = -np.max([corr(x[t-5:t],y[t-5:t]) for t in range(len(x)-2,len(x)+1)],axis=0)
    names = matrix("CoName").iloc[-1]
    result={}
    for name,score in zip(NAMES,(a2,a26)):
        rows = np.flatnonzero(use[-1]&np.isfinite(score))
        if len(rows)<50:
            raise ValueError("Insufficient eligible shares")
        threshold = np.sort(score[rows])[int(len(rows)*.8)]
        ids = [i for i in rows if c[-1,i]<=4750 and score[i]>=threshold and codes[i] not in blocked]
        ids.sort(key=lambda i:(-score[i],-med[-1,i],codes[i]))
        result[name] = [dict(code=codes[i],company=str(names.iloc[i]),close=float(c[-1,i]),
                             score=float(score[i])) for i in ids[:10]]
    return result


def screen(db, calendar, decision, *, notices, cutoff):
    from paper_alpha_notices import exclusions
    end = calendar.index(decision)+1
    sessions = calendar[end-30:end]
    df = db.execute("""select m.Date::varchar as day,m.Code,m.CoName,m.Mkt,m.ProdCat,
         p.O,p.C,p.H,p.Vo,p.Va,p.AdjFactor,p.ExRT from master m
         left join prices p using(Date,Code)
         where m.Date between ? and ? and right(m.Code,1)='0'""",[sessions[0],decision]).df()
    if len(sessions)!=30 or set(df.loc[df["C"].notna(),"day"])!=set(sessions):
        raise ValueError("Incomplete Alpha price history")
    blocked=exclusions(decision,notices,cutoff)
    return rank_signals(df,sessions,blocked)


def plan(account, picks, state, day, decision, stamp, digest, reference):
    held={p["code"]:p for p in state["positions"]}
    keep={r["code"] for r in picks}
    sells=[dict(code=c,qty=p["qty"],company=p["company"]) for c,p in held.items()
           if c not in keep and not p.get("restricted")]
    free=state["cash"]
    budget=state["nav"]/10
    orders=[]
    for row in picks:
        if row["code"] in held or len(held)+len(orders)>=10 or free+1e-6<budget:
            continue
        price=row["close"]
        qty=100*floor(.095*state["nav"]/price/100+1e-9)
        if not qty:
            continue
        bound=min(budget/qty,price_limit(price))
        tick=1 if bound<=3000 else 5 if bound<=5000 else 10
        limit=tick*floor((bound+1e-9)/tick)
        orders.append(dict(**row,qty=qty,limit=limit,reserved=budget))
        free-=budget
    ticket=dict(account=account,day=day,decision=decision,sealed_at=stamp,manifest=digest,
                reference=reference,picks=picks,orders=orders,sells=sells,prior_nav=state["nav"],
                prior_cash=state["cash"])
    if not reference:
        from paper_conditions import guard
        guard(ticket,decision,day)
    return ticket


def settle(state, p, bars, tx):
    cash=state["cash"]
    realized=state["realized"]
    index_realized=state["index_realized"]
    fills=[]; skipped=[]; positions=[]
    exits={s["code"] for s in p["sells"]}
    for old in state["positions"]:
        pos=old.copy()
        code=pos["code"]
        b=bars.get(code,{})
        from paper_actions import adapt_qty
        pos=adapt_qty(pos,p["day"],b)
        qty=pos["qty"]/1
        pos["qty"]=round(qty,6)
        if b.get("factor",1)==1:pos["mark"]*=b.get("factor",1)
        if not b or b.get("hard") or abs(qty/100-round(qty/100))>1e-7:
            pos["restricted"]=True
        if code in exits:
            if b.get("sell") and not pos.get("restricted"):
                value=qty*b["open"]
                pnl=value-pos["cost"]
                edge=pos["cost"]*(tx[0]/pos["index_entry"]-1)
                cash+=value;realized+=pnl;index_realized+=edge
                fills.append(dict(code=code,side="sell",qty=qty,price=b["open"],cost=pos["cost"],
                                  pnl=pnl,index_pnl=edge))
                continue
            skipped.append(dict(code=code,side="sell",qty=qty,reason="寄り売却不可・保有継続"))
        if b.get("close") and not pos.get("restricted"):
            pos["mark"]=b["close"]
        positions.append(pos)
    for order in p["orders"]:
        code=order["code"];qty=order["qty"]
        b=bars.get(code,{})
        reason=None
        if not b.get("buy"):
            reason="寄り買付不可"
        elif b.get("factor",1)!=1 or b.get("exrt"):
            reason="分割等で注文単位変更・見送り"
        elif b["open"]>order["limit"]:
            reason="寄付指値超過"
        if reason:
            skipped.append(dict(code=code,side="buy",qty=qty,reason=reason))
            continue
        cost=qty*b["open"]
        cash-=cost
        positions.append(dict(code=code,company=order["company"],qty=qty,cost=cost,mark=b["close"],
                              entry=p["day"],index_entry=tx[0]))
        fills.append(dict(code=code,side="buy",qty=qty,price=b["open"],cost=cost))
    nav=cash+sum(q["qty"]*q["mark"] for q in positions)
    benchmark=index_realized+sum(q["cost"]*(tx[1]/q["index_entry"]-1) for q in positions)
    if cash < -1e-6 or len(positions)>10 or len({q["code"] for q in positions})!=len(positions):
        raise ValueError("Alpha cash or holdings mismatch")
    return dict(day=p["day"],nav=nav,cash=cash,realized=realized,positions=positions,
                benchmark=benchmark,index_realized=index_realized,daily=nav-state["nav"],fills=fills,
                skipped=skipped,reference=p["reference"])


def prices(db, day):
    tx=db.execute("select O,C from indices where Code='0000' and Date=?",[day]).fetchall()
    rows=db.execute("""select Code,O,C,Vo,AdjFactor,ExRT,
              UL='1' and O>=H, LL='1' and O<=L from prices where Date=?""",[day]).fetchall()
    if len(tx)!=1 or not all(x and x>0 for x in tx[0]) or sum(bool(r[2]) for r in rows)<1000:
        raise ValueError("Waiting for closing prices")
    bars={}
    for code,o,c,v,q,exrt,up,down in rows:
        hard=exrt=='3'
        valid=bool(o and o>0 and v and v>0 and not hard)
        if code in bars or (q is not None and q<=0):
            raise ValueError("Invalid daily prices")
        bars[code]=dict(open=o,close=c,factor=q,hard=bool(hard),exrt=exrt,buy=bool(valid and c and not up),
                        sell=valid and not down)
    return bars,tx[0]

def advance(book,db,calendar,through,target,now,digest):
    plans = [a["plans"] for a in book["accounts"].values()]
    starts = [max(a["days"],default="") for a in book["accounts"].values()]
    if len(set(starts))!=1:
        raise ValueError("Alpha closing dates differ")
    pending=[d for d in calendar if FIRST<=d<=through and d>starts[0]]
    for d in pending+([target] if target and target>=FIRST else []):
        exists = [d in group for group in plans]
        if any(exists) and not all(exists):
            raise ValueError("Alpha plan incomplete")
        prior=calendar[calendar.index(d)-1]
        if not all(exists):
            from paper_alpha_notices import JST, load_seed, refresh
            previous = book.get("official_notices") or load_seed()
            notices = refresh(previous, prior)
            observed = datetime.fromisoformat(notices["checked_at"])
            refreshed = previous["through"] < prior
            if refreshed and d > through and observed.date() > now.date():
                raise ValueError("Alpha notice check crossed the confirmation date")
            sealed = max(now, observed) if refreshed and d > through else now
            cutoff = min(sealed, datetime.fromisoformat(d+"T00:00:00").replace(tzinfo=JST)-timedelta(microseconds=1))
            chosen=screen(db,calendar,prior,notices=notices,cutoff=cutoff)
            prepared = {}
            for name in NAMES:
                a=book["accounts"][name]
                state=initial() if d==FIRST else a["days"][prior]
                prepared[name]=plan(name,chosen[name],state,d,prior,sealed.isoformat(),digest,d<=through)
                prepared[name]["notice_cutoff"] = cutoff.isoformat()
                prepared[name]["notice_through"] = prior
            book["official_notices"] = notices
            for name in NAMES:
                book["accounts"][name]["plans"][d] = prepared[name]
        if d<=through:
            bars,tx=prices(db,d)
            settled = {}
            for name in NAMES:
                a=book["accounts"][name]
                state=initial() if d==FIRST else a["days"][prior]
                instr=a["plans"][d]
                if instr["decision"]!=prior or instr["prior_nav"]!=state["nav"]:
                    raise ValueError("Incorrect plan basis")
                settled[name]=settle(state,instr,bars,tx)
            for name in NAMES:
                book["accounts"][name]["days"][d]=settled[name]


def step(job, calendar, now, root=ROOT, data=None):
    from research_workspace import temporary_duckdb
    from r2_cache import FileLock, publish
    path=root/FILE
    result=dict(step="Alpha #2 / #26",failed=False,status="complete")
    try:
        today=now.date().isoformat()
        morning=job=="prior-close"
        through=max(d for d in calendar if d<today or (not morning and d==today))
        tomorrow=(now.date()+timedelta(days=1)).isoformat()
        target=tomorrow if not morning and tomorrow in calendar else None
        from paper_drafts import EARLY, next_session
        if EARLY and not morning and today in calendar and now.hour==20:
            target=next_session(today,calendar)
        if complete(root,through,target):
            return result
        if not morning and now.hour<20:
            raise ValueError("Outside decision window")
        path.parent.mkdir(parents=True,exist_ok=True)
        data=data or root.parent/"japan-swing-trading/data"
        digest=sha256(Path(os.environ["PAPER_CLOUD_MARKET_MANIFEST"]).read_bytes()).hexdigest()
        if json.loads((data/"state.json").read_bytes())["incremental_update"]["end"]<through:
            raise ValueError("Waiting for previous market close")
        with FileLock(str(path)+".lock",timeout=4), temporary_duckdb(threads=2) as db:
            book=read(root)
            prior=max(book["accounts"][NAMES[0]]["days"],default="")
            anchor=max(FIRST,prior)
            lo=calendar[max(0,calendar.index(anchor)-31)][:7]
            for name in ("prices","indices","master"):
                parts=sorted(str(f) for f in (data/"clean"/name).glob("*.parquet") if lo<=f.stem<=through[:7])
                db.read_parquet(parts,union_by_name=True).create_view(name)
            try:
                advance(book,db,calendar,through,target,now,digest)
            finally:
                # If JPX is unavailable, retain any completed closes and leave new plans pending.
                if book!=read(root):
                    publish(path,book)
                    result.update(ledger_changed=True,journal_revision=True)
    except Exception as exc:
        result.update(failed=True,status="pending",reason=type(exc).__name__)
    return result


def append_alpha(root,records,plans,make_record,trade,holding):
    from scripts.paper_journal_results import realized_on_sales
    book=read(root)
    by_day={g["date"]:g for g in plans}
    for name in NAMES:
        account=book["accounts"][name]
        records.append(make_record("2026-12-11",name,"登録済み・開始前",0,0,nav=CAPITAL,
            base=CAPITAL,realized=0,holdings=0,notice="12月13日登録。12月14日開始。現物500万円、最大10銘柄。"))
        for d,p in sorted(account["plans"].items()):
            if p["reference"]:
                continue
            if d not in by_day:
                by_day[d]=dict(date=d,as_of=p["decision"],accounts=[])
                plans.append(by_day[d])
            rows=[dict(code=o["code"],company=o["company"],strategy=name,side=side,
                       shares=o["qty"],timing="寄付成行" if side=="sell" else f"寄付指値 {o['limit']:,}円")
                  for side,items in [("sell",p["sells"]),("buy",p["orders"])] for o in items]
            if p.get("conditions"):
                for row,o in zip(rows[len(p["sells"]):],p["orders"]):
                    row.update(lock=o["reserved"],reference=o["close"],upper=o["limit"],status="確定")
                rows.extend(dict(code=o["code"],company=o["company"],strategy=name,side="buy",
                                 shares=None,lock=0,status="保留",timing="保留",action=o["hold"]) for o in p.get("withheld",[]))
            by_day[d]["accounts"].append(dict(account=name,prepared_jst=p["sealed_at"],rows=rows,
                note=f"前夜確定。{p['decision']}引けの現金 {p['prior_cash']:,.0f}円。売却予定額は再利用しません。"))
        for d,s in sorted(account["days"].items()):
            trades=[trade(x["code"],x["side"],"日足理論約定",shares=x["qty"],entry=x["cost"]/x["qty"],
                          exit_price=x["price"] if x["side"]=="sell" else None,pnl=x.get("pnl"),
                          topix=x.get("index_pnl"),strategy=name) for x in s["fills"]]
            trades.extend(trade(x["code"],x["side"],"不成立",shares=x["qty"],strategy=name,
                                reason=x["reason"]) for x in s["skipped"])
            held=[holding(x["code"],x["qty"],x["cost"],x["entry"],x.get("restricted",False))
                  for x in s["positions"]]
            note=(REF+"。" if s["reference"] else "")+f"現金 {s['cash']:,.0f}円。同額TOPIX累計 {s['benchmark']:+,.0f}円。執行費用未計測。"
            if any(x.get("restricted") for x in s["positions"]):
                note+=" 権利・単元・上場状態の確認待ち。"
            row=make_record(d,name,REF if s["reference"] else "締め済み",len(trades),len(s["fills"]),
                            nav=s["nav"],base=CAPITAL,holdings=len(held),positions=held,realized=realized_on_sales(s["fills"]),
                            benchmark=s["benchmark"],notice=note,trades=trades)
            row["daily"]=s["daily"]
            records.append(row)
    plans.sort(key=lambda g:g["date"])
    return [dict(id=name,group="その他スイング",stopped=None) for name in NAMES]
