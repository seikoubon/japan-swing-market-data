"""Frozen earnings/momentum ranking and paper-only, equal-notional settlement."""
import copy
from datetime import date, timedelta
import json
import math

import numpy as np
import pandas as pd
from source import Tape, earnings, frozen, hashjson, idea1
from japan_swing.backtest.execution import limit_width

ARMS = ("earnings_max","momentum")
CAPITAL = 5_000_000
SLOTS = 5
LOT = 100
BUFFER = .03
PARTICIPATION = .01


def initial():
    return {"cash":[CAPITAL,CAPITAL],"nav":[CAPITAL,CAPITAL],"open":[]}


def rankings(tape,e,day,used):
    t = tape.days[day]
    last = (date.fromisoformat(day)-timedelta(days=180)).isoformat()
    maximum, done, grid, other, n = idea1.prior_year(tape,e,int(day[:4])-1)
    i = grid.searchsorted(t)-1
    scores = [np.where(done<t,maximum,np.nan),tape.close_return(t-21,231,np.arange(len(tape.codes)))]
    pool = {}
    for k in range(t+1,t+11):
        for j,fq,fye in sorted(e.by_plan[tape.dates[k]]):
            key=(j,fq,fye)
            if key not in e.state:
                continue
            pub,_=e.state[key]
            if j in pool or not tape.sector[t-1,j] or pub<last:
                continue
            if idea1.matching_actual(tape,e,key,k,known_at=day) is not None:
                continue
            if n[i,j] < 120 or not np.isfinite(other[i,j]) or not all(np.isfinite(s[j]) for s in scores):
                continue
            pool[j]=(k,fq,fye,pub)
    ordered={}
    for arm,score in zip(ARMS,scores):
        table=[]
        elig=len(pool)//10
        for rank,j in enumerate(sorted(pool,key=lambda j:(-score[j],tape.codes[j])),1):
            k,fq,fye,pub=pool[j]
            code=tape.codes[j]
            last_signal=used.get((arm,code,fq,fye))
            seen=last_signal is not None and t-tape.days.get(last_signal,-1000)<=90
            enters=rank<=elig and k==t+10 and not seen
            table.append(dict(rank=rank,code=code,fq=fq,fye=fye,pub=pub,planned=tape.dates[k],
                              due=tape.dates[k-1],score=float(score[j]),top_decile=rank<=elig,
                              entry_due=k==t+10,repeated=seen,signal=enters))
        ordered[arm]=table
    return ordered


def prior(tape, t, code):
    j=tape.ids[code]
    i=t-1
    ref=float(tape.close[i,j])
    v=tape.volume[i-19:i+1,j]
    value=tape.value[i-19:i+1,j]
    if (not tape.sector[i,j] or tape.run[i,j]<20 or not (np.isfinite(value)&(value>0)).all()
            or not np.isfinite(ref) or ref<=0):
        return dict(reference=None,limit=None,cap=0.,reason="preceding_liquidity_unavailable")
    v_adj=v*tape.scale[i-19:i+1,j]/tape.scale[i,j]
    limit=ref*(1+BUFFER)
    cap=PARTICIPATION*min(float(v[-1])*limit,float(v_adj.mean())*limit,float(value[-1]),float(value.mean()))
    return dict(reference=ref,limit=limit,cap=cap,reason="ok")


def morning(feed, days, day, state, used, allow_entries=True):
    t=int(days.searchsorted(day))
    tape=Tape(feed,days,days[t-1])
    e, versions=earnings(feed,tape,day)
    order=rankings(tape,e,day,used) if allow_entries else dict.fromkeys(ARMS,[])
    prev=copy.deepcopy(state)
    # Reservation cash and slots are taken before any of today's change-driven opening exits.
    held=[{x["legs"][s]["code"] for x in prev["open"] if not x["legs"][s]["closed"]} for s in range(2)]
    candidates=[[r for r in order[a] if r["signal"] and r["code"] not in held[s]]
                for s,a in enumerate(ARMS)]
    available=list(state["cash"])
    pocket=max(0.,min(CAPITAL,*state["nav"])/SLOTS)
    reservations=[]
    for rank, pair in enumerate(zip(*candidates),1):
        if rank>SLOTS-len(prev["open"]):
            break
        ref=[prior(tape,t,r["code"]) for r in pair]
        budget=max(0.,min(pocket,*available))
        cap=min(budget,*(p["cap"] for p in ref))
        qty=[LOT*math.floor(cap/p["limit"]/LOT) if cap and p["limit"] else 0 for p in ref]
        legs=[{**r,**p,"shares":q,"reserved":q*p["limit"] if q else 0.}
              for r,p,q in zip(pair,ref,qty)]
        if min(qty)>=LOT:
            for side,leg in enumerate(legs):
                available[side]-=leg["reserved"]
        reservations.append(dict(id=f"{day}/{rank}",rank=rank,common_budget=budget,liquidity_budget=cap,legs=legs))
    assert min(available)>=-1e-6 and len(reservations)+len(prev["open"])<=SLOTS
    for pair in prev["open"]:
        for leg in pair["legs"]:
            j=tape.ids.get(leg["code"])
            observed=e.state.get((j,leg["fq"],leg["fye"]))
            if not leg["closed"] and leg["phase"]=="close" and day<=leg["due"] and observed is not None:
                pub,plan=observed
                if pub>=leg["pub"] and plan!=leg["planned"]:
                    leg.update(due=day,phase="open",change_pub=pub,change_plan=plan)
    source_rows=versions.to_json(orient="records",date_format="iso",date_unit="s",force_ascii=False)
    rows=json.loads(source_rows)
    rows.sort(key=lambda r:(r["PubDate"],r["Code"],r["FQName"],r["FYE"],r["_row_hash"] or ""))
    latest=[dict(code=tape.codes[j],fq=fq,fye=fye,pub=pub,planned=plan)
            for (j,fq,fye),(pub,plan) in sorted(e.state.items())]
    return dict(ranks=order,versions=rows,latest=latest,version_sha256=hashjson(rows),
                reservations=reservations,state=prev, previous_session=days[t-1],
                conflicts=e.schedule_conflicts, state_sha256=hashjson(state),entry_window=allow_entries)


def quotes(frame):
    if frame.Code.duplicated().any():
        raise ValueError("株価の銘柄キーが重複")
    return {str(x.Code):{"open":number(x.O),"close":number(x.C),"high":number(x.H),"low":number(x.L),
                        "volume":number(x.Vo),"factor":number(x.AdjFactor),"rights":nullable_text(x.ExRT),
                        "row_hash":nullable_text(x.row_sha)}
            for x in frame.rename(columns={"_row_hash":"row_sha"}).itertuples(index=False)}


def number(x):
    return float(x) if pd.notna(x) and np.isfinite(x) else None


def nullable_text(x):
    return str(x) if pd.notna(x) else None


def positive(x):
    return x is not None and x>0


def opening_check(leg, q, member):
    if leg["shares"]<LOT:
        return "under_lot"
    if not q or not positive(q["open"]) or not positive(q["volume"]):
        return "opening_price_unavailable"
    if not member:
        return "membership_unconfirmed"
    if q["factor"]!=1 or q["rights"]=="3":
        return "corporate_action"
    price=q["open"]
    if price>=leg["reference"]+limit_width(leg["reference"])-1e-9:
        return "limit_queue"
    if price>leg["limit"]+1e-9:
        return "over_reserve_limit"
    return "model_fill"


def book_exits(state, day, phase, current, previous, members, exits):
    for pair in state["open"]:
        for side,p in enumerate(pair["legs"]):
            if p["closed"] or p.get("blocked"):
                continue
            q=current.get(p["code"])
            if not q or p["code"] not in members:
                if day>=p["due"] and phase==p["phase"]:
                    exits.append(dict(pair=pair["id"],arm=ARMS[side],code=p["code"],phase=phase,
                                      status="quote_or_membership_unavailable",model_cost_yen=None))
                continue
            if phase=="open" and day>p["entry"]:
                if q["rights"]=="3" or not positive(q["factor"]):
                    p["blocked"]="corporate_terms_unconfirmed"
                    exits.append(dict(pair=pair["id"],arm=ARMS[side],code=p["code"],phase=phase,
                                      status=p["blocked"],model_cost_yen=None))
                    continue
                if q["factor"] != 1 or q["rights"]:
                    from paper_actions import verify_adjusted
                    verify_adjusted(p["code"],day,p["units"],dict(factor=q["factor"],exrt=q["rights"]),theoretical=True)
                p["units"]/=q["factor"]
                p["mark"]*=q["factor"]
            price=q[phase]
            usable=positive(price) and positive(q["volume"])
            if phase=="close" and usable:
                p["mark"]=price
            if phase!=p["phase"] or day<p["due"]:
                continue
            ref=previous.get(p["code"],{}).get("close")
            if positive(ref) and positive(q["factor"]):
                ref*=q["factor"]
            flat=q["high"]==q["low"]==price
            sellable=usable and positive(ref) and (not (phase=="open" or flat) or price>ref-limit_width(ref)+1e-9)
            line=dict(pair=pair["id"],arm=ARMS[side],code=p["code"],phase=phase,price=price,
                      time_basis=f"{phase}_of_daily_bar", cost_confirmed=False)
            if not sellable:
                exits.append(dict(line,status="exit_unconfirmed",model_cost_yen=None))
                continue
            gross=p["units"]*price
            state["cash"][side]+=gross
            p.update(closed=day,mark=price)
            exits.append(dict(line,status="model_fill",common_proceeds_yen=gross,
                              gross_pnl_yen=gross-pair["principal"],model_cost_yen=0.,
                              commission_yen=None,slippage_yen=None,dividend_yen=None,
                              change_pub=p.get("change_pub"),change_plan=p.get("change_plan")))


def settle(feed, day, memo):
    state=copy.deepcopy(memo["state"])
    prev=memo["previous_session"]
    raw=feed.frame("prices",prev,day)
    current=quotes(raw.loc[raw.Date.eq(pd.Timestamp(day))])
    previous=quotes(raw.loc[raw.Date.eq(pd.Timestamp(prev))])
    if not current or not any(positive(q["open"]) and positive(q["close"]) for q in current.values()):
        from source import InputsUnavailable
        raise InputsUnavailable(f"{day} の日足が未配信")
    master=feed.frame("master",day,day)
    if master.empty:
        from source import InputsUnavailable
        raise InputsUnavailable(f"{day} の銘柄マスターが未配信")
    members=set(master.loc[master.Mkt.isin(frozen.MARKETS)&master.ProdCat.eq("011"),"Code"])
    exits,opened=[],[]
    book_exits(state,day,"open",current,previous,members,exits)
    for r in memo["reservations"]:
        legs=r["legs"]
        observations=[current.get(p["code"],{}) for p in legs]
        checks=[opening_check(p,q,p["code"] in members) for p,q in zip(legs,observations)]
        accepted=all(x=="model_fill" for x in checks)
        amounts=[p["shares"]*q["open"] if why=="model_fill" else 0.
                 for p,q,why in zip(legs,observations,checks)]
        principal=min(amounts)
        opened.append(dict(pair=r["id"],codes=[p["code"] for p in legs],reserved_shares=[p["shares"] for p in legs],
                           common_invested_yen=principal,model_cost_yen=0. if accepted else None,
                           commission_yen=None,slippage_yen=None,execution_quantity_observed=None,
                           time_basis="first_price_of_daily_bar",reasons=checks,opening=[q.get("open") for q in observations],
                           amounts=amounts,one_sided=sum(x=="model_fill" for x in checks)==1))
        if not accepted:
            continue
        plans=[dict(p,entry=day,phase="close",units=principal/q["open"],mark=q["open"],closed=None)
               for p,q in zip(legs,observations)]
        state["open"].append(dict(id=r["id"],principal=principal,legs=plans))
        for side in range(2):
            state["cash"][side]-=principal
    assert min(state["cash"])>=-1e-6 and len(state["open"])<=SLOTS
    book_exits(state,day,"close",current,previous,members,exits)
    contracts=copy.deepcopy(state["open"])
    state["open"]=[pair for pair in state["open"] if not all(p["closed"] for p in pair["legs"])]
    state["nav"]=[state["cash"][s]+sum(p["legs"][s]["units"]*p["legs"][s]["mark"]
                  for p in state["open"] if not p["legs"][s]["closed"]) for s in range(2)]
    source_keys=sorted({p["code"] for pair in contracts for p in pair["legs"]}|
                       {p["code"] for pair in memo["reservations"] for p in pair["legs"]})
    source_quotes={c:current[c] for c in source_keys if c in current}
    return dict(state=state,opening=opened,exits=exits,contracts=contracts,quote_inputs=source_quotes,
                prices_retrieved_at=sorted(set(raw.loc[raw.Date.eq(pd.Timestamp(day)),"_observed_at"].dropna())))


def disclosures(feed, day, contracts):
    """Append actual opening/closing overlaps without changing historical decisions."""
    items=feed.frame("financials",day,day)
    items=items[items.DocType.str.match(r"^[1234F][QY]FinancialStatements_Consolidated",na=False)]
    rows=[]
    for pair in contracts:
        for side,leg in enumerate(pair["legs"]):
            if not leg["entry"]<=day or (leg["closed"] and day>leg["closed"]):
                continue
            hits=items[items.Code.eq(leg["code"])&items.CurPerType.eq(leg["fq"])
                       &items.CurFYEn.dt.strftime("%m%d").eq(leg["fye"])]
            hits=hits.sort_values(["DiscDate","DiscTime","DiscNo"],na_position="first")
            for r in hits.itertuples(index=False):
                when=nullable_text(r.DiscTime)
                if when is None:
                    relation="unknown_time"
                elif day==leg["entry"] and when<="09:00:00":
                    relation="before_or_at_entry"
                elif day==leg["closed"]:
                    cutoff="09:00:00" if leg["phase"]=="open" else frozen.cash_close(day)
                    relation="during_hold" if when<cutoff else "exit_time_tie" if when==cutoff else "after_exit"
                else:
                    relation="during_hold"
                rows.append(dict(pair=pair["id"],arm=ARMS[side],code=leg["code"],doc=nullable_text(r.DiscNo),
                                 publication=day,clock=when,relation=relation,
                                 retrieved_at=nullable_text(hits.loc[hits.DiscNo.eq(r.DiscNo),"_observed_at"].iloc[0]),
                                 source_sha=nullable_text(hits.loc[hits.DiscNo.eq(r.DiscNo),"_row_hash"].iloc[0])))
    return rows
