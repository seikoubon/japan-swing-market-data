"""Shared paper runner for independent pair accounts and standalone controls."""

import math
from pathlib import Path

import duckdb
import pandas as pd

import paper_pair_signals as signals
import paper_live as holdout
import paper_inputs
import ledger
from paper_drafts import confirmation_window

ROOT = signals.ROOT
SOURCE = ROOT/"paper_runtime/basic-strategy-all-pairs-20261124"
BOOK = ROOT/"output/paper-basic-pairs"
LEGACY_VALIDATION = ROOT/"paper_runtime/basic-strategy-pair-paper-20261124/verification.json"
VALIDATION = LEGACY_VALIDATION.with_name("expanded-verification.json")
DATA = holdout.DATA
CUTOFF = "2026-11-20"
START = "2026-11-25"
CAPITAL = 5_000_000
SLOTS = 10
LOT = 100
HORIZONS = signals.STRATEGIES
PAIRS = {"A09+H04":("A09","H04"), "A08+SW-020":("A08","SW-020")}
ADDITIONS = {"D04+SW-015":("D04","SW-015"), "BS07+D05":("BS07","D05")}
INTERSECTION = "BS07+D05"
ORIGINAL_ACCOUNTS = {**PAIRS, **{s:(s,) for s in signals.ORIGINAL}}
ACCOUNTS = {**ORIGINAL_ACCOUNTS, **ADDITIONS}
GROUP = "BASIC_PAIRS"
WAIT = holdout.WaitForData
BEFORE_OVERNIGHT_CONFIRM = {
    "parity_sha256": Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[0],
    "paper_pairs.py": Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[1],
}


def initial(accounts=ACCOUNTS):
    return {account:{"cash":CAPITAL,"nav":CAPITAL,"index_realized":0.0,"positions":[]} for account in accounts}


def enabled():
    return (BOOK/"account.json").is_file()


def legacy_contract():
    return dict(paper_start=START, historical_cutoff=CUTOFF, capital=CAPITAL, slots=SLOTS, lot=LOT,
                roundtrip_bp=0, horizons=signals.ORIGINAL, accounts={k:list(v) for k,v in ORIGINAL_ACCOUNTS.items()},
                model="archived_parallel_open_only", archive_protocol_sha256=holdout.sha(SOURCE/"protocol.md"),
                archive_signals_sha256=holdout.read(SOURCE/"inputs.json")["signals_binary_sha256"],
                parity_sha256=holdout.sha(LEGACY_VALIDATION),
                code_sha256=holdout.read(LEGACY_VALIDATION)["implementation_sha256"])


def contract():
    return dict(paper_start=START, historical_cutoff=CUTOFF, capital=CAPITAL, slots=SLOTS, lot=LOT,
                roundtrip_bp=0, horizons=HORIZONS, accounts={k:list(v) for k,v in ACCOUNTS.items()},
                model="archived_open_only", intersection={INTERSECTION:5},
                additions_start=START, archive_protocol_sha256=holdout.sha(SOURCE/"protocol.md"),
                archive_signals_sha256=holdout.read(SOURCE/"inputs.json")["signals_binary_sha256"],
                parity_sha256=holdout.sha(VALIDATION), code_sha256={
                    p.name:holdout.contract_sha(p) for p in (Path(__file__),Path(signals.__file__),signals.RULES)})


def initialize():
    if not VALIDATION.is_file() or holdout.read(VALIDATION).get("status")!="passed":
        raise ValueError("元の検証との照合が完了していません")
    expected=contract()
    path=BOOK/"account.json"
    accepted=holdout.read(VALIDATION)["implementation_sha256"]
    if accepted!=expected["code_sha256"]:
        raise ValueError("照合に使用した実装と一致しません")
    saved=holdout.read(path) if path.is_file() else None
    if saved!=expected:
        previous = {**expected, "parity_sha256": BEFORE_OVERNIGHT_CONFIRM["parity_sha256"],
                    "code_sha256": {**expected["code_sha256"],
                                    "paper_pairs.py": BEFORE_OVERNIGHT_CONFIRM["paper_pairs.py"]}}
        prior_release = {**expected, "parity_sha256":Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[2],
                         "code_sha256":{**expected["code_sha256"],
                                        "paper_pairs.py":Path(__file__).with_suffix(".pins").read_text(encoding="ascii").splitlines()[3]}}
        if saved is not None and saved not in (previous, prior_release):
            if saved != legacy_contract():
                raise ValueError("ペアの固定条件または実装のハッシュが作成時と異なります")
            holdout.save(BOOK/"account-original.json",saved)
        holdout.save(path,expected)
    cost=BOOK/"observed-costs.csv"
    if not cost.is_file():
        ledger.records(cost,[],["date","account","order_id","side","code","market_open_yen",
                                 "actual_fill_yen","actual_shares","commission_yen","evidence"])


def mode_for(day):
    return "replay" if day<START else "paper"


def folder(day):
    return BOOK/mode_for(day)/day


def prior(day,calendar):
    previous=calendar[calendar.index(day)-1]
    boundary=CUTOFF if day<START else START
    if previous<boundary or previous==CUTOFF:
        return initial(ORIGINAL_ACCOUNTS if day<START else ACCOUNTS)
    last=folder(previous)/"closing.json"
    if not last.is_file():
        raise WAIT(f"{previous} のペア口座の締めが必要です")
    return holdout.read(last)["checkpoint"]


def proof(day):
    marker_path=DATA/".remote.json"
    stamp=holdout.sha(marker_path)
    marker=holdout.read(marker_path)
    pins=marker["files"]
    state_path=DATA/"state.json"
    if holdout.sha(state_path)!=pins.get("state.json"):
        raise WAIT("R2の市場データ取得状態が同期マニフェストと一致しません")
    state=holdout.read(state_path)
    checks={}
    with duckdb.connect(config={"threads":2}) as db:
        for kind in ("prices","master","indices"):
            file=DATA/"clean"/kind/(day[:7]+".parquet")
            key=file.relative_to(DATA).as_posix()
            value=holdout.sha(file)
            if pins.get(key)!=value:
                raise WAIT(f"{kind} の内容がR2同期マニフェストと一致しません")
            where=" AND Code='0000' AND O>0 AND C>0" if kind=="indices" else ""
            count,distinct=db.execute("SELECT count(*),count(DISTINCT Code) FROM read_parquet(?) "
                                      "WHERE Date=?::DATE"+where,[str(file),day]).fetchone()
            if not count or count!=distinct:
                raise WAIT(f"{day} のJ-Quants {kind}が未取得または重複")
            holdout.covered(state,kind,[day])
            checks[kind]={"rows":count,"sha256":value}
    if holdout.sha(marker_path)!=stamp:
        raise WAIT("市場データが同期中です")
    return {"day":day,"manifest_sha256":stamp,"inputs":checks}


def check_snapshot(source):
    if holdout.sha(DATA/".remote.json")!=source["manifest_sha256"]:
        raise WAIT("市場データが同期中です")


def get_rankings(decision,source):
    # All accounts and pre-open retries use the same decision artifact.
    cache=rankings_path(decision,source)
    if cache.is_file():
        return holdout.read(cache)
    data=signals.screens(DATA,[decision])[decision]
    check_snapshot(source)
    holdout.save(cache,data)
    return data


def rankings_path(decision,source):
    return BOOK/"decisions-expanded"/f"{decision}-{source['manifest_sha256']}.json"


def order_plan(day, members, ranks, state, calendar):
    account="+".join(members)
    held={p["code"] for p in state["positions"]}
    free=SLOTS-len(held)
    reserved=state["cash"]
    limit_per_order=min(CAPITAL,state["nav"])/SLOTS
    if account==INTERSECTION:
        right={row[0] for row in ranks[members[1]]}
        queue=[(rank,-value,code,members[0],raw) for rank,(code,value,raw) in enumerate(ranks[members[0]],1)
               if code in right]
    else:
        queue=sorted((rank,-value,code,sid,raw) for sid in members
                     for rank,(code,value,raw) in enumerate(ranks[sid],1))
    seen=set()
    orders, skips = [], []
    due={sid:calendar[calendar.index(day)+HORIZONS[sid]] for sid in members}
    for rank,_,code,sid,raw in queue:
        limit=raw*1.03
        qty=0
        if len(orders)>=free:
            why="slots"
        elif code in seen:
            why="duplicate"
        elif code in held:
            why="already_held"
        elif not math.isfinite(limit) or limit<=0:
            why="missing_reference"
        else:
            qty=math.floor(min(limit_per_order,reserved)/(limit*LOT))*LOT
            why="cash_or_lot" if qty<LOT else ""
        seen.add(code)
        if why:
            skips.append(dict(code=code, strategy=sid, rank=rank, reason=why))
        else:
            reserved-=qty*limit
            orders.append(dict(order_id=f"{day}/{account}/{code}/buy",code=code,strategy=sid,rank=rank,shares=qty,reference_yen=raw,
                               limit_yen=limit,reserved_yen=qty*limit,due=due[sid]))
    exits=[dict(code=p["code"],strategy=p["strategy"],entry_day=p["entry_day"],due=p["due"],
                side="sell",price_instruction="opening_market")
           for p in state["positions"] if p["due"]<=day and not p["frozen"]]
    return dict(account=account,orders=orders,exits=exits,skips=skips)


from paper_drafts import REFERENCE_START, reconstruction


def plan(day, calendar, *, preview=False, overnight=False, reference=False):
    history=day<START and not preview
    decision=calendar[calendar.index(day)-1]
    source=proof(decision)
    ranked=get_rankings(decision,source)
    active=ORIGINAL_ACCOUNTS if history else ACCOUNTS
    state=initial(active) if preview else prior(day,calendar)
    accounts={key:order_plan(day,members,ranked["ranks"],state[key],calendar)
              for key,members in active.items()}
    timestamp=ledger.now()
    check_snapshot(source)
    if not (history or preview or reference) and not confirmation_window(day, timestamp, overnight=overnight):
        raise WAIT("寄り前の確定期限を過ぎました")
    return dict(day=day,decision=decision,recorded_jst=timestamp.isoformat(),mode="preview" if preview else mode_for(day),
                status="reconstructed" if reference else "preview" if preview else "sealed",source=source,archive_cutoff=CUTOFF,
                ranking_reference_sha256=holdout.sha(rankings_path(decision,source)),
                candidate_counts={s:len(rows) for s,rows in ranked["ranks"].items()},accounts=accounts)


def morning_status(day):
    path=folder(day)/"morning.json"
    if path.is_file():
        record=holdout.read(path)
        return {"status":"confirmed" if record["status"]=="sealed" else "missed",
                "accounts":{k:len(v["orders"]) for k,v in record["accounts"].items()},
                "candidate_counts":record.get("candidate_counts",{}),"recorded_jst":record["recorded_jst"],
                **({"reason":record["reason"]} if "reason" in record else {})}
    status=folder(day)/"morning-status.json"
    return holdout.read(status) if status.is_file() else {"status":"pending","reason":"寄り前の確定記録なし"}


def morning(day,calendar, *, overnight=False):
    with holdout.book_lock(BOOK):
        initialize()
        file=folder(day)/"morning.json"
        if file.is_file():
            return morning_status(day)
        if not confirmation_window(day, ledger.now(), overnight=overnight):
            raise WAIT("寄り前の確定期限を過ぎました")
        try:
            record=plan(day,calendar,overnight=overnight)
            staged=file.with_name("morning-staged.json")
            holdout.save(staged,record)
            if not confirmation_window(day, ledger.now(), overnight=overnight):
                raise WAIT("候補の保存中に寄り前の確定期限を過ぎました")
            staged.replace(file)
            if not confirmation_window(day, ledger.now(), overnight=overnight):
                file.replace(staged)
                raise WAIT("候補の確定が09:00までに完了しませんでした")
        except (WAIT,AssertionError,KeyError,OSError,ValueError,duckdb.Error) as exc:
            holdout.save(folder(day)/"morning-status.json",
                         {"status":"pending","reason":str(exc),"checked_jst":ledger.now().isoformat()})
        return morning_status(day)


def quote_day(day,codes):
    with duckdb.connect(config={"threads":2}) as db:
        px=DATA/"clean/prices"/(day[:7]+".parquet")
        ix=DATA/"clean/indices"/(day[:7]+".parquet")
        rows=db.execute("""
            SELECT Code,O,C,Vo,AdjFactor,coalesce(ExRT,'')='3'
            FROM read_parquet(?) WHERE Date=?::DATE AND Code IN (SELECT unnest(?))
        """,[str(px),day,sorted(codes)]).fetchall()
        t=db.execute("SELECT O FROM read_parquet(?) WHERE Date=?::DATE AND Code='0000' AND O>0",
                     [str(ix),day]).fetchall()
    if len(t)!=1:
        raise WAIT(f"{day} のTOPIX始値が未取得または重複")
    vals={}
    for code,o,c,volume,adj,rights in rows:
        if code in vals:
            raise ValueError("公式価格が重複しています")
        valid_factor=adj is not None and math.isfinite(adj) and adj>0
        hard=rights or (bool(c and c>0) and not valid_factor)
        actual=o if c and c>0 and volume and volume>0 and o and math.isfinite(o) and o>0 and not hard else None
        vals[code]=dict(open=actual,official_open=o if o is not None and math.isfinite(o) else None,
                        hard=bool(hard),factor=adj if valid_factor and not hard else 1.0)
    return vals,t[0][0]


def close_account(day,state,ticket,quotes,topix):
    positions=[dict(p) for p in state["positions"]]
    cash, index_realized = state["cash"], state["index_realized"]
    trades, executions = [], []
    for i in range(len(positions)-1,-1,-1):
        p=positions[i]
        q=quotes.get(p["code"],{})
        p["frozen"]|=q.get("hard",False)
        p["factor"]*=q.get("factor",1.0)
        price=q.get("open")
        if not p["frozen"] and price is not None:
            p["mark"]=price/p["factor"]
        if day<p["due"]:
            continue
        order_id=f"{day}/{ticket['account']}/{p['code']}/sell"
        if p["frozen"] or price is None:
            executions.append(dict(order_id=order_id,code=p["code"],side="sell",strategy=p["strategy"],market_open_yen=q.get("official_open"),
                                   paper_fill_yen=None,shares=p["shares"],planned_price_yen=None,
                                   reason="corporate_action_frozen" if p["frozen"] else "missing_open_carried"))
            continue
        value=p["cost"]*p["mark"]/p["entry_price"]
        benchmark=p["cost"]*(topix/p["index_entry"]-1)
        cash+=value
        index_realized+=benchmark
        trades.append(dict(code=p["code"],strategy=p["strategy"],entry_day=p["entry_day"],exit_day=day,
                           shares=p["shares"],entry_price=p["entry_price"],market_open_yen=price,
                           pnl=value-p["cost"],topix_pnl=benchmark))
        executions.append(dict(order_id=order_id,code=p["code"],side="sell",strategy=p["strategy"],market_open_yen=price,
                               paper_fill_yen=price,model_vs_open_yen=0.0,
                               shares=p["shares"],planned_price_yen=None,reason="filled"))
        positions[i]=positions[-1]
        positions.pop()
    fills=0
    for order in ticket["orders"]:
        q=quotes.get(order["code"],{})
        price=q.get("open")
        reason=("missing_or_invalid_open" if price is None else "above_limit"
                if price>order["limit_yen"] else "filled")
        filled=reason=="filled"
        row={**order,"side":"buy","planned_price_yen":order["limit_yen"],
             "market_open_yen":q.get("official_open"),"paper_fill_yen":price if filled else None,
             "model_vs_open_yen":0.0 if filled else None,"reason":reason}
        executions.append(row)
        if filled:
            fills+=1
            cost=order["shares"]*price
            cash-=cost
            positions.append(dict(code=order["code"],strategy=order["strategy"],due=order["due"],
                                  entry_day=day,shares=order["shares"],entry_price=price,cost=cost,
                                  index_entry=topix,mark=price,factor=1.0,frozen=False))
    stock=sum(p["cost"]*p["mark"]/p["entry_price"] for p in positions)
    nav=cash+stock
    index_pnl=index_realized+sum(p["cost"]*(topix/p["index_entry"]-1) for p in positions)
    assert cash>=-1e-7 and len(positions)<=SLOTS==10
    assert len({p["code"] for p in positions})==len(positions)
    checkpoint=dict(positions=positions,cash=cash,nav=nav,index_realized=index_realized)
    metrics=dict(nav=nav, cash=cash,topix_pnl=index_pnl,exposure=100*stock/nav,fills=fills,positions=len(positions))
    return checkpoint,metrics,executions,trades


def pending(through,calendar):
    if not enabled():
        return []
    return [d for d in calendar if CUTOFF<d<=through and not (folder(d)/"closing.json").is_file()]


def close(day,calendar):
    with holdout.book_lock(BOOK):
        initialize()
        output=folder(day)/"closing.json"
        if output.is_file():
            return holdout.read(output)
        if ledger.now()<ledger.clock(day,"15:30"):
            raise WAIT("日足での約定判定は当日15:30以降です")
        source=proof(day)
        state=prior(day,calendar)
        morning_path=folder(day)/"morning.json"
        if morning_path.is_file():
            record=holdout.read(morning_path)
        elif day >= REFERENCE_START:
            record=plan(day,calendar,reference=True)
        elif day<START:
            record=plan(day,calendar)
            holdout.save(morning_path,record)
        else:
            if ledger.now()<ledger.clock(day,"09:00"):
                raise WAIT("寄り前の記録待ち")
            last_check=morning_status(day)
            record=dict(day=day,mode="paper",status="missed",recorded_jst=ledger.now().isoformat(),
                        reason=last_check.get("reason","寄り前に確定なし"),
                        accounts={k:{"account":k,"orders":[]} for k in ACCOUNTS})
            holdout.save(morning_path,record)
        codes={p["code"] for a in state.values() for p in a["positions"]} | {
            o["code"] for p in record["accounts"].values() for o in p["orders"]}
        quotes,topix=quote_day(day,codes)
        checkpoints,stats,orders,trades={},{},{},{}
        for k in record["accounts"]:
            checkpoints[k],stats[k],orders[k],trades[k]=close_account(day,state[k],record["accounts"][k],quotes,topix)
        check_snapshot(source)
        row=dict(day=day,mode=mode_for(day),record_state=record["status"],settled_jst=ledger.now().isoformat(),
                 source=source,morning_sha256=holdout.sha(morning_path) if morning_path.exists() else None,topix_open=topix,checkpoint=checkpoints,
                 metrics=stats,executions=orders,closed_trades=trades)
        if record["status"] == "reconstructed":
            row["reconstruction"] = dict(reconstruction(day, record["decision"]), plan=record)
        holdout.save(output,row)
        publish()
        return row


def publish():
    for mode in ("replay","paper"):
        book=BOOK/mode
        daily=[]
        for path in sorted(book.glob("????-??-??/closing.json")):
            row=holdout.read(path)
            for k,values in row["metrics"].items():
                daily.append(dict(date=row["day"],account=k,record_state=row["record_state"],**values))
        book.mkdir(parents=True,exist_ok=True)
        ledger.records(book/"daily.csv",daily,["date","account","record_state","nav","cash","topix_pnl","exposure","fills","positions"])
        scores={}
        for account in ACCOUNTS:
            values=[r for r in daily if r["account"]==account]
            if not values:
                continue
            equity=pd.Series([CAPITAL,*[r["nav"] for r in values]])
            pnl=equity.iloc[-1]-CAPITAL
            bm=values[-1]["topix_pnl"]
            scores[account]=dict(account=account,first_day=values[0]["date"],last_day=values[-1]["date"],
                                 sessions=len(values),missed_sessions=sum(r["record_state"]=="missed" for r in values),
                                 pnl_yen=pnl,return_pct=100*pnl/CAPITAL,topix_pnl_yen=bm,topix_excess_yen=pnl-bm,
                                 max_dd_pct=100*(equity/equity.cummax()-1).min(),
                                 buy_fills=sum(r["fills"] for r in values),
                                 exposure_pct=sum(r["exposure"] for r in values)/len(values))
        comparisons=[]
        for pair,parts in PAIRS.items():
            if pair not in scores:
                continue
            p,x,y=(scores[k] for k in (pair,*parts))
            best=max((x,y),key=lambda a:a["return_pct"])
            shallow=max((x,y),key=lambda a:a["max_dd_pct"])
            comparisons.append(dict(pair=pair,best_return_single=best["account"],shallowest_dd_single=shallow["account"],
                                    return_delta_pp=p["return_pct"]-best["return_pct"],
                                    dd_delta_pp=p["max_dd_pct"]-shallow["max_dd_pct"],
                                    exposure_delta_vs_best_pp=p["exposure_pct"]-best["exposure_pct"],
                                    exposure_delta_vs_shallowest_pp=p["exposure_pct"]-shallow["exposure_pct"]))
        ledger.records(book/"accounts.csv",list(scores.values()),["account","first_day","last_day","sessions","missed_sessions",
                       "pnl_yen","return_pct","topix_pnl_yen","topix_excess_yen","max_dd_pct","buy_fills","exposure_pct"])
        ledger.records(book/"comparison.csv",comparisons,["pair","best_return_single","shallowest_dd_single","return_delta_pp",
                       "dd_delta_pp","exposure_delta_vs_best_pp","exposure_delta_vs_shallowest_pp"])
