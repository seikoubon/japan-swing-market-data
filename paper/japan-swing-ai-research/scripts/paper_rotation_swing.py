"""Same-day rotation paper books using the archived C# auction and balance engine."""

from datetime import date
import json
import math
import os
from pathlib import Path
import shutil
import subprocess


import numpy as np
import pandas as pd

from paper_no_rss import pair_ranking_path, pairs
from research_workspace import temporary_duckdb

CAPITAL = 5_000_000
RULES = {
    "A09_D": (("A09",), 4), "H04_D": (("H04",), 4),
    "SW011_SW060_C": (("SW-011", "SW-060"), 3),
    "SW011_SW060_D": (("SW-011", "SW-060"), 4),
}
HOLD = {"A09": 5, "H04": 5, "SW-011": 5, "SW-060": 3}


def sw_ranks(data, decision, day, calendar):
    """Compute the two research screens from their 21 decision sessions."""
    i = calendar.index(decision)
    window = calendar[max(0, i-20):i+1]
    if len(window) != 21:
        raise ValueError("SWの判定には直前20営業日の出来高が必要です")
    with temporary_duckdb(threads=3) as db:
        def files(kind):
            return [str(p) for p in sorted((data/"clean"/kind).glob("*.parquet"))
                    if window[0][:7] <= p.stem <= decision[:7]]
        # Include the historical adjustment base to match floating point boundary comparisons.
        changes = db.execute("""
            SELECT Code,product(AdjFactor ORDER BY Date) AS basis FROM read_parquet(?,union_by_name=true)
            WHERE Date<?::DATE AND Date<>DATE '2020-10-01' AND AdjFactor>0 AND AdjFactor<>1
            AND coalesce(ExRT,'')<>'3' GROUP BY Code
        """, [pairs.signals.paths(data,"prices",decision),window[0]]).df().set_index("Code").basis
        frame = db.execute("""
            SELECT p.Date,p.Code,p.Vo,p.Va,p.C,p.O,p.AdjFactor,
                   coalesce(p.ExRT,'')='3' rights,
                   m.Mkt IN (SELECT unnest(?)) AND m.ProdCat='011' AND right(p.Code,1)='0'
                   AND p.C>0 AND p.O>0 AND p.Vo>0 AND p.L>0 AND p.H>=p.L
                   AND p.AdjFactor>0 AND coalesce(p.ExRT,'')<>'3' AS valid
              FROM read_parquet(?,union_by_name=true) p
              LEFT JOIN read_parquet(?,union_by_name=true) m USING(Date,Code)
             WHERE p.Date IN (SELECT unnest(?)::DATE) ORDER BY p.Date,p.Code
        """, [list(pairs.signals.MARKETS),files("prices"),files("master"),window]).df()
    if frame.duplicated(["Date","Code"]).any():
        raise ValueError("SW候補データのキーが重複しています")
    days = pd.to_datetime(window)
    def panel(field):
        return frame.pivot(index="Date",columns="Code",values=field).reindex(days)
    factors = panel("AdjFactor")
    factors = factors.where((factors>0) & ~panel("rights").eq(True),1.0).cumprod()
    factors = factors.mul(changes.reindex(factors.columns).fillna(1.0),axis=1)
    valid = panel("valid").eq(True)
    volume = panel("Vo").where(valid)*factors
    value = panel("Va").where(valid)
    liquidity = value.where(value>0).iloc[-20:].median(skipna=False).astype(np.float32)
    raw = panel("C").iloc[-1].astype(np.float32)
    body = (panel("C").iloc[-1]/factors.iloc[-1])/(panel("O").iloc[-1]/factors.iloc[-1])-1
    ratio = volume.iloc[-1]/volume.iloc[:-1].mean(skipna=False)
    liquid = liquidity>=1e8
    def ranked(mask):
        selected = liquidity[mask].sort_values(ascending=False,kind="stable")
        return [[code,float(v),float(raw[code])] for code,v in selected.items()]
    j = calendar.index(day)
    friday = [date.fromisoformat(s).weekday() for s in calendar[j:j+5]] == [4,0,1,2,3]
    return {"SW-011":ranked(liquid & (body<=-.02) & (ratio>=1.5)),
            "SW-060":ranked(liquid & (raw*100<=500_000))[:10] if friday else []}


def security_names(data,decision):
    with temporary_duckdb(threads=2) as db:
        return dict(db.execute("SELECT Code,CoName FROM read_parquet(?) WHERE Date=?::DATE",
             [str(data/"clean/master"/(decision[:7]+".parquet")),decision]).fetchall())


def ranked_queue(members,ranks,names,day,calendar):
    ordered = sorted((r,-liq,code,sid,raw) for sid in members
                     for r,(code,liq,raw) in enumerate(ranks[sid],1))
    queue, seen = [], set()
    i = calendar.index(day)
    for member_rank,neg_liq,code,sid,raw in ordered:
        if code in seen:
            continue
        seen.add(code)
        queue.append(dict(rank=len(queue)+1,member_rank=member_rank,code=code,company=names.get(code,code),
                          strategy=sid,liquidity=-neg_liq,reference=raw,due=calendar[i+HOLD[sid]]))
    return queue


def initial():
    return dict(nav=CAPITAL,sizing_nav=CAPITAL,cash=CAPITAL,positions=[],index_realized=0,realized=0)


def powershell7():
    located=shutil.which("pwsh")
    if located:
        return located
    if os.name=="nt":
        standard=Path(os.environ["ProgramFiles"])/"PowerShell/7/pwsh.exe"
        if standard.is_file():
            return str(standard)
        # Scheduled tasks inherit the user's normal PATH. Windows registers bundled
        # runtimes per user and supplies their version-specific install directory.
        import winreg
        repository=r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages"
        found=[]
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,repository) as packages:
            for i in range(winreg.QueryInfoKey(packages)[0]):
                package=winreg.EnumKey(packages,i)
                if package.startswith("OpenAI.CodexPrimaryRuntime.") and package.endswith("__3k8sg7r9htsxt"):
                    with winreg.OpenKey(packages,package) as key:
                        folder=winreg.QueryValueEx(key,"PackageRootFolder")[0]
                    exe=Path(folder)/"dependencies/native/powershell/pwsh.exe"
                    if exe.is_file():
                        version=tuple(map(int,package.split("_")[1].split(".")))
                        found.append((version,str(exe)))
        if found:
            return max(found)[1]
    raise RuntimeError("研究エンジンの実行にPowerShell 7が必要です")


def run_engine(batch):
    runner = Path(__file__).with_name("paper_rotation_session.ps1")
    executable = powershell7()
    engine = pairs.ROOT/"paper_runtime/same-day-rotation-20261201"
    payload = dict(base=(engine/"Replay.cs").read_bytes().decode("utf-8-sig"),
                   session=(engine/"Rotation.cs").read_bytes().decode("utf-8-sig"),batch=json.dumps(batch,allow_nan=False))
    response = subprocess.run([executable,"-NoProfile","-NonInteractive","-File",str(runner)],
                              input=json.dumps(payload),capture_output=True,encoding="utf-8")
    if response.returncode:
        raise RuntimeError("研究エンジンの実行に失敗しました "+response.stderr[-2200:])
    return json.loads(response.stdout)


def request(state,queue,variant,day,calendar,market=None):
    today = calendar.index(day)
    previous = {p["code"]:p for p in state["positions"]}
    entries = {r["code"]:r for r in queue}
    codes = sorted(set(entries)|set(previous))
    index = {code:j for j,code in enumerate(codes)}
    quotes = []
    for code in codes:
        q = (market or {}).get(code,{})
        p = previous.get(code,{})
        # A new lot's adjusted price anchor may use any constant scale. Existing
        # holdings retain that scale through subsequent split factors.
        if p and market is not None:
            from paper_actions import verify_adjusted
            verify_adjusted(code,day,sale_shares(p),q)
        basis = p.get("basis",1.0)*q.get("factor",1.0) if p else 1.0
        op,cl = q.get("open"),q.get("close")
        if not p and (q.get("exrt") or q.get("factor",1)!=1):
            # Leave the sealed size, limit and rank untouched, deny a stale basis fill.
            op,cl = None,None
        quotes.append(dict(previous=entries.get(code,{}).get("reference"),open=op,close=cl,
                           adjusted_open=op/basis if op else None,adjusted_close=cl/basis if cl else None,
                           hard=int(q.get("hard",False)),basis=basis))
    return dict(variant=variant,preview=market is None,nav=state["nav"],cash=state["cash"],
                sizing_nav=state["sizing_nav"],index_realized=state["index_realized"],
                topix_open=(market or {}).get("topix_open"),topix_close=(market or {}).get("topix_close"),
                positions=[{**p,"code":index[p["code"]],"due":max(0,1+calendar.index(p["due"])-today),
                            "entry":1+calendar.index(p["entry_day"])-today} for p in state["positions"]],
                quotes=quotes,queue=[[index[r["code"]],1+calendar.index(r["due"])-today] for r in queue]),codes


def order_rows(observed,queue,codes):
    lookup = {r["code"]:r for r in queue}
    return [dict(**{k:v for k,v in lookup[codes[o["Code"]]].items() if k!="session"},
                 session="close" if o["atClose"] else "open",shares=o["Qty"],limit=o["Limit"],
                 amount=o["Qty"]*o["Limit"]) for o in observed]


def sale_shares(position, today_factor=1.0):
    # Preserve the archived entry quantity for sizing and valuation. The holding
    # is quoted in post-action shares at each auction.
    adjusted=position["shares"]/(position["basis"]*today_factor)
    return int(adjusted) if adjusted.is_integer() else adjusted


def planned_exits(day,positions):
    return [dict(code=p["code"],company=p["company"],strategy=p["strategy"],shares=sale_shares(p),
                 original_shares=p["shares"],session="open",due=p["due"],side="sell")
            for p in positions if p["due"]<=day and not p["frozen"]]


def plan(root,decision,day,previous,calendar):
    if calendar[calendar.index(day)-1] != decision:
        raise ValueError("判定日と取引日が連続する営業日ではありません")
    source = pairs.proof(decision)
    # The existing scheduler keys ranks by actual input versions across all price history.
    cache = pair_ranking_path(decision,source)
    ranked = (pairs.holdout.read(cache) if cache.is_file() else
              pairs.signals.screens(pairs.DATA,[decision])[decision])
    ranks = {s:ranked["ranks"][s] for s in ("A09","H04")}
    ranks.update(sw_ranks(pairs.DATA,decision,day,calendar))
    names = security_names(pairs.DATA,decision)
    batch, contexts = [], []
    for key,(members,variant) in RULES.items():
        state = previous[key] if previous else initial()
        candidates = ranked_queue(members,ranks,names,day,calendar)
        for r in candidates:
            r["session"] = "close" if variant==3 else "open"
        req,codes = request(state,candidates,variant,day,calendar)
        batch.append(req)
        contexts.append((key,state,candidates,codes,variant))
    output = {}
    for (key,state,candidates,codes,variant),result in zip(contexts,run_engine(batch),strict=True):
        orders = order_rows(result["ordered"],candidates,codes)
        exits = planned_exits(day,state["positions"])
        blocked = {p["code"] for p in state["positions"]+orders}
        close_candidates = [{**r,"session":"close"} for r in candidates if r["code"] not in blocked
                            and (variant==3 or exits)]
        note = ("前夜順位を固定。朝の売却判定後の余力と空き枠で引け指値を確定。" if variant==3 else
                "寄り買付を前夜確定。引け補充は朝の売却成立が条件。" if exits else
                "朝の売却予定がないため、D方式の引け補充はありません。")
        if not candidates:
            note += " 前日確定データで選銘柄条件を満たした候補は0件。"
        output[key]=dict(candidates=candidates,open_orders=orders,close_candidates=close_candidates,
                         sell_orders=exits,note=note,source=source)
    pairs.check_snapshot(source)
    return output
def quotes_for_day(day):
    data = pairs.DATA/"clean"
    with temporary_duckdb(threads=2) as db:
        rs=db.execute("""
            SELECT Code,O,C,Vo,AdjFactor,ExRT FROM read_parquet(?) WHERE Date=?::DATE
        """,[str(data/"prices"/(day[:7]+".parquet")),day]).fetchall()
        ix=db.execute("""SELECT O,C FROM read_parquet(?) WHERE Date=?::DATE AND Code='0000' AND O>0 AND C>0""",
                      [str(data/"indices"/(day[:7]+".parquet")),day]).fetchall()
    if len(ix)!=1:
        raise ValueError("確定TOPIX四本値を確認できません")
    result=dict(topix_open=ix[0][0],topix_close=ix[0][1])
    for code,op,cl,vol,factor,exrt in rs:
        rights = exrt=='3'
        good = factor is not None and math.isfinite(factor) and factor>0
        hard = bool(rights or (cl and cl>0 and not good))
        valid = op and op>0 and cl and cl>0 and vol and vol>0 and not hard
        result[code]=dict(open=op if valid else None,close=float(np.float32(cl)) if valid else None,
                          hard=hard,exrt=exrt,factor=factor if good and not hard else 1.0)
    return result


def settle_result(day,plan_record,state,req,codes,market,raw):
    queue = plan_record["candidates"]
    known = {r["code"]:r for r in queue}
    prior = {p["code"]:p for p in state["positions"]}
    bought = {codes[p["Code"]] for p in raw["lots"] if p["Entry"]==1}
    sells = {codes[s["Code"]]:s for s in raw["sales"]}
    orders = order_rows(raw["ordered"],queue,codes)
    opening = [o for o in orders if o["session"]=="open"]
    if "open_orders" in plan_record and opening!=plan_record["open_orders"]:
        raise ValueError("再生した寄り注文が前夜記録と一致しません")
    positions, trades = [], []
    for code,p in prior.items():
        if p["due"]>day or p["frozen"]:
            continue
        q=market.get(code,{})
        sale=sells.get(code)
        trades.append(dict(side="sell",session="open",code=code,company=p["company"],strategy=p["strategy"],
                           shares=sale_shares(p,q.get("factor",1.0)),original_shares=p["shares"],
                           limit=None,price=q.get("open") if sale else None,
                           amount=sale["sale"] if sale else None,pnl=sale["pnl"] if sale else None,
                           status="filled" if sale else "unfilled",
                           reason="filled" if sale else "corporate_action_frozen" if q.get("hard") else "missing_open_carried"))
    for order in orders:
        code=order["code"]
        q=market.get(code,{})
        price=q.get(order["session"])
        filled=code in bought
        reason=("filled" if filled else "stale_pre_action_order" if q.get("exrt") or q.get("factor",1)!=1 else "missing_"+order["session"] if price is None else
                "above_limit" if price>order["limit"] else "unfunded")
        trades.append({**order,"side":"buy","price":price if filled else None,
                       "amount":price*order["shares"] if filled else None,"status":"filled" if filled else "unfilled",
                       "reason":reason})
    for lot in raw["lots"]:
        j=lot["Code"]
        code=codes[j]
        born=lot["Entry"]==1
        row=known[code] if born else prior[code]
        q=req["quotes"][j]
        mark=lot["Mark"] if lot["Frozen"] or q["adjusted_close"] is None else q["adjusted_close"]
        value=lot["Cost"]*mark/lot["At"]
        positions.append(dict(code=code,company=row["company"],strategy=row["strategy"],shares=lot["Qty"],
                              entry_day=day if born else row["entry_day"],due=row["due"],cost=lot["Cost"],
                              at=lot["At"],mark=lot["Mark"],index_at=lot["IndexAt"],basis=q["basis"],
                              frozen=lot["Frozen"],at_close=lot["AtClose"],market_value=value,unrealized=value-lot["Cost"]))
    realized=state["realized"]+sum(s["pnl"] for s in sells.values())
    unrealized=sum(p["unrealized"] for p in positions)
    if not math.isclose(realized+unrealized,raw["Previous"]-CAPITAL,abs_tol=1e-5):
        raise ValueError("実現・含み損益と口座残高が一致しません")
    close_used=sum(t["amount"] for t in trades if t["session"]=="close" and t["status"]=="filled")
    reused=min(raw["DaySell"],max(0.,close_used-max(0.,raw["openCash"]-raw["DaySell"])))
    return dict(nav=raw["Previous"],sizing_nav=raw["Nav"],cash=raw["Cash"],realized=realized,unrealized=unrealized,
                index_realized=raw["IndexReal"],positions=positions,trades=trades,
                close_orders=[o for o in orders if o["session"]=="close"],opening_cash=raw["openCash"],
                opening_free_slots=10-raw["openCount"],metrics=dict(intraday_exposure=raw["LastGross"],
                overnight_exposure=raw["LastEodGross"],capital_days=raw["InvestDays"],matched_topix=raw["LastMatched"],
                slot_skips=raw["DaySlot"],cash_skips=raw["DayCash"],lot_skips=raw["DayLot"],reused_cash=reused,
                unfilled=sum(t["status"]=="unfilled" for t in trades),execution_cost=None))


def close(root,day,frozen,previous,calendar):
    source=pairs.proof(day)
    market=quotes_for_day(day)
    batch,contexts=[],[]
    for key,(_,variant) in RULES.items():
        state=previous[key] if previous else initial()
        for shadow in (False,True):
            book=state.get("comparison_a",initial()) if shadow else state
            ticket={"candidates":frozen[key]["candidates"]} if shadow else frozen[key]
            req,codes=request(book,ticket["candidates"],0 if shadow else variant,day,calendar,market)
            batch.append(req)
            contexts.append((key,shadow,book,ticket,codes))
    output={}
    for (key,shadow,book,ticket,codes),req,raw in zip(contexts,batch,run_engine(batch),strict=True):
        account=settle_result(day,ticket,book,req,codes,market,raw)
        if not shadow:
            output[key]=account
            continue
        actual=output[key]
        base_buys={t["code"] for t in account["trades"] if t["side"]=="buy" and t["status"]=="filled"}
        added=[t for t in actual["trades"] if t["side"]=="buy" and t["status"]=="filled" and t["code"] not in base_buys]
        for t in added:
            t["added_trade"]=True
        actual["metrics"]["added_trades"]=len(added)
        actual["comparison_a"]={k:account[k] for k in ("cash","nav","sizing_nav","positions","index_realized","realized")}
        actual["source"]=source
    pairs.check_snapshot(source)
    return output

