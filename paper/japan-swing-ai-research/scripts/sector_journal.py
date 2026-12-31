"""Private journal adapter. The auxiliary and fractional books never enter account totals."""
import math
from collections import Counter
from datetime import date
from sector_books import ACCOUNTS
from sector_session import VERSION,definitions


def metrics(state,calendar):
    rows=[(day,s) for day,s in sorted(state["sessions"].items()) if "ledger" in s]
    if not rows:
        return {}
    output={}
    for k in ACCOUNTS:
        prev=peak=5_000_000
        returns=[]
        buys=set()
        closed=Counter()
        source=Counter()
        codes=Counter()
        dd=0.
        util=[]
        for day,session in rows:
            v=session["ledger"][k]
            if v["buys"]:
                buys.add(day)
            for t in v["sold"]:
                closed[t["arm"]]+=1
                source[t["arm"]]+=t["pnl"]
                codes[t["code"]]+=t["pnl"]
            returns.append(v["nav"]/prev-1.)
            peak=max(peak,v["nav"])
            dd=min(dd,v["nav"]/peak-1)
            prev=v["nav"]
            util.append(v["utilization"])
        for t in rows[-1][1]["ledger"][k]["held"]:
            source[t["arm"]]+=t["mark"]-t["cost"]
            codes[t["code"]]+=t["mark"]-t["cost"]
        mean=sum(returns)/len(returns)
        sd=math.sqrt(sum((x-mean)**2 for x in returns)/max(1,len(returns)-1))
        pos=sum(max(0,x) for x in codes.values())
        output[k]=dict(pnl=prev-5_000_000,dd=dd,sharpe=mean*math.sqrt(245)/sd if sd else None,
            utilization=sum(util)/len(util),first_share=max(codes.values())/pos if pos else None,
            top10_share=sum(max(0,x) for _,x in codes.most_common(10))/pos if pos else None,
            sources=dict(source),sales=dict(closed),buy_days=len(buys),
            excess=prev-5_000_000*rows[-1][1]["topix"]/rows[0][1]["topix"])
    primary=output["POOL_10_min"]
    ref=output["A"]
    start=date.fromisoformat(rows[0][0])
    end=date.fromisoformat(rows[-1][0])
    j=calendar.index(rows[-1][0])
    elapsed=(end.year-start.year)*12+end.month-start.month-int(end.day<start.day)
    month_end=j+1<len(calendar) and calendar[j+1][:7]!=rows[-1][0][:7]
    complete=(primary["buy_days"]>=30 and sum(primary["sales"].values())>=120 and
              all(primary["sales"].get(k,0)>=20 for k in "ABC"))
    decisions=state["frozen"]
    gaps=sum(v["status"]=="欠測" or v.get("next") in state["sessions"] and
             state["sessions"][v["next"]]["status"] in ("欠測","新規停止") for v in decisions.values())
    absent={calendar[calendar.index(day)-1] for day,s in rows if s["status"]=="欠測"
            and calendar.index(day)>0 and date.fromisoformat(calendar[calendar.index(day)-1]).weekday()==4
            and calendar[calendar.index(day)-1] not in decisions}
    missing=(gaps+len(absent))/(len(decisions)+len(absent)) if decisions or absent else None
    result="継続"
    if month_end and (elapsed>=24 or elapsed>=12 and complete):
        if (not complete or missing is None or missing>.05 or state["stop"] or
            primary["sharpe"] is None or ref["sharpe"] is None):
            result="判定保留"
        elif (primary["dd"]>ref["dd"] and primary["sharpe"]>ref["sharpe"] and primary["pnl"]>0 and
              primary["excess"]>0 and sum(v>0 for v in primary["sources"].values())>=2):
            result="主条件達成・人による検討待ち"
        else:
            result="主条件未達"
    return dict(accounts=output,missing=missing,decision=result,
        increments={k:primary["pnl"]-v["pnl"] for k,v in output.items() if k!="POOL_10_min"},
        late=sum(len(r["late"]) for versions in state["reviews"].values() for r in versions.values() if r["first"]))


def extend(payload,state,calendar,registered):
    if set(ACCOUNTS).intersection(a["id"] for a in payload["accounts"]):
        raise ValueError("duplicate sector account")
    payload["accounts"].extend(definitions())
    by_date={p["date"]:p for p in payload["plans"]}
    for plan in by_date.values():
        if registered<=plan["as_of"] and plan["date"] not in state["sessions"]:
            for key in ACCOUNTS:
                note="準備中・初回判定待ち" if not state["sessions"] else "未確定・処理記録なし"
                plan["accounts"].append(dict(account=key,rows=[],prepared_jst=None,status=note,note=note))
    for target,session in sorted(state["sessions"].items()):
        previous=session["as_of"]
        entry=state["frozen"].get(previous,{})
        plan=by_date.setdefault(target,dict(date=target,as_of=previous,accounts=[]))
        for key,arms in ACCOUNTS.items():
            rows=[]
            for side,items in (("buy",session["orders"][key]),("sell",session["sales"][key])):
                for r in items:
                    code=r["code"]
                    t=session["terms"].get(code,{})
                    ref=t.get("reference")
                    qty=r["qty"]
                    rows.append(dict(code=code,side=side,strategy=r["arm"],timing="寄り" if side=="buy" else "引け",
                        company=t.get("company",""),shares=qty,reference=ref,estimate=qty*ref if qty and ref else None,
                        lock=r["lock"] if side=="buy" else 0,upper=t.get("upper"),rank=r["rank"],decision=previous,
                        reason=r["arm"]+(" 業種順位・流動性" if side=="buy" else " 保有期限・持越し"),
                        due=calendar[r["due"]],action=t.get("description",t.get("action","未確認")),
                        status="確定" if qty else "保留"))
            picks=(entry.get("signal") or {}).get("picks",{})
            candidates=" / ".join(arm+" "+" ".join(map(str,picks[arm])) for arm in arms if arm in picks)
            skipped=list(dict.fromkeys(c+" "+("見送り" if reason=="予算不足" else "保留")+" "+session["pending"].get(c,reason)
                          for a,c,rank,reason in session["skips"][key]))
            status=session["status"]
            if status=="欠測":
                status="新規保留・決済は各行を確認" if rows else "データ不足による保留"
            elif status=="新規停止":
                status="新規停止・決済は各行を確認" if rows else "新規停止"
            elif rows:
                status="一部保留" if any(not row["shares"] for row in rows) else "確定"
            elif skipped:
                status="データ不足による保留" if any("保留" in item for item in skipped) else "見送り"
            else:
                status="売買予定なし"
            note="。".join(filter(bool,[VERSION+" "+status, "余力 "+format(sum(session["free"][key].values()),",.0f")+"円",
                  "候補 "+candidates if candidates else "", "、".join(skipped)]))
            plan["accounts"].append(dict(account=key,rows=rows,prepared_jst=None if session.get("gap") else session["at"],note=note,status=status))
    payload["plans"]=[by_date[k] for k in sorted(by_date)]
    stats=metrics(state,calendar)
    days={d for d,s in state["sessions"].items() if "ledger" in s}|set(state["frozen"])
    for day in sorted(days | {registered}):
        s=state["sessions"].get(day,{})
        f=state["frozen"].get(day,{})
        for k,arms in ACCOUNTS.items():
            v=s.get("ledger",{}).get(k)
            orders=s.get("orders",{}).get(k,[])
            trades=[]
            if v:
                for side,items in (("buy",v["buys"]),("sell",v["sold"]),("failed",v["failed"])):
                    for p in items:
                        trades.append(dict(code=p["code"],company="",strategy=p["arm"],
                            side="buy" if side=="failed" else side,shares=p["qty"],
                            status="未成立・確認不能" if side=="failed" else "日足理論約定・板未確認",
                            entry=p.get("price"),exit=p.get("exit_price"),pnl=p.get("pnl"),
                            reason="寄り" if side!="sell" else "期限引け",costs=None,topix=None,peer=None))
            status=f.get("status",s.get("status","準備中"))
            if v and v["failed"] and not v["buys"]:
                status="未成立"
            notice=[VERSION,f.get("status",""),f.get("meta",{}).get("available",""),"執行差は未計測"]
            if day==state["last"] and stats:
                m=stats["accounts"][k]
                if stats["missing"] is not None:
                    notice.append(f'欠測率{stats["missing"]:.2%}、後着{stats["late"]}件')
                notice.append(f'資金利用率{m["utilization"]:.2%}、評価{state.get("evaluation",{}).get("report",stats)["decision"]}')
                notice.append(f'買付{m["buy_days"]}日、最大下落{m["dd"]:.2%}、対TOPIX {m["excess"]:+,.0f}円')
                if m["sharpe"] is not None:
                    notice.append(f'日次Sharpe年率 {m["sharpe"]:.2f}')
                if m["first_share"] is not None:
                    notice.append(f'正の銘柄損益に占める最大銘柄 {m["first_share"]:.1%}、上位10銘柄 {m["top10_share"]:.1%}')
                if k in stats["increments"]:
                    notice.append(f'主口座との差（主－当口座） {stats["increments"][k]:+,.0f}円')
            if s.get("exceptions"):
                notice.extend(c+" "+x for c,x in s["exceptions"].items() if any(p["code"]==c for p in orders+v["held"]))
            payload["records"].append(dict(account=k,day=day,status=status,orders=len(orders),
                fills=len(v["buys"])+len(v["sold"]) if v else None,nav=v["nav"] if v else state["books"][k]["capital"] if day<=min(days or {day}) else None,
                daily=v["nav"]-next((p["ledger"][k]["nav"] for d,p in sorted(state["sessions"].items(),reverse=True) if d<day and "ledger" in p),5000000) if v else None,
                realized=sum(t["pnl"] for t in v["sold"]) if v else None,base=5000000,
                holdings=len(v["held"]) if v else 0 if day<=min(days or {day}) else None,
                closing_positions=[dict(code=p["code"],entry_date=calendar[p["entry"]],shares=p["qty"],cost=p["cost"],
                    restricted=p.get("blocked",False),close=p["mark"]/p["qty"],pnl=p["mark"]-p["cost"],note=p["arm"])
                    for p in v["held"]] if v else [],
                benchmark=s.get("topix"),refreshed=s.get("at",""),notice="。".join(filter(bool,notice)),trades=trades))
            record=payload["records"][-1]
            pnl=[]
            for position in record["closing_positions"]:
                if position.pop("restricted"):
                    position.update(close=None,pnl=None,note="権利・評価確認待ち")
                else:
                    pnl.append(position["pnl"])
            record["close_valuation"]=dict(marked=len(pnl),total=len(record["closing_positions"]),
                gains=sum(x for x in pnl if x>0),losses=sum(x for x in pnl if x<0))
    payload["records"].sort(key=lambda x:(x["day"],x["account"]))
    payload["dates"]=sorted({r["day"] for r in payload["records"]})
    return payload
