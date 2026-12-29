"""Replay all predeclared independent accounts in one pass per period."""
import sys
from core import *

def metrics(d,orders,label):
    nav=d.nav.to_numpy();start=d.start_nav.iat[0];peak=np.maximum.accumulate(np.r_[start,nav])[1:]
    return dict(period=label,first=d.day.iat[0],last=d.day.iat[-1],sessions=len(d),start=start,end=nav[-1],net_pct=100*(nav[-1]/start-1),
        dd_pct=100*(nav/peak-1).min(),trade_days=int((d.filled>0).sum()),fills=int(d.filled.sum()),buy_days=int((d.buy_fills>0).sum()),
        short_days=int((d.short_fills>0).sum()),buy_under_lot=int(d.buy_under_lot.sum()),short_under_lot=int(d.short_under_lot.sum()),
        under_lot=int(d.buy_under_lot.sum()+d.short_under_lot.sum()),reserve_skips=int(d.buy_reserve_skips.sum()+d.short_reserve_skips.sum()),
        buy_candidates=int(d.buy_selected.sum()),short_candidates=int(d.short_selected.sum()),opposing=int((orders.plan_status=="opposing").sum()),
        locked_exit=int(orders.locked_exit.sum()),bounds=int(orders.bound_exception.sum()),short_fills=int(d.short_fills.sum()),special_fee_yen=d.fees.sum(),
        compensated_yen=np.minimum(np.maximum(-d.buy_pnl,0),np.maximum(d.short_pnl,0)).sum(),both_red=int(((d.buy_pnl<0)&(d.short_pnl<0)).sum()))

def dataset(place):
    w=frame(place/"watch.csv.gz");q=frame(place/"quotes.csv.gz");days=frame(place/"sessions.csv")
    assert days.day.is_unique and days.day.is_monotonic_increasing and (days.decision<days.day).all()
    assert not q.duplicated(["day","code"]).any() and not w.duplicated(["day","strategy","code"]).any()
    picks={}
    for (day,id_),g in w.groupby(["day","strategy"]):
        g=g.sort_values("rank");assert list(g["rank"])==list(range(1,len(g)+1)) and len(g)<=10
        picks.setdefault(day,{})[id_]=g[FIELDS].to_dict("records")
    quotes={day:{v["code"]:v for v in g.to_dict("records")} for day,g in q.groupby("day")}
    return days,picks,quotes

def run(tag):
    place=HERE/"inputs"/tag;dest=HERE/"accounts"/tag
    if tag=="holdout":
        frozen=read(HERE/"freeze.json")
        for file,digest in frozen["files"].items():assert sha(HERE/file)==digest,file
        if (dest/"complete.json").exists():raise RuntimeError("Holdout already completed")
    days,picks,quotes=dataset(place);metrics_list=[]
    for name,spec in RULES["accounts"].items():
        balance=spec[0];daily=[];orders=[]
        for z in days.itertuples():
            result,rows=account_day(picks.get(z.day,{}),quotes.get(z.day,{}),spec,balance)
            daily.append(dict(day=z.day,decision=z.decision,**result));orders.extend(dict(day=z.day,decision=z.decision,**r) for r in rows);balance=result["nav"]
        d=pd.DataFrame(daily);o=pd.DataFrame(orders);folder=dest/name;csv(d,folder/"daily.csv");csv(o,folder/"orders.csv.gz")
        for label,portion in [("all",d),*list(d.groupby(d.day.str[:4]))]:
            row=metrics(portion,o[o.day.isin(portion.day)],label);metrics_list.append(dict(account=name,**row))
    df=pd.DataFrame(metrics_list);csv(df,dest/"metrics.csv");save(dest/"complete.json",dict(utc=now(),rule_sha=sha(HERE/"rules.json"),rows=len(df),cases=len(RULES["accounts"]),first=days.day.iat[0],last=days.day.iat[-1]))
    print(df[df.period=="all"][["account","net_pct","dd_pct","trade_days","under_lot","reserve_skips","bounds"]].round(3).to_string(index=False))
if __name__=="__main__":run(sys.argv[1])

