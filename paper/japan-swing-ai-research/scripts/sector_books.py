"""Cash-only paper accounts. Pure portfolio transitions, no brokerage calls."""
import math
from collections import Counter, defaultdict

ACCOUNTS = {"POOL_10_min":"ABC","A":"A","SHARE_AC":"AC","IND_ABC":"ABC","A_N10":"A"}
AUX = {"FIX_AC":"AC","DYN_signal":"ABC"}
HOLD = {"A":10,"B":20,"C":10}


def create(name, fractional=False, capital=5_000_000):
    arms = (ACCOUNTS | AUX)[name]
    divided = name in ("FIX_AC","IND_ABC")
    cash = {"*":capital}
    if divided:
        cash = {arm: (capital/len(arms) if fractional else capital//len(arms)+int(i<capital%len(arms)))
                for i,arm in enumerate(arms)}
    return dict(name=name,fractional=fractional,capital=capital,cash=cash,held=[],orders=[],pending=[],
                arms=arms,nav=capital,peak=capital,prepared=-1,closed=-1,opened=-1)


def prepare(book, j, signal, terms, *, enabled=True):
    if book["prepared"]==j:
        return book["orders"]
    if book["prepared"]!=book["closed"] or j<=book["closed"] or book["orders"]:
        raise ValueError("previous session not closed or time reversed")
    for item in list(book["pending"]):
        if item["release"]<=j:
            book["cash"][item["wallet"]]+=item["value"]
            book["pending"].remove(item)
    name=book["name"]
    own=name=="IND_ABC"
    weighted=name=="DYN_signal"
    pool=name in ("POOL_10_min","SHARE_AC")
    fractional=book["fractional"]
    slots=15 if own or weighted else 5 if name=="A" else 10
    free=book["cash"].copy()
    totals=Counter(free)
    count=Counter()
    def key(arm,code):
        return (arm if own else "*",code)
    busy=set()
    for p in book["held"]:
        count[p["arm"]]+=1
        busy.add(key(p["arm"],p["code"]))
        totals[p["wallet"]]+=p["mark"]
    for p in book["pending"]:
        totals[p["wallet"]]+=p["value"]
    requests=[]
    skips=[]
    if signal and enabled:
        if signal["day"]!=j-1:
            raise ValueError("different decision date")
        order=book["arms"]
        if weighted:
            order=sorted(order,key=lambda k:-signal["weights"][k])
        for limit in ([3,5] if pool else [10 if name=="A_N10" else 5]):
            for arm in order:
                wallet=arm if arm in free else "*"
                budget=totals[wallet]/5 if wallet!="*" else book["nav"]/slots
                if weighted:
                    budget=book["nav"]*signal["weights"][arm]/5
                for rank,code in enumerate(signal["picks"][arm],1):
                    if len(busy)>=slots or count[arm]>=limit or free[wallet]<1e-6:
                        break
                    if key(arm,code) in busy:
                        continue
                    info=terms(code)
                    if not info:
                        skips.append((arm,code,rank,"取引条件未確認"))
                        continue
                    upper,lot=info
                    if not math.isfinite(upper) or upper<=0 or type(lot)!=int or lot<1:
                        raise ValueError("invalid reservation basis")
                    amount=min(budget,free[wallet])
                    qty=None if fractional else math.floor((amount+1.e-8)/(lot*upper))*lot
                    if qty==0:
                        skips.append((arm,code,rank,"予算不足"))
                        continue
                    lock=amount if fractional else qty*upper
                    requests.append(dict(arm=arm,code=code,entry=j,due=j+HOLD[arm]-1,
                        rank=rank,qty=qty,upper=upper,lot=lot,lock=lock,wallet=wallet))
                    free[wallet]-=lock
                    busy.add(key(arm,code))
                    count[arm]+=1
    if fractional:
        chunks=defaultdict(list)
        for r in requests:
            chunks[r["arm"] if weighted else r["wallet"]].append(r)
        for chunk in chunks.values():
            even=sum(q["lock"] for q in chunk)/len(chunk)
            for q in chunk:
                q["lock"]=even
    if min(free.values())<-.00001 or len(busy)>slots:
        raise ValueError("insufficient resources")
    book.update(prepared=j,orders=requests,skips=skips,available=free)
    return requests


def observe_open(book,j,fill):
    if book["opened"]==j:
        return []
    if j!=book["prepared"] or j<=book["closed"]:
        raise ValueError("missing morning plan")
    held=[]
    failed=[]
    for r in book["orders"]:
        price=fill(r["code"],r["qty"] or 0,True)
        if not price or not 0<price<=r["upper"]:
            failed.append(r)
            continue
        qty=r["qty"] if r["qty"] is not None else r["lock"]/price
        value=price*qty
        held.append(dict(r,qty=qty,original=qty,price=price,cost=value,mark=value))
    for p in held:
        book["cash"][p["wallet"]]-=p["cost"]
    book["held"].extend(held)
    book.update(opened=j,orders=[],failed=failed)
    return held


def close(book,j,mark,fill,release=None):
    if book["closed"]==j:
        return []
    if j!=book["opened"]:
        raise ValueError("opening not observed")
    sold=[]
    remaining=[]
    for p in book["held"]:
        px=mark(p["code"])
        if px and px>0:
            p["mark"]=px*p["qty"]
        real=not book["fractional"]
        price=None
        if j>=p["due"] and (not real or p["qty"]%p["lot"]==0) and not p.get("blocked"):
            price=fill(p["code"],p["qty"] if real else 0,False)
        if not price:
            remaining.append(p)
            continue
        proceeds=price*p["qty"]
        sold.append(dict(p,exit=j,exit_price=price,pnl=proceeds-p["cost"]))
        if release is None or release<=j:
            book["cash"][p["wallet"]]+=proceeds
        else:
            book["pending"].append(dict(wallet=p["wallet"],value=proceeds,release=release))
    nav=sum(book["cash"].values())+sum(p["mark"] for p in remaining)+sum(p["value"] for p in book["pending"])
    if not math.isfinite(nav) or min(book["cash"].values())<-.00001:
        raise ValueError("invalid cash")
    book.update(held=remaining,closed=j,nav=nav,peak=max(nav,book["peak"]))
    return sold


def tape(bar,qty,buy):
    op,cl,high,low,vol,value,ul,ll=bar
    px=op if buy else cl
    if not (0<px and low<=px<=high and vol>0 and value>0) or (high==low and (ul if buy else ll)==1):
        return None
    if qty and (qty>vol or (qty==vol and high>low) or not low*(vol-qty)-.01<=value-qty*px<=high*(vol-qty)+.01):
        return None
    return px
