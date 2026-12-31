"""Next-session terms shared by cash-equity strategies. Never reads an opening price."""
from datetime import datetime, timezone,timedelta
import hashlib,json
from bisect import bisect_left,bisect_right
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
from math import isfinite
from numbers import Real

# Extracted from research_integrity.order_policy
JST = timezone(timedelta(hours=9))
ZERO, ONE = Decimal(0), Decimal(1)

# JPX https://www.jpx.co.jp/equities/trading/domestic/06.html
# Thresholds are exclusive. Exceptions (incl. expansions and new listings)
# require the actual published bounds and are never inferred from today's bars.
_EDGES = (100, 200, 500, 700, 1000) + tuple(
    n * k for k in (1000, 10000, 100000, 1000000, 10000000)
    for n in (1.5, 2, 3, 5, 7, 10) if n*k <= 50_000_000
)
_WIDTHS = (30, 50, 80, 100, 150) + tuple(
    w * k for k in (1, 10, 100, 1000, 10000)
    for w in (300, 400, 500, 700, 1000, 1500) if w*k <= 10_000_000
)


def numeric(x):
    if isinstance(x, bool) or not isinstance(x, (Real, Decimal)):
        raise ValueError("数値型が必要")
    return float(x)


def money(x) -> Decimal:
    if not isfinite(numeric(x)):
        raise ValueError("金額が不正")
    if isinstance(x, Fraction):
        return Decimal(x.numerator)/Decimal(x.denominator)
    return Decimal(str(x))


def raw_bounds(reference) -> tuple[Decimal, Decimal]:
    """JPX arithmetic only, before the upper endpoint is rounded."""
    p = money(reference)
    if p < ONE:
        raise ValueError("通常値幅の基準値段が不正")
    width = _WIDTHS[bisect_right(_EDGES, p)]
    return max(ONE, p-width), p+width


# JPX domestic/07.html. The upper limit is rounded UP on the grid of
# the endpoint, not that of yesterday's price (株券の制限値幅 第2条).
_TICK_EDGES = (1000, 3000, 5000, 10000, 30000, 50000, 100000, 300000, 500000,
               1000000, 3000000, 5000000, 10000000, 30000000, 50000000)
_TICKS = {
    "standard": (1,1,5,10,10,50,100,100,500,1000,1000,5000,10000,10000,50000,100000),
    "fine": (0.1,0.5,1,1,5,10,10,50,100,100,500,1000,1000,5000,10000,10000),
    "etf1": (1,1,1,1,5,10,10,50,100,100,500,1000,1000,5000,10000,10000),
}


def price_bounds(reference, *, ticks="standard") -> tuple[float, float]:
    """Lower and upper estimates for ordinary equities, through February 2027.

    standard takes the coarsest grid for a conservative upper reserve when
    dated fine-tick membership is unknown. An estimated bound is not proof
    that a limit instruction at that price would be accepted by the exchange.
    """
    lo, hi = raw_bounds(reference)
    if ticks not in _TICKS:
        raise ValueError("呼値区分不明")
    tick = Decimal(str(_TICKS[ticks][bisect_left(_TICK_EDGES, hi)]))
    return float(lo), float((hi/tick).to_integral_value(rounding=ROUND_CEILING)*tick)


def next_session(as_of,calendar):
    if as_of not in calendar:
        return None
    i=calendar.index(as_of)+1
    if i>=len(calendar) or calendar[i]<=as_of:
        raise ValueError("next trading day unavailable")
    return calendar[i]


def local(stamp):
    t=datetime.fromisoformat(stamp)
    if not t.tzinfo:
        raise ValueError("missing zone")
    return t.astimezone(JST)


def verified(raw,day,stamp,at):
    result=json.loads(raw)
    pin=result.pop("sha256")
    checksum=hashlib.sha256(json.dumps(result,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    if (pin!=checksum or result["schema"]!=1 or result["day"]!=day or day!=stamp["target"] or day!=stamp["through"]
        or stamp["phase"]!="evening" or result["snapshot"]!=stamp["snapshot"] or result["projection"]!=stamp["projection"]
        or not local(day+"T19:30:00+09:00")<=local(result["started"])<local(result["available"])<=at
        or local(result["available"])>=local(day+"T21:00:00+09:00") or not result["sources"]):
        raise ValueError("unavailable market generation")
    for item in result["sources"].values():
        if not local(result["started"])<=local(item["received"])<=local(item["saved"])<=local(result["available"]):
            raise ValueError("receipt chronology")
    return dict(result,sha256=pin)


def outlook(bundle,target):
    """One private receipt, indexed by exchange code. Never infer a ratio from an ex-date."""
    e=bundle["evidence"]
    cal=e["rights"].get("data") or {}
    events={}
    def add(code,text):
        events.setdefault(code,[]).append(text)
    for r in cal.get("rows",[]):
        if r["effective"]==target:
            add(r["code"],r["kind"])
    for r in e["halts"].get("data") or []:
        if r["effective"]==bundle["day"] and ":" not in r["resume"]:
            add(r["code"],"停止・再開未確認")
    for r in e["news"].get("data") or []:
        add(r["code"],r["title"])
    for code,row in (e["limits"].get("data") or {}).items():
        if row[1]>=2:
            add(code,"値幅要確認")
    return dict(day=bundle["day"],target=target,version=bundle["sha256"],market=bundle["snapshot"],
                available=bundle["available"],complete=bool(bundle["complete"] and cal.get("through","")>target),
                events=events)


def guard(ticket,decision,target):
    """Preserve ranking and budget. Withhold existing fixed-limit buys exposed to a known unit or price reset."""
    import os
    from pathlib import Path
    name=os.getenv("PAPER_OUTLOOK")
    if not name:
        return
    data=json.loads(Path(name).read_bytes())
    if (decision,target)!=(data["day"],data["target"]):
        return
    ticket["conditions"]=data["version"]
    keep=[]
    for order in ticket["orders"]:
        flags=data["events"].get(order["code"],[])
        unsafe=[s for s in flags if s not in ("配当","臨時総会") and "値幅" not in s]
        if unsafe:
            ticket.setdefault("withheld",[]).append(dict(order,hold="・".join(unsafe)))
        else:
            keep.append(order)
    ticket["orders"]=keep


def assess(bundle,day,code,quote,*,dividend=None,previous_special=False):
    # quote describes the completed prior session only.
    reason=dict(confirmed=False,day=day,company=quote.get("name",""),reason="企業行動・規制データ不足")
    if not bundle or not bundle.get("complete"):
        return reason
    e=bundle["evidence"]
    if not all(e[k]["status"] in ("ok","empty") for k in ("rights","halts","limits","news")):
        return reason
    cal=e["rights"]["data"]
    if not bundle["day"]<day<cal["through"] or not cal["rows"]:
        return reason
    if not quote.get("domestic") or not quote.get("close") or quote["close"]<=0:
        return dict(reason,reason="普通株・売買単元・基準値要確認")
    records=[r for r in cal["rows"] if r["effective"]==day and r["code"]==code]
    kinds={r["kind"] for r in records}
    events=[r for r in e["news"]["data"] if r["code"]==code]
    stops=[r for r in e["halts"]["data"] if r["code"]==code and r["effective"]==bundle["day"]]
    hold=any(":" not in r["resume"] for r in stops)
    if any("制限値幅" not in r["title"] for r in events):
        return dict(reason,reason="個別発表の適用条件確認待ち")
    ratio=Fraction(1)
    label="なし"
    if kinds-{"配当","分割","臨時総会"}:
        return dict(reason,reason="併合・その他の権利条件確認待ち")
    if "分割" in kinds:
        rows=[r for r in records if r["kind"]=="分割"]
        info=e["ratios"].get("data",{}).get(rows[0]["record"],{}).get(code)
        if len(rows)!=1 or not info or info["lot"]!=100 or Fraction(info["ratio"])<=1:
            return dict(reason,reason="分割倍率・単元未確認")
        ratio=Fraction(info["ratio"])
        label="分割 ×"+str(ratio)
    amount=0.
    if "配当" in kinds:
        if dividend is not None and 0<=dividend<quote["close"]:
            amount=dividend
            label="配当予想控除 "+str(amount)+"円"+("・"+label if ratio!=1 else "")
        else:
            label="配当未確定・控除前の上限で拘束"+("・"+label if ratio!=1 else "")
    ref=float(Decimal(str(quote["close"]-amount))*ratio.denominator/ratio.numerator)
    upper=price_bounds(quote["close"]/float(ratio))[1]
    special=e["limits"]["data"].get(code,[0,0])[1]>=2 or bool(events)
    if special:
        if len(events)!=1 or events[0].get("effective")!=day or not events[0].get("upper"):
            return dict(reason,reason="特別値幅の適用日または価格未確認")
        ref,upper=events[0]["reference"],events[0]["upper"]
        label+="・特別値幅（公式）"
    elif previous_special and quote.get("locked"):
        return dict(reason,reason="拡大継続・解除確認待ち")
    else:
        label+="・基準値推定"
    return dict(day=day,source=bundle["sha256"],confirmed=True,available=bundle["available"],company=quote["name"],
        reference=ref,upper=upper,lot=100,action="split" if ratio>1 else "none",ratio=str(ratio),tradable=not hold,
        special=special,description=label,reason="売買再開未確認" if hold else "")
