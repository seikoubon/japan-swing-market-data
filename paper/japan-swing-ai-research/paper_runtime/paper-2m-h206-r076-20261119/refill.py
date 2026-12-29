"""Skip only unaffordable 100-share lots before the original five-slot order planner."""
from math import floor,isfinite
from core import plan

def scan(watches,spec,nav):
    principal,buy,short,buy_weight,slots=spec
    promoted={};examined=[]
    for side,strategy,weight in [('buy',buy,buy_weight),('short',short,1-buy_weight)]:
        if strategy is None:continue
        slot=min(principal,nav)*weight/slots
        selected=[]
        for rank,row in enumerate(watches.get(strategy,[]),1):
            price=float(row['reference_close'])
            if row['rank']!=rank or not isfinite(price) or price<=0:
                raise ValueError('Incomplete rank sequence or invalid prior close')
            fits=floor((slot+1e-8)/(100*price))>=1
            if fits:selected.append(dict(row,rank=len(selected)+1))
            examined.append((side,strategy,row,fits))
            if len(selected)==slots:break
        promoted[strategy]=selected
    return promoted,examined

def original_ranks(orders,examined,spec,nav):
    by_key={(o['side'],o['code']):o for o in orders}
    result=[]
    for side,strategy,row,fits in examined:
        if fits:
            o=by_key[side,row['code']].copy()
        else:
            # Reuse the sizing/ledger schema with the same sleeve for a zero-share ticket.
            principal,_,_,weight,slots=spec
            if side=='short':weight=1-weight
            o=plan({strategy:[dict(row,rank=1)]},principal,nav,strategy,None,weight,slots)[0]
            o.update(side=side,borrow_status='unknown' if side=='short' else 'na',
                     fee_basis='assumed_zero' if side=='short' else 'na')
            assert o['plan_status']=='under_lot' and o['shares']==0
        o['rank']=int(row['rank']);result.append(o)
    return result

def draft(watches,spec,nav,borrow=None):
    selected,examined=scan(watches,spec,nav)
    orders=plan(selected,spec[0],nav,*spec[1:],borrow=borrow)
    return original_ranks(orders,examined,spec,nav)

