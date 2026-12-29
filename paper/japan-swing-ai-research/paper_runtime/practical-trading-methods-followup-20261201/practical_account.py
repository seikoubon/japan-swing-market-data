"""Paper cash ledger. Quotes enter only the phase in which they can be observed."""
from collections import defaultdict
from math import floor, isfinite
CAP=5_000_000
BOUNDS=[100,200,500,700,1000,1500,2000,3000,5000,7000,10000,15000,20000,30000,50000,70000,100000,150000,200000,300000,500000,700000,1e6,1.5e6,2e6,3e6,5e6,7e6,1e7,1.5e7,2e7,3e7,5e7,float('inf')]
WIDTH=[30,50,80,100,150,300,400,500,700,1000,1500,3000,4000,5000,7000,10000,15000,30000,40000,50000,70000,100000,150000,300000,400000,500000,700000,1e6,1.5e6,3e6,4e6,5e6,7e6,1e7]
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
import csv
@lru_cache
def actions():
    with Path(__file__).with_name('action-terms.csv').open(encoding='utf-8',newline='') as inp:
        return {r['code']:r for r in csv.DictReader(inp)}
def upper(prior):return prior+WIDTH[bisect_right(BOUNDS,prior)]
def initial():return dict(cash=CAP,nav=CAP,held={},settle={},rights=[])
def day_start(state,day):
    state['cash']+=state['settle'].pop(day,0.)
    for item in state['rights']:
        if item['payment'] and item['payment']<=day and not item['paid']:
            state['cash']+=item['value'];item['paid']=True
def buy_plan(ranked,excluded,slots,nav,cash,lookup,restricted=None):
    orders=[];remaining=cash
    for code in ranked:
        if code in excluded:continue
        if len(orders)>=slots:break
        prior,lot,allocation=lookup(code)
        if not(lot and prior>0 and isfinite(prior)):continue
        available=remaining
        if restricted and code in restricted[0]:
            available=min(available,max(0.,restricted[1]-(cash-remaining)))
        bound=upper(prior);qty=floor(min(nav*allocation,available)/(bound*lot))*lot
        if qty<=0:continue
        reserve=qty*bound
        orders.append((code,qty,bound,reserve));remaining-=reserve
    return orders
def settlement(state,day,amount):
    state['settle'][day]=state['settle'].get(day,0)+amount
def delist(state,code,day,pos,last,kind):
    qty=pos['q'];basis=pos['cost']; amt=0.;pay='';status='old_zero'
    if kind!='old':
        terms=actions().get(code,{})
        if terms.get('status') in ('cash_confirmed','cash_terms'):
            amt=qty*float(terms['price_or_ratio']);pay=terms['payment']
            status='confirmed_cash' if pay else 'confirmed_amount_payment_unknown'
        else:
            amt=qty*last;status='unconfirmed_last_mark'
        claim=dict(code=code,day=day,value=amt,payment=pay,paid=False,status=status)
        if terms.get('status')=='stock':
            status=claim['status']='stock_entitlement'
            claim.update(successor=terms['successor'],effective=terms['effective'],units=qty*float(terms['price_or_ratio']))
        state['rights'].append(claim)
    del state['held'][code]
    return amt,basis,status,pay
def equity(state,prices):
    held=sum(x['q']*prices(c) for c,x in state['held'].items())
    receivable=sum(x['value'] for x in state['rights'] if not x['paid'])
    locked=sum(state['settle'].values())
    return state['cash']+held+locked+receivable,held,locked,receivable

