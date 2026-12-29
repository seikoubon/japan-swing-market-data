"""Execute the one-off study, or prepare an immutable next-session plan using the same ranking and sizing."""
from pathlib import Path
import csv,json,sys
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
from practical_account import CAP,initial,day_start,settlement,equity,delist,buy_plan,upper
from practical_market import Market,month_rank
from research_workspace import temporary_duckdb
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CLEAN=ROOT.parent/'japan-swing-trading/data/clean'
LOTS=ROOT.parent/'japan-swing-trading/research/backtest/lot_changes.json'
OLD=HERE.parent/'practical-trading-methods-research-20261201'
SPEC={}
for age in (0,10):
    for action in ('old','corrected','exclude'):
        SPEC[f'IBS{age}_{action}']=('IBS',age,action,'settled','open')
for k in 'ABCEF':
    for funds in ('settled','overnight_release','confirmed_cash','margin_reference'):
        SPEC[k+'_'+funds]=(k,0,'corrected',funds,'overnight')
for k in 'EF':
    for clock in ('intraday','hold'):
        SPEC[k+'_'+clock]=(k,0,'corrected','settled',clock)
for k in 'ABEF':
    SPEC[k+'_preplan']=(k,0,'corrected','preplan','overnight')
SPEC['IBS10_toshiba_only']=('IBS',10,'toshiba_only','settled','open')
SPEC['IBS10_preplan']=('IBS',10,'corrected','preplan','open')
for k in ('A_ex_top2','A_ex_top10','shared','solo_JG','solo_A'):
    SPEC[k]=('A',0,'corrected','settled','overnight')
PAPER={'P05_ibs_market10':'IBS10_preplan','P10_night_cash_overnight':'A_preplan','1306_overnight':'E_preplan','1321_overnight':'F_preplan','normal_momentum_overnight':'B_preplan'}
FIELDS={'daily':'strategy date nav cash invested unsettled corporate_claim pnl daily_return reservations positions','orders':'strategy decision day code side clock shares bound reserve model_price status','trades':'strategy code entry exit shares basis proceeds pnl reason','claims':'strategy day code shares basis valuation pay status','risk':'strategy entry exit code sector cap_yen adv_yen entry_move ex_rights exit_rights entry_vol_fraction','benchmark':'date index_overnight etf1306_overnight etf1321_overnight','fractional':'strategy date nav pnl ret exposure missing','matched':'strategy date capital realized_leg_pnl','rankings':'decision method rank code','jg-orders':'strategy decision day code planned filled reserved pnl'}
class Log:
    def __init__(self,stack):
        self.w={}
        for n,cols in FIELDS.items():
            self.w[n]=csv.writer(stack.enter_context((HERE/(n+'.csv')).open('w',encoding='utf-8',newline='')))
            self.w[n].writerow(cols.split())
    def __call__(self,n,*args):self.w[n].writerow(args)
def news():
    x=pd.read_csv(HERE/'dated-decisions.csv',dtype=str).fillna('')
    return {c+'0':list(g[['published','action']].sort_values('published').itertuples(index=False,name=None)) for c,g in x.groupby('code')}
def excluded_by_public_notice(m,p,code,notices):
    known=[(d,a) for d,a in notices.get(code,()) if d<=m.days[p]]
    if not known or known[-1][1]=='cancel':return False
    first=m.dates.searchsorted(known[-1][0]);j=m.j[code]
    # A separately relisted issue does not inherit a predecessor's restriction.
    return bool(np.all(m.listed[first:p+1,j]))
@lru_cache
def known_delistings():
    x=pd.read_csv(HERE/'jpx-delisting.csv',dtype=str)
    return {(r.code+'0',r.delisted) for r in x.itertuples()}
def universe(m,p,day,strategy,ranked,notices):
    key,age,action,funds,clock=SPEC[strategy]
    if key=='IBS':names=m.ibs_names(p)
    elif key in ['E','F']:names=['13060' if key=='E' else '13210']
    else:names=ranked.get(key,[])[:10]
    if action=='exclude':names=[c for c in names if not excluded_by_public_notice(m,p,c,notices)]
    if funds=='margin_reference':names=[c for c in names if m.margin[p,m.j[c]] in (1,2)]
    return names
def quantity_plan(m,p,day,name,state,ranked,notices,free,exclude,cash,nav,factors=None,restricted=None):
    key=SPEC[name][0]; slots=1 if key in ('E','F') else 10
    names=universe(m,p,day,name,ranked,notices)
    def lookup(c):
        j=m.j[c];f=1 if factors is None else factors[j]
        return m.mark[p,j]*f,m.lot(day,c),1/slots
    return buy_plan(names,set(exclude),free,nav,cash,lookup,restricted)
def step(m,i,name,state,ranked,notices,calendar,log,jg=(),frozen=None):
    key,age,action,funds,clock=SPEC[name];p=i-1;day=m.days[i];before=m.days[p];nav=state['nav'];held=state['held']
    slots=1 if key in ('E','F') else 10
    day_start(state,day);opening_cash=state['cash'];at_open=set(held);reserved=0.;sold=set()
    lag=2 if day>='2019-07-16' else 3
    due=calendar[calendar.index(day)+lag]
    def sale(c,px,why):
        pos=held.pop(c);amt=pos['q']*px;basis=pos['cost']
        if funds in ('overnight_release','margin_reference','confirmed_cash') and why=='opening':
            state['cash']+=amt;sold.add(c)
        else:settlement(state,due,amt)
        log('orders',name,before,day,c,'sell','close' if why=='intraday' else 'open',pos['q'],0,0,px,why)
        log('trades',name,c,pos['entry'],day,pos['q'],basis,amt,amt-basis,why)
        if name=='A_settled':
            j=m.j[c];a=m.days.index(pos['entry']);z=a-1
            log('risk',name,pos['entry'],day,c,m.sector[z,j],m.cap[z,j]*1e6,m.adv[z,j],m.logret[a,j],m.rights[a,j],m.rights[i,j],pos['initial_q']/m.vol[a,j])
    for c,pos in list(held.items()):
        j=m.j[c];f=m.factor[i,j];pos['q']/=f
        if not m.listed[i,j]:
            if action not in ('old','toshiba_only') and not any((c,d) in known_delistings() for d in pd.date_range(before,day).strftime('%Y-%m-%d')):
                pos['pending']=True;pos['unlisted_review']=True
                continue
            policy='old' if action=='toshiba_only' and c!='65020' else action
            amt,basis,why,pay=delist(state,c,day,pos,m.mark[p,j]*f,policy)
            log('claims',name,day,c,pos['q'],basis,amt,pay,why)
            log('trades',name,c,pos['entry'],day,pos['q'],basis,amt,amt-basis,why)
            continue
        eligible_exit=clock=='overnight' or (key=='IBS' and (m.ibs[p,j]>.9 or (age and calendar.index(day)-calendar.index(pos['entry'])>=age))) or pos.get('pending',False)
        if frozen is not None:eligible_exit=c in frozen['sell_open']
        if eligible_exit:
            if np.isfinite(m.o[i,j]) and not(m.down[i,j] and m.h[i,j]==m.l[i,j]) and (funds!='preplan' or pos['q']<=m.vol[i,j]):sale(c,m.o[i,j],'opening')
            else:
                pos['pending']=True
                log('orders',name,before,day,c,'sell','open',pos['q'],0,0,0,'carried')
    # JG04's frozen orders, original 2M buying cap and integer quantities. No auction proceeds used.
    jg_submitted=set()
    if name in ('shared','solo_JG'):
        left=opening_cash;debited=0
        for r in jg:
            if r.code in at_open or len(jg_submitted)+len(at_open)>=10:continue
            q=min(r.shares,int(left//(r.max_open_yen*100))*100)
            if q<=0:continue
            rv=q*r.max_open_yen;left-=rv;reserved+=rv;jg_submitted.add(r.code)
            fill=q if r.filled and r.opening<=r.max_open_yen and q<=r.volume else 0
            gain=fill*(r.closing-r.opening)
            log('jg-orders',name,before,day,r.code,q,fill,rv,gain)
            if fill:
                cost=fill*r.opening;state['cash']-=cost;debited+=cost;settlement(state,due,cost+gain)
                log('trades',name,r.code,day,day,fill,cost,cost+gain,gain,'JG04')
        opening_cash-=debited
    pm=clock in ('overnight','hold')
    if funds in ('margin_reference','confirmed_cash'):available=state['cash']
    elif funds=='overnight_release':available=state['cash']
    else:available=opening_cash
    excluded=set(held) if pm else at_open|set(held)
    if funds=='overnight_release':available=opening_cash  # morning proceeds released the next trading day; no same-day recycling.
    free=slots-len(held if pm else at_open)
    if name=='shared':
        excluded|=jg_submitted
        free=max(0,free-len(jg_submitted))
    if funds=='preplan':
        free=slots-len(at_open);excluded=at_open
    restricted=(sold,opening_cash) if funds=='confirmed_cash' else None
    plans=[] if name=='solo_JG' else quantity_plan(m,p,day,name,state,ranked,notices,free,excluded,available,nav,None if funds=='preplan' else m.factor[i],restricted)
    if frozen is not None:plans=frozen['buy']
    for c,q,bound,rv in plans:
        j=m.j[c];reserved+=rv;px=m.c[i,j] if pm else m.o[i,j]
        if not(np.isfinite(px) and px<=bound and q<=m.vol[i,j]) or (m.h[i,j]==m.l[i,j] and (m.up[i,j] or m.down[i,j])) or m.rights[i,j]==3 or (funds=='preplan' and m.factor[i,j]!=1):px=0.
        log('orders',name,before,day,c,'buy','close' if pm else 'open',q,bound,rv,px,'model_fill' if px else 'unfilled')
        if not px:continue
        cost=q*px;state['cash']-=cost;held[c]={'entry':day,'q':q,'initial_q':q,'cost':cost}
        if clock=='intraday':sale(c,m.c[i,j],'intraday')
    for claim in state['rights']:
        if claim.get('successor') in m.j and day>=claim['effective']:
            j=m.j[claim['successor']]
            if claim.get('marked_on') and day>claim['marked_on']:claim['units']/=m.factor[i,j]
            if np.isfinite(m.mark[i,j]):
                claim['value']=claim['units']*m.mark[i,j];claim['marked_on']=day
    total,invested,locked,rights=equity(state,lambda c:m.mark[i,m.j[c]])
    assert state['cash']>=-.01 and len(held)<=slots,(name,day,state['cash'])
    log('daily',name,day,total,state['cash'],invested,locked,rights,total-nav,total/nav-1,reserved,len(held))
    state['nav']=total
def jg_data():
    f=HERE.parent/'jg04-history-20261127/candidate_days.parquet'
    with temporary_duckdb() as db:
        df=db.execute("select day::varchar as day,code,shares,filled,max_open_yen,opening,closing,volume from read_parquet(?) where account='primary' and selected order by day,rank,code",[str(f)]).df()
    return {k:list(g.itertuples()) for k,g in df.groupby('day')}
def fractional(m,i,ranking,levels,log,actual):
    # Buy after the ranking is known. Any unobservable opening is carried at its last mark for this theoretical comparison.
    p=i-1;prior=p-1; day=m.days[i]
    e,f=[m.j[c] for c in ('13060','13210')]
    ret=m.o[i]*m.scale[i]/(m.c[p]*m.scale[p])-1
    index=m.idx.O.iloc[i]/m.idx.C.iloc[p]-1
    log('benchmark',day,index,ret[e],ret[f])
    for key in 'ABCDEF':
        ids=np.array([m.j[c] for c in ranking.get(key,[])[:10]],int) if key in 'ABC' else (np.flatnonzero(m.eligible(prior)) if key=='D' else np.array([e if key=='E' else f]))
        if not len(ids):continue
        returns=ret[ids];mean=np.where(np.isfinite(returns),returns,0).mean()
        for clock,r in [('overnight',mean)]+([('intraday',m.c[i,ids[0]]/m.o[i,ids[0]]-1),('hold',m.c[i,ids[0]]*m.scale[i,ids[0]]/(m.mark[p,ids[0]]*m.scale[p,ids[0]])-1)] if key in 'EF' else []):
            n=key+'_fractional_'+clock;old=levels.get(n,CAP);r=r if np.isfinite(r) else 0.;levels[n]=old*(1+r)
            log('fractional',n,day,levels[n],old*r,r,old,int((~np.isfinite(returns)).sum()))
        capital=actual.get(m.days[p],0.)
        log('matched',key,day,capital,capital*mean)
    if np.isfinite(index):log('matched','TOPIX',day,actual.get(m.days[p],0),actual.get(m.days[p],0)*index)
def calendar_days(m):
    with temporary_duckdb() as db:
        d=db.execute("select distinct Date::varchar as trading_day from read_parquet(?) where HolDiv in ('1','2') order by 1",[str(CLEAN/'calendar/*.parquet')]).df().trading_day.tolist()
    # Four published JPX business days beyond the stored research horizon, used only for settlement.
    return sorted(set(m.days)|set(d)|{'2026-12-02','2026-12-03','2026-12-04','2026-12-07'})
def main():
    with TemporaryDirectory(prefix='practical-followup-') as tmp, ExitStack() as stack,np.errstate(all='ignore'):
        m=Market(CLEAN,'2016-11-14','2026-12-01',Path(tmp),LOTS);stack.callback(m.close)
        log=Log(stack);notices=news();cal=calendar_days(m)
        archive=pd.read_csv(OLD/'trades.csv',dtype={'code':str})
        wins=archive[archive.strategy=='P10_night_cash_overnight'].groupby('code').pnl_yen.sum().sort_values(ascending=False)
        top2=set(wins.index[:2]);top10=set(wins.index[:10])
        actual=pd.read_csv(OLD/'daily.csv',usecols=['strategy','date','invested'])
        actual=dict(actual[actual.strategy=='P10_night_cash_overnight'][['date','invested']].values)
        jg=jg_data(); states={n:initial() for n in SPEC};level={};ranks={};prev={}
        for i in range(1,len(m.days)):
            p=i-1;d=m.days[i];prev=ranks
            if m.dates[i].month!=m.dates[p].month:
                ranks=month_rank(m,p)
                for k,items in ranks.items():
                    for j,c in enumerate(items[:20]):log('rankings',m.days[p],k,j+1,c)
            if prev and p>=1:fractional(m,i,prev,level,log,actual)
            for name in SPEC:
                if not name.startswith('IBS') and not ranks:continue
                if name in ('solo_JG','shared','solo_A') and not('2018-04-02'<=d<='2026-11-26'):continue
                rk=ranks
                if name.startswith('A_ex_'):
                    excluded=top2 if name.endswith('top2') else top10
                    rk={'A':[c for c in ranks['A'][:20] if c not in excluded]}
                step(m,i,name,states[name],rk,notices,cal,log,jg.get(d,()))
        (HERE/'final-research-state.json').write_text(json.dumps(states,ensure_ascii=False,default=float),encoding='utf-8')
if __name__=='__main__':main()

