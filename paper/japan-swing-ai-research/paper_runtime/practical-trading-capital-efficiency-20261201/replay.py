"""Read-only frozen inputs. Run under the original project with its .venv interpreter."""
import csv
import gzip
import math
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'practical-trading-methods-followup-20261201'
sys.path.insert(0,str(OLD))
import practical_replay as old
from practical_account import CAP, initial, day_start, delist, equity, upper, settlement

SINGLES=['P05','IBS0','P10','MOM','1306','1321']
COMBOS=['P10+JG04','P05+JG04','P05+P10','P05+P10+JG04','1306+JG04','1321+JG04']
REF={'P05':'IBS10_preplan','IBS0':'IBS0_preplan','P10':'A_preplan','MOM':'B_preplan','1306':'E_preplan','1321':'F_preplan','old_shared':'shared','old_JG04':'solo_JG'}
REF.update({'1306_day':'E_intraday','1321_day':'F_intraday','1306_hold':'E_hold','1321_hold':'F_hold'})
def tick_limit(px):
    bands=(3000,5000,30000,50000,300000,500000,3000000,5000000,30000000,50000000)
    tick=(1,5,10,50,100,500,1000,5000,10000,50000,100000)[bisect_left(bands,px)]
    return math.floor(px/tick+1e-10)*tick
FILES={'accounts':'portfolio way window date nav pnl cash unsettled rights day_stock night_stock day_cost night_cost day_n night_n reserve_open reserve_close clearing_not_due day_cap peak_weight unused loss_capacity locked_used claim_used reservation_slack idle_slots idle_candidates idle_lots idle_reject idle_other',
'idle-nav':'portfolio way window date unused_nav settlement claim reservation slots candidates lots rejects other',
'orders':'portfolio way window day decision phase leg code side qty limit_yen reserve price status',
'trades':'portfolio way window leg code entry exit qty basis proceeds pnl reason',
'skips':'portfolio way window date phase leg reason count',
'baseline-daily':'portfolio way window date nav pnl cash unsettled rights night_stock reserve night_n',
'baseline-orders':'portfolio way window decision day code side phase qty limit_yen reserve price status',
'baseline-trades':'portfolio way window code entry exit qty basis proceeds pnl reason',
'baseline-jg':'portfolio way window decision day code planned filled reserved pnl',
'rights-events':'portfolio way window day code qty basis valuation payment status'}
class Logs:
    def __init__(self,stack):
        self.w={}
        for key,header in FILES.items():
            writer=csv.writer(stack.enter_context(gzip.open(OUT/(key+'.csv.gz'),'wt',encoding='utf8',newline='',compresslevel=3)))
            writer.writerow(header.split());self.w[key]=writer.writerow
    def old(self,tag):
        def emit(k,name,*args):
            if k=='daily':
                day,nav,cash,stock,locked,rights,pnl,ret,rv,n=args
                self.w['baseline-daily']([*tag,day,nav,pnl,cash,locked,rights,stock,rv,n])
            elif k in ('orders','trades','jg-orders','claims'):
                key={'orders':'baseline-orders','trades':'baseline-trades','jg-orders':'baseline-jg','claims':'rights-events'}[k]
                self.w[key]([*tag,*args])
        return emit
def newstate():
    s=initial();s['clearing']={};return s
def phase_run(m,i,tag,state,ranks,ibs,jg,cal,di,log):
    portfolio,way,window=tag;legs=portfolio.split('+')
    is_margin=way=='D_margin';theory=way=='E_fraction'
    settled=way.startswith('B') or way in ('A_cap','A_fixed','A_equity')
    fixed=way in ('C_fixed','A_fixed');preplan=way in ('A_cap','A_fixed','A_equity')
    plain=way in ('C_base','C_original','D_original')
    is_margin=is_margin or way=='D_original'
    roll=(way=='B_roll' or way.startswith(('C','D','E'))) and not plain
    improved=not preplan
    day=m.days[i];p=i-1;prev=m.days[p];nav0=state['nav'];held=state['held']
    day_start(state,day);state['clearing'].pop(day,None)
    due=cal[di[day]+(2 if day>='2019-07-16' else 3)]
    sold=Counter();bought=set();before=set(held);locked_at_open={c:x['cost'] for c,x in held.items()}
    skips=Counter();res=Counter();slack=0.;rebuffed=False;last_free=0;candidate_short=False;last_lots=False
    def ordrow(phase,leg,c,side,q,bound,rv,px,status):
        log.w['orders']([*tag,day,prev,phase,leg,c,side,q,bound,rv,px,status])
    def sell(c,px,phase):
        pos=held.pop(c);amt=pos['q']*px;basis=pos['cost'];sold[c]+=1
        if settled:settlement(state,due,amt)
        else:
            state['cash']+=amt
            state['clearing'][due]=state['clearing'].get(due,0)+amt
        ordrow(phase,pos['leg'],c,'sell',pos['q'],0,0,px,'filled')
        log.w['trades']([*tag,pos['leg'],c,pos['entry'],day,pos['q'],basis,amt,amt-basis,'sale_'+phase])
    def candidates(leg):
        if leg in ('P05','IBS0'):return ibs[:60 if roll else 30]
        if leg=='JG04':return [r.code for r in jg]
        if leg[:4] in ('1306','1321'):return [leg[:4]+'0']
        return ranks.get('A' if leg=='P10' else 'B',[])[:20 if roll else 10]
    jmap={r.code:r for r in jg}
    def build(phase,leg,exclude,held_costs,available,prior_plans):
        nonlocal last_free,candidate_short,last_lots
        excluded=set(exclude)|{x[1] for x in prior_plans}
        limit_slots=5 if leg=='JG04' else 1 if leg[:4] in ('1306','1321') else 10
        occupied_leg=sum(pos['leg']==leg for pos in held.values() if pos['code'] in held_costs)
        free=min(10-len(held_costs)-len(prior_plans),limit_slots-occupied_leg)
        last_free=max(0,free)
        budget=nav0 if way in ('A_equity','C_base','C_equity') else min(CAP,nav0);gross=sum(held_costs.values())
        headroom=available if way=='A_equity' else min(available,budget-gross)
        room=max(0.,headroom-sum(x[4] for x in prior_plans))
        sleeve=budget/len(legs) if fixed else budget
        if fixed:
            used=sum(v for c,v in held_costs.items() if c in held and held[c]['leg']==leg)
            room=min(room,max(0.,sleeve-used))
        per=sleeve/limit_slots if leg!='JG04' else min(sleeve,2000000)
        if leg=='JG04':room=min(room,max(0.,2000000-sum(v for c,v in held_costs.items() if c in held and held[c]['leg']==leg)))
        names=candidates(leg);tickets=[];last_lots=False
        eligible_names=[c for c in names if c not in excluded]
        candidate_short=len(eligible_names)<max(1,free)
        for rank,c in enumerate(names):
            def miss(why):skips[(phase,leg,why)]+=1
            if c in excluded:miss('held_or_simultaneous_order');continue
            if len(tickets)>=free:miss('slots');continue
            if c in bought or (not is_margin and not theory and sold[c] and c in day_bought_before_sale):
                miss('same_day_roundtrip');continue
            j=m.j.get(c)
            if j is None:miss('missing_code');continue
            if is_margin and m.margin[p,j] not in (1,2):miss('margin_ineligible');continue
            prior=m.mark[p,j];lot=m.lot(day,c)
            if not np.isfinite(prior) or prior<=0:miss('missing_reference');continue
            if not lot and not theory:miss('unverified_lot');continue
            if leg=='JG04':
                bound=jmap[c].max_open_yen;lot=100;per_order=min(per,jmap[c].shares*bound)
            else:
                # The open can be observed before a closing order. There is no intraday synthetic fill.
                ref=m.o[i,j] if phase=='close' and improved else prior
                if not np.isfinite(ref) or ref<=0:miss('no_confirmed_open');continue
                bound=upper(prior) if preplan or way=='B_upper' or plain else tick_limit(min(upper(prior),ref*1.03))
                if bound<=0:miss('invalid_bound');continue
                per_order=per
            allow=min(room,per_order)
            q=allow/bound if theory else math.floor(allow/(bound*lot))*lot
            if q<=0:
                why='lot_or_weight' if per_order<bound*lot else 'buying_power'
                miss(why);last_lots=True;continue
            tickets.append([leg,c,q,bound,q*bound,lot,per_order]);room-=q*bound
        # One further round of lots, up to 150% of an equal share; JG04 retains its original quantity ceiling.
        if improved and not plain and leg!='JG04' and not theory and room>0:
            while True:
                changed=False
                for t in tickets:
                    step=t[3]*t[5]
                    if step<=room and t[4]+step<=1.5*per+1e-8:
                        t[2]+=t[5];t[4]+=step;room-=step;changed=True
                if not changed:break
        return tickets
    day_bought_before_sale=set()
    def fill(orders,phase):
        nonlocal slack,rebuffed
        for leg,c,q,lim,rv,lot,cap in orders:
            res[phase]+=rv;j=m.j[c];px=m.o[i,j] if phase=='open' else m.c[i,j]
            status='filled'
            if not np.isfinite(px) or px<=0:status='no_price'
            elif m.factor[i,j]!=1 or m.rights[i,j]==3:status='corporate_action'
            elif px>lim and not theory:status='limit'
            elif (m.h[i,j]==m.l[i,j] and (m.up[i,j] or m.down[i,j])) or q>m.vol[i,j]:status='liquidity'
            elif leg=='JG04' and not jmap[c].filled:status='JG04_frozen_no_fill'
            elif c in held or len(held)>=10 or (rv if theory else q*px)>state['cash']+.01:raise ValueError((day,tag,c,'reservation'))
            if status!='filled':
                skips[(phase,leg,status)]+=1;rebuffed=True;ordrow(phase,leg,c,'buy',q,lim,rv,0,status);continue
            if theory:q=rv/px
            actual=q*px;state['cash']-=actual;bought.add(c);slack+=rv-actual
            held[c]={'code':c,'leg':leg,'q':q,'cost':actual,'entry':day,'initial_q':q}
            ordrow(phase,leg,c,'buy',q,lim,rv,px,status)
    # Both opening buy legs reserve against the same PRE-auction buying power.
    op=[];close_plans=[]
    for leg in ['JG04','P05','IBS0','1306_day','1321_day']:
        if leg in legs:op+=build('open',leg,before,locked_at_open,state['cash'],op)
    night_leg=next((s for s in legs if s in ('P10','MOM','1306','1321','1306_hold','1321_hold')),None)
    if preplan and night_leg:close_plans=build('close',night_leg,before,locked_at_open,state['cash'],op)
    for c,pos in list(held.items()):
        j=m.j[c];factor=m.factor[i,j];pos['q']/=factor
        if not m.listed[i,j]:
            if not any((c,d) in old.known_delistings() for d in pd.date_range(prev,day).strftime('%Y-%m-%d')):
                pos['pending']=True;continue
            amt,basis,why,pay=delist(state,c,day,pos,m.mark[p,j]*factor,'corrected')
            log.w['rights-events']([*tag,day,c,pos['q'],basis,amt,pay,why])
            log.w['trades']([*tag,pos['leg'],c,pos['entry'],day,pos['q'],basis,amt,amt-basis,why]);continue
        sell_due=pos['leg'] not in ('P05','IBS0') or m.ibs[p,j]>.9 or (pos['leg']=='P05' and di[day]-di[pos['entry']]>=10) or pos.get('pending',False)
        if sell_due and not pos['leg'].endswith('_hold'):
            px=m.o[i,j]
            if np.isfinite(px) and pos['q']<=m.vol[i,j] and not(m.down[i,j] and m.h[i,j]==m.l[i,j]):sell(c,px,'open')
            else:pos['pending']=True;ordrow('open',pos['leg'],c,'sell',pos['q'],0,0,0,'carry')
    fill(op,'open')
    day_cost=sum(v['cost'] for v in held.values());dn=len(held)
    day_stock=sum(v['q']*(m.o[i,m.j[c]] if np.isfinite(m.o[i,m.j[c]]) else m.mark[p,m.j[c]]*m.factor[i,m.j[c]]) for c,v in held.items())
    # JG04 sells at the close. It still occupies a slot and none of those proceeds fund simultaneous buys.
    if night_leg and not preplan:
        close_plans=build('close',night_leg,held,{c:v['cost'] for c,v in held.items()},state['cash'],[])
    fill(close_plans,'close')
    for c,pos in list(held.items()):
        if (pos['leg']=='JG04' or pos['leg'].endswith('_day')) and c in bought:
            j=m.j[c]
            if np.isfinite(m.c[i,j]) and not(m.down[i,j] and m.h[i,j]==m.l[i,j]):
                day_bought_before_sale.add(c);sell(c,m.c[i,j],'close')
            else:pos['pending']=True
    for claim in state['rights']:
        if claim.get('successor') in m.j and day>=claim['effective']:
            j=m.j[claim['successor']]
            if claim.get('marked_on') and day>claim['marked_on']:claim['units']/=m.factor[i,j]
            if np.isfinite(m.mark[i,j]):claim['value']=claim['units']*m.mark[i,j];claim['marked_on']=day
    total,stock,locked,rights=equity(state,lambda c:m.mark[i,m.j[c]])
    nc=sum(v['cost'] for v in held.values());night_n=len(held)
    assert state['cash']>=-.02 and (way in ('A_equity','C_base','C_equity') or max(nc,day_cost)<=CAP+.02) and max(dn,night_n)<=10,(tag,day,nc,day_cost)
    weights=max([v['cost']/max(nc,1) for v in held.values()] or [0])
    # Mutually exclusive waterfall of the initial principal at the close, ordered and capped to avoid double counting.
    remain=max(0,CAP-nc);idle=remain;loss=min(remain,max(0,CAP-total));remain-=loss
    lc=min(remain,locked);remain-=lc;rc=min(remain,rights);remain-=rc
    rs=min(remain,slack);remain-=rs
    slot=remain if night_n==10 or last_free==0 else 0;remain-=slot
    lack=remain if candidate_short else 0;remain-=lack
    lot=remain if last_lots else 0;remain-=lot
    reject=remain if rebuffed else 0;remain-=reject
    log.w['accounts']([*tag,day,total,total-nav0,state['cash'],locked,rights,day_stock,stock,day_cost,nc,dn,night_n,res['open'],res['close'],sum(state['clearing'].values()),max(day_cost,nc),weights,idle,loss,lc,rc,rs,slot,lack,lot,reject,remain])
    spare=max(0.,total-stock-locked-rights);sl=min(spare,slack);spare-=sl
    reasons=[0.]*5;reason=0 if night_n==10 or last_free==0 else 1 if candidate_short else 2 if last_lots else 3 if rebuffed else 4
    reasons[reason]=spare
    log.w['idle-nav']([*tag,day,total-stock,locked,rights,sl,*reasons])
    for (ph,leg,why),count in skips.items():log.w['skips']([*tag,day,ph,leg,why,count])
    state['nav']=total
def main():
    old.SPEC['IBS0_preplan']=('IBS',0,'corrected','preplan','open')
    jobs=[]
    for w in ['full','common']:
        for port in SINGLES+COMBOS+['JG04']:
            if w=='full' and (port in COMBOS or port=='JG04'):continue
            modes=(['A_equity','A_cap','B_upper','B_core','B_roll','C_base','C_original','C_cash','C_equity','D_original','D_margin','E_fraction'] if port in SINGLES else ['A_fixed','C_fixed','C_original','C_cash','C_equity','D_margin'])
            for way in modes:jobs.append(((port,way,w),newstate()))
        for port in ('1306_day','1321_day','1306_hold','1321_hold'):
            for way in ('C_original','C_cash'):jobs.append(((port,way,w),newstate()))
    with TemporaryDirectory(prefix='capital-replay-') as tmp,ExitStack() as stack,np.errstate(all='ignore'):
        m=old.Market(old.CLEAN,'2016-11-14','2026-12-01',Path(tmp),old.LOTS);stack.callback(m.close)
        cal=old.calendar_days(m);di={d:i for i,d in enumerate(cal)};jg=old.jg_data();log=Logs(stack)
        refs={(k,'A','common' if k.startswith('old_') else w):initial() for k in REF for w in (['common'] if k.startswith('old_') else ['full','common'])}
        ranks={};notices=old.news()
        for i in range(1,len(m.days)):
            p=i-1;day=m.days[i];within='2018-04-02'<=day<='2026-11-26'
            if m.dates[p].month!=m.dates[i].month:ranks=old.month_rank(m,p)
            ids=np.flatnonzero(m.eligible(p)&(m.ibs[p]<.1))
            ibs=[m.codes[j] for j in ids[np.argsort(-m.adv[p,ids],kind='stable')[:60]]]
            for tag,state in refs.items():
                k,_,w=tag
                if (w=='common' and not within) or (not ranks and k not in ('P05','IBS0')):continue
                old.step(m,i,REF[k],state,ranks,notices,cal,log.old(tag),jg.get(day,()))
            for tag,state in jobs:
                k,_,w=tag
                if (w=='common' and not within) or (not ranks and k not in ('P05','IBS0')):continue
                phase_run(m,i,tag,state,ranks,ibs,jg.get(day,()),cal,di,log)
            if i%350==0:print(day,flush=True)
if __name__=='__main__':main()
