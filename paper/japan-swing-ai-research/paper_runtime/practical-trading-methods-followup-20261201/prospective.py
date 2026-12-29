"""Prospective paper planning. The paper runner seals these instructions before the session."""
import copy
from practical_replay import PAPER,SPEC,quantity_plan,month_rank
from practical_account import day_start
def ranks_asof(m,p,target):
    if m.days[p][:7]!=target[:7]:end=p
    else:
        ends=[i for i in range(p) if m.days[i][:7]!=m.days[i+1][:7]]
        if not ends:return {}
        end=ends[-1]
    return month_rank(m,end)
def plan(m,p,day,states,cal,ranks):
    result={}
    for label,name in PAPER.items():
        state=copy.deepcopy(states[label]);day_start(state,day)
        held=state['held'];key,age,_,_,clock=SPEC[name]
        slots=1 if key in ('E','F') else 10
        buys=quantity_plan(m,p,day,name,state,ranks,{},slots-len(held),held,state['cash'],state['nav'])
        sells=[c for c,pos in held.items() if clock=='overnight' or pos.get('pending') or (key=='IBS' and (m.ibs[p,m.j[c]]>.9 or cal.index(day)-cal.index(pos['entry'])>=age))]
        result[label]={'buy':buys,'sell_open':sells,'buy_session':'close' if clock=='overnight' else 'open',
            'preorder_cash':state['cash'],'opening_positions':len(held),'nav':state['nav'],'ranked':list(ranks.get(key,[])[:10]) if key in 'ABC' and len(key)==1 else (m.ibs_names(p) if key=='IBS' else ['13060' if key=='E' else '13210'])}
    return result

