"""Keep unresolved paper positions separate from completed round trips."""
from datetime import date, datetime
import math
import numpy as np
import pandas as pd
from core import execute,csv,save,read,sha,now
from pathlib import Path

PENDING='決済未確認'
ENTRY_PENDING='寄り約定未確認'
EVIDENCE=['side','code','entry_shares','exit_date','exit_yen','evidence']
EXTRA=['exclude_reason','settlement','exit_shares','mark_yen','marked_pnl','settlement_evidence']

def observe(o,q):
    if q:
        q=dict(q)
        for key in ('open','high','low','close','factor','ul','ll'):
            if pd.isna(q.get(key)):q[key]=np.nan
    qty=o['shares']
    valid_open=bool(q and np.isfinite(q['open']) and q['open']>0 and q['issue_ok'] and not q['rights'] and q['factor']==1)
    missing_close=valid_open and (not np.isfinite(q['close']) or q['close']<=0)
    short=o['side']=='short'
    entry_flag='ll' if short else 'ul'
    exit_flag='ul' if short else 'll'
    uncertain_entry=False
    if qty and valid_open:
        same_range=q['low']==q['high']==q['open']
        uncertain_entry=same_range and (missing_close or q['close']==q['open']) and q[entry_flag] not in (0,1)
        if same_range and q[entry_flag]==1 and missing_close:
            trade=execute(o,dict(q,close=q['open'],ul=int(not short),ll=int(short)))
        elif uncertain_entry or missing_close:
            trade=execute(o,None)
            if not uncertain_entry:
                trade.update(filled=qty,entry_yen=qty*q['open'],open_yen=q['open'],special_fee=qty*o['fee_per_share'],
                             bound_exception=q['open']>o['max_open_yen']+1e-7)
        elif same_range and q[exit_flag] not in (0,1) and q['close']==q['open']:
            trade=execute(o,{**q,exit_flag:0})
        else:trade=execute(o,q)
    else:trade=execute(o,q)
    filled=trade['filled']; mark=q['close'] if filled and not missing_close else None
    extreme=q['high' if short else 'low'] if filled else None
    uncertain_exit=bool(filled and (missing_close or trade['locked_exit'] or
        (q[exit_flag]!=0 and (not np.isfinite(extreme) or mark==extreme))))
    state=ENTRY_PENDING if uncertain_entry else PENDING if uncertain_exit else '仮想決済' if filled else '建玉なし'
    marked=(filled*(mark-q['open'])*(-1 if short else 1)-trade['special_fee']) if mark is not None else None
    if uncertain_entry or uncertain_exit:
        trade.update(status='entry_unconfirmed' if uncertain_entry else 'exit_unconfirmed',close_yen=None,pnl=None,trading_pnl=None)
    return {**o,**trade,'settlement':state,'mark_yen':mark,'marked_pnl':marked,'exit_shares':0 if not filled or uncertain_exit else filled,'settlement_evidence':''}

def close_book(target,day,orders,quotes,m,seal,plan_fields,exec_fields):
    fills=[observe(o,quotes.get(o['code'])) for o in orders.to_dict('records')]
    pending={(r['side'],r['code']):r for r in fills if r['settlement']==PENDING}
    evidence=target/'settlements.csv'
    if pending and not evidence.exists():
        csv(pd.DataFrame([{'side':s,'code':c,'entry_shares':r['filled']} for (s,c),r in pending.items()],columns=EVIDENCE),evidence)
    if evidence.exists():
        tickets=pd.read_csv(evidence,dtype=str,keep_default_na=False)
        if tickets.duplicated(['side','code']).any():raise ValueError('Duplicate settlement evidence')
        for ticket in tickets.to_dict('records'):
            if not any(ticket[k] for k in ('exit_date','exit_yen','evidence')):continue
            key=ticket['side'],ticket['code'];r=pending.get(key)
            if r is None or ticket['exit_date']!=day or int(ticket['entry_shares'])!=r['filled'] or not ticket['evidence'].strip():
                raise ValueError('Require evidence for same-session settlement of the full pending position')
            price=float(ticket['exit_yen'])
            if not math.isfinite(price) or price<=0:raise ValueError('Invalid settlement price')
            raw=r['filled']*(price-r['open_yen'])*(-1 if key[0]=='short' else 1)
            r.update(settlement='決済照合済',exit_shares=r['filled'],close_yen=price,trading_pnl=raw,pnl=raw-r['special_fee'],status='closed_with_evidence',settlement_evidence=ticket['evidence'])
    df=pd.DataFrame(fills,columns=plan_fields+exec_fields+EXTRA)
    unresolved=df.settlement.isin([PENDING,ENTRY_PENDING]);start=m['previous_nav']
    realized=float(df.pnl.sum());cap=min(2000000,start)/2
    review=bool(df.bound_exception.any() or any(df.loc[df.side==s,'entry_yen'].sum()>cap+1e-5 for s in ('buy','short')))
    marks=df.loc[unresolved,'marked_pnl'];estimate=None if marks.isna().any() else start+realized+float(marks.sum())
    state=dict(day=day,case=m['case'],decision=m['decision'],start_nav=start,end_nav=None if unresolved.any() else start+realized,
        marked_nav=estimate,settled_pnl=realized,unresolved=int(unresolved.sum()),examined=len(df),orders=int((df.shares>0).sum()),
        fills=int((df.filled>0).sum()),round_trips=int((df.exit_shares>0).sum()),special_fee_yen=float(df.special_fee.sum()),
        buy_pnl=float(df.loc[df.side=='buy','pnl'].sum()),short_pnl=float(df.loc[df.side=='short','pnl'].sum()),
        requires_review=bool(unresolved.any() or review),confirmed_sha=seal['orders_sha'],saved_utc=now())
    if unresolved.any() and not (target/'first-pending.json').exists():
        csv(df,target/'first-pending-fills.csv');save(target/'first-pending.json',state)
    csv(df,target/'fills.csv');state['fills_sha']=sha(target/'fills.csv');save(target/'closing.json',state)
    print(day,'確定残高',state['end_nav'],'決済等未確認',state['unresolved'],'記録',target)

