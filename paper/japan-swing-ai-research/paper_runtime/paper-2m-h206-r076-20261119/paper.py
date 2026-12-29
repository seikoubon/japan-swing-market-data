"""Paper only. Keep independent preopen, broker confirmation, and closing records."""
import argparse,re
from datetime import datetime,timezone,timedelta
from contextlib import contextmanager
from core import *
from refill import draft as refill_draft

CASES={**RULES['accounts'],'refill2':RULES['accounts']['pair2']}
def make_plan(case,watch,nav,borrow=None):
    spec=CASES[case]
    if case=='refill2':return refill_draft(watch,spec,nav,borrow)
    return plan(watch,spec[0],nav,*spec[1:],borrow=borrow)

JST=timezone(timedelta(hours=9))
TICKET=['side','code','borrow_status','fee_per_share','broker','checked_at','max_open_yen','exclude']
PLAN_FIELDS=['strategy','side','rank','code','reference_close','slot_yen','max_open_yen','nominal_shares','shares','reserved_yen','planned_yen','plan_status','borrow_status','fee_per_share','fee_basis','broker','checked_at']
EXEC_FIELDS=['open_yen','close_yen','filled','entry_yen','trading_pnl','special_fee','pnl','locked_exit','bound_exception','status']
def watches(w):
    return {key:g.sort_values('rank')[FIELDS].to_dict('records') for key,g in w.groupby('strategy')}
def verify_frozen():
    fc=read(HERE/'freeze.json')
    for f,digest in fc['files'].items():
        if sha(HERE/f)!=digest:raise ValueError('Frozen file changed: '+f)
def period_input(day,book):
    if book=='live':return HERE/'inputs/live'/day
    return HERE/'inputs'/('explore' if day<'2024-01-01' else 'holdout')
def rows(p):return pd.read_csv(p,dtype=str,keep_default_na=False).to_dict('records')
def table(records,fields):return pd.DataFrame(records,columns=fields)
@contextmanager
def book_lock(folder):
    import msvcrt
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.book.lock').open('a+b') as handle:
        if not handle.tell():handle.write(b'0');handle.flush()
        handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
def last_state(book,day):
    entries=sorted(book.glob('????-??-??/morning.json'))
    previous=[p for p in entries if p.parent.name<day]
    if any(p.parent.name>day for p in entries):raise ValueError('A later paper day already exists')
    if not previous:return None
    last=previous[-1].parent
    if not (last/'closing.json').exists():raise ValueError('Previous session is not reconciled')
    close=read(last/'closing.json')
    if close['requires_review']:raise ValueError('Previous closing contains an unresolved execution exception')
    return close
def timetable(cmd,book,day):
    if book!='live':return
    stamp=datetime.now(JST)
    today=stamp.date().isoformat()
    if day>today or (cmd!='close' and day!=today):raise ValueError('Morning orders require the current Japan date')
    if cmd in ('morning','confirm') and (stamp.hour,stamp.minute)>=(9,0):raise ValueError('The opening auction has already started; historical rehearsal is available')
    if cmd=='close' and day==today and (stamp.hour,stamp.minute)<(15,30):raise ValueError('Await the closing auction and finalized daily bars')
def check_saved(path,stamp,field):
    if sha(path)!=stamp[field]:raise ValueError(f'Immutable paper file changed: {path.name}')
def morning(p,book):
    place=HERE/'inputs/refill-live'/p.day if p.case=='refill2' else period_input(p.day,p.book)
    calendar=frame(place/'sessions.csv');session=calendar[calendar.day==p.day]
    if len(session)!=1:raise ValueError('Missing decision/entry pair')
    decision=str(session.iloc[0].decision);assert decision<p.day
    w=frame(place/'watch.csv.gz');w=w[w.day==p.day].copy()
    if p.case=='refill2':w=w[w.strategy.isin(['H206','R076'])].copy()
    if not w.decision.eq(decision).all() or w.duplicated(['strategy','code']).any():raise ValueError('Watch snapshot disagreement')
    target=book/p.day;done=target/'morning.json'
    if done.exists():
        old=read(done);check_saved(target/'watch.csv',old,'watch_sha');check_saved(target/'morning.csv',old,'morning_sha')
        if old['case']!=p.case:raise ValueError('Existing case differs')
        print('Existing morning snapshot:',target);return
    prior=last_state(book,p.day);spec=CASES[p.case]
    if prior and prior['case']!=p.case:raise ValueError('Account changed within a paper book')
    if prior and p.nav is not None:raise ValueError('Prior closing NAV is carried automatically')
    if p.book=='live' and p.nav is not None:raise ValueError('Live book starts with configured capital')
    start=prior['end_nav'] if prior else (p.nav if p.nav is not None else spec[0])
    plans=make_plan(p.case,watches(w),start)
    target.mkdir(parents=True,exist_ok=True);csv(w,target/'watch.csv')
    df=table(plans,PLAN_FIELDS);df['entry_instruction']=df.side.map({'buy':'寄成買い','short':'寄成売建'});df['exit_instruction']=df.side.map({'buy':'引成売り','short':'引成買戻し'})
    csv(df,target/'morning.csv')
    tickets=[dict(side=o['side'],code=o['code'],borrow_status='unknown' if o['side']=='short' else 'na',fee_per_share='',broker='',checked_at='',max_open_yen='',exclude='') for o in plans]
    fields=TICKET
    if p.case=='refill2':
        fields=TICKET+['exclude_reason']
        tickets=[dict(ticket,exclude_reason='') for ticket,o in zip(tickets,plans) if o['shares']>0]
    if not (target/'broker.csv').exists():csv(table(tickets,fields),target/'broker.csv')
    save(done,dict(case=p.case,day=p.day,decision=decision,previous_nav=start,rule_sha=sha(HERE/'rules.json'),watch_sha=sha(target/'watch.csv'),morning_sha=sha(target/'morning.csv'),examined=len(plans),submitted=int((df.shares>0).sum()),saved_utc=now()))
    print('Morning snapshot:',p.day,'previous NAV',start,'submitted at draft',int((df.shares>0).sum()),target)
    if p.case=='refill2' and p.book=='live':
        print(df.loc[df.shares>0,['side','rank','code','reference_close','shares']].to_string(index=False))
        print('寄り前の売建可否・特別料・見送り理由の入力先',target/'broker.csv')
def broker_tickets(v,allowed,day):
    overrides={}
    for r in v:
        k=(r['side'],r['code']);state=r['borrow_status']
        if k not in allowed or k in overrides:raise ValueError('Unknown or duplicate broker ticket')
        if state not in (('unknown','available','unavailable') if k[0]=='short' else ('na',)):raise ValueError('Invalid borrow status')
        if r['exclude'].strip().lower() not in ('','0','false','1','true'):raise ValueError('exclude accepts 1 or blank')
        r=dict(r);r['exclude']=r['exclude'].strip().lower() in ('1','true')
        if r['exclude'] and r.get('checked_at') and 'exclude_reason' in r:
            checked=datetime.fromisoformat(r['checked_at'])
            if checked.tzinfo is None or checked.astimezone(JST).date().isoformat()!=day or checked.astimezone(JST).hour>=9:
                raise ValueError('見送り判断の時刻は当日の寄り前を指定してください')
        if state in ('available','unavailable') or r['fee_per_share'] or r['max_open_yen']:
            if not r['broker'] or not r['checked_at']:raise ValueError('Record broker and preauction verification timestamp')
            t=datetime.fromisoformat(r['checked_at'])
            if t.tzinfo is None:raise ValueError('Timestamp must include Japan timezone +09:00')
            t=t.astimezone(JST)
            if t.date().isoformat()!=day or t.hour>=9:raise ValueError('Broker observation must be preauction on entry day')
        overrides[k]=r
    if set(overrides)!=allowed:raise ValueError('Broker rows missing')
    return overrides
def confirmed(target):
    d=read(target/'confirmation.json');check_saved(target/'confirmed.csv',d,'orders_sha');check_saved(target/'broker-at-confirmation.csv',d,'broker_sha')
    return d
def confirm(p,book):
    target=book/p.day;m=read(target/'morning.json');check_saved(target/'watch.csv',m,'watch_sha');check_saved(target/'morning.csv',m,'morning_sha')
    if (target/'confirmation.json').exists():
        seal=confirmed(target)
        if sha(target/'broker.csv')!=seal['broker_sha']:raise ValueError('Broker conditions changed after orders were sealed')
        print('Existing confirmed orders:',target);return
    w=watches(frame(target/'watch.csv'))
    refill=m['case']=='refill2'
    draft={(r['side'],r['code']):r for r in rows(target/'morning.csv')}
    allowed={k for k,r in draft.items() if not refill or int(r['shares'])>0}
    v=broker_tickets(rows(target/'broker.csv'),allowed,p.day)
    if refill and any(t['exclude'] and not t.get('exclude_reason','').strip() for t in v.values()):
        raise ValueError('見送り理由を broker.csv の exclude_reason に記入してください')
    orders=make_plan(m['case'],w,m['previous_nav'],borrow=v)
    if refill:
        remaining={side:min(CASES[m['case']][0],m['previous_nav'])/2 for side in ('buy','short')}
        for o in orders:
            key=(o['side'],o['code']);initial=draft[key]
            o['exclude_reason']=v.get(key,{}).get('exclude_reason','')
            # Apply the morning quantity ceiling before reserving cash for later ranks.
            capprice=o['max_open_yen']+o['fee_per_share']
            qty=0
            if int(initial['shares'])==0:o['plan_status']=initial['plan_status']
            elif o['plan_status'] in ('submit','reserve_shortfall'):
                qty=min(int(initial['shares']),100*int((remaining[o['side']]+1e-8)//(100*capprice)))
                o['plan_status']='submit' if qty else 'reserve_shortfall'
            o.update(shares=qty,planned_yen=qty*o['reference_close'],reserved_yen=qty*capprice)
            remaining[o['side']]-=o['reserved_yen']
    if refill:timetable('confirm',p.book,p.day)
    df=table(orders,PLAN_FIELDS+(['exclude_reason'] if refill else []));csv(df,target/'confirmed.csv')
    (target/'broker-at-confirmation.csv').write_bytes((target/'broker.csv').read_bytes())
    save(target/'confirmation.json',dict(case=m['case'],day=p.day,previous_nav=m['previous_nav'],orders_sha=sha(target/'confirmed.csv'),broker_sha=sha(target/'broker-at-confirmation.csv'),saved_utc=now()))
    print('Confirmed',int((df.shares>0).sum()),'orders',target)
def close(p,book):
    target=book/p.day;m=read(target/'morning.json');seal=confirmed(target);done=target/'closing.json'
    if (seal['case'],seal['day'],seal['previous_nav'])!=(m['case'],m['day'],m['previous_nav']):raise ValueError('Confirmation and morning account disagree')
    check_saved(target/'watch.csv',m,'watch_sha')
    if done.exists():
        saved=read(done);check_saved(target/'fills.csv',saved,'fills_sha')
        if m['case']!='refill2' or not saved.get('unresolved'):
            print('Existing close',saved['end_nav']);return
    orders=frame(target/'confirmed.csv');place=period_input(p.day,p.book)
    if p.book=='live':
        from signals import db,quotes_for
        from source_audit import receipt_ranges
        c=db()
        receipts=receipt_ranges()
        for kind in ('prices','master'):
            if not any(lo<=p.day<=hi for lo,hi in receipts[kind]):raise ValueError(f'Await the completed {kind} ingestion for {p.day}')
        if not c.execute('select count(*) from prices where Date=? and C>0',[p.day]).fetchall()[0][0]:raise ValueError('No final daily prices in local storage for this session')
        holes=c.execute('select count(*) from master m anti join prices p using(Date,Code) where m.Date=?',[p.day]).fetchall()[0][0]
        if holes:raise ValueError('Incomplete final price partition for the daily security master')
        w=frame(target/'watch.csv')
        q=quotes_for(c,None,w) if len(w) else pd.DataFrame(columns=QUOTE)
    else:
        q=frame(place/'quotes.csv.gz');q=q[q.day==p.day]
    if q.duplicated('code').any() or not set(orders.loc[orders.shares>0,'code'])<=set(q.code):
        raise ValueError('Closing quotes are incomplete or duplicated; keep the confirmed orders pending')
    qs={x['code']:x for x in q.to_dict('records')}
    if m['case']=='refill2':
        from paper_settlement import close_book
        close_book(target,p.day,orders,qs,m,seal,PLAN_FIELDS,EXEC_FIELDS)
        return
    fills=[dict(**o,**execute(o,qs.get(o['code']))) for o in orders.to_dict('records')]
    df=table(fills,PLAN_FIELDS+EXEC_FIELDS);csv(df,target/'fills.csv')
    # A locked adverse close is marked as a hypothetical mark. Block subsequent sessions for manual reconciliation.
    spec=CASES[m['case']];review=bool(df.locked_exit.any() or df.bound_exception.any());base=min(spec[0],m['previous_nav'])
    for side,weight in [('buy',spec[3]),('short',1-spec[3])]:
        if df.loc[df.side==side,'entry_yen'].sum()>base*weight+1e-6:review=True
    summary=dict(case=m['case'],day=p.day,decision=m['decision'],start_nav=m['previous_nav'],end_nav=m['previous_nav']+float(df.pnl.sum()),fills=int((df.filled>0).sum()),buy_pnl=float(df.loc[df.side=='buy','pnl'].sum()),short_pnl=float(df.loc[df.side=='short','pnl'].sum()),special_fee_yen=float(df.special_fee.sum()),requires_review=review,fills_sha=sha(target/'fills.csv'),confirmed_sha=seal['orders_sha'],saved_utc=now())
    save(done,summary);print('Closing NAV',summary['end_nav'],'fills',summary['fills'],'review',review)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('cmd',choices=['morning','confirm','close']);parser.add_argument('--day',required=True)
    parser.add_argument('--case',choices=CASES,default='pair2');parser.add_argument('--book',choices=['live','rehearsal'],default='live');parser.add_argument('--nav',type=float)
    p=parser.parse_args()
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',p.day):raise ValueError('Use ISO market date')
    verify_frozen();timetable(p.cmd,p.book,p.day);book=HERE/'desk'/('refill-'+p.book if p.case=='refill2' else p.book)
    with book_lock(book):{'morning':morning,'confirm':confirm,'close':close}[p.cmd](p,book)
if __name__=='__main__':main()

