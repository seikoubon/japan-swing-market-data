"""Prepare time-stamped observations from a read-only synchronized cache and run the paper desk."""
import argparse,os,sys,subprocess
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
from datetime import date,datetime,timezone,timedelta
from core import HERE,DATA,sha,read,save,frame,csv,RULES,plan
import sources,signals,sessions
import paper

def trading_calendar(extra):
    if extra is None:return
    import pandas as pd
    from urllib.parse import urlparse
    x=pd.read_csv(extra,dtype=str,keep_default_na=False)
    if list(x.columns)!=['date','is_session','source'] or x.empty:raise ValueError('Use date,is_session,source and one row for every calendar day')
    dates=pd.to_datetime(x.date,format='%Y-%m-%d',errors='raise')
    if not dates.is_unique or not dates.sort_values().reset_index(drop=True).equals(dates.reset_index(drop=True)) or (dates.diff().dropna()!=pd.Timedelta(days=1)).any():raise ValueError('Provide consecutive calendar dates, including closed days')
    if not set(x.is_session)<=set('01') or not all(urlparse(v).hostname in ('www.jpx.co.jp','www.jpx.jp') for v in x.source):raise ValueError('Check flags and official JPX source')
    builtin=sessions.extended
    def extend(observed):
        tail=observed[-1];calendar=builtin(observed);known=set(calendar)
        for r in x.itertuples():
            if observed[0]<=r.date<=calendar[-1] and (r.date in known)!=(r.is_session=='1'):raise ValueError('Supplied calendar disagrees with known sessions')
        beyond=x[x.date>tail]
        if beyond.empty:return calendar
        if pd.Timestamp(beyond.date.iloc[0])>pd.Timestamp(tail)+pd.Timedelta(days=1) and beyond.date.iloc[0]>calendar[-1]:raise ValueError('Uncovered calendar gap')
        return sorted(known|set(beyond.loc[beyond.is_session=='1','date']))
    sessions.extended=extend
def ready(day,extra=None,full_ranks=False):
    c=sources.db();actual=sources.days(c);trading_calendar(extra);all_days=sessions.extended(actual)
    if day not in all_days:raise ValueError('Entry day missing from known JPX cash-market calendar')
    idx=all_days.index(day);decision=all_days[idx-1]
    if decision not in actual:raise ValueError(f'{day}用の前営業日 {decision} が未収録です。ローカル最終市場日 {actual[-1]}。日次更新後に再実行してください。')
    # Distinguish a genuine zero-publication day from an unfinished session import.
    state=read(DATA/'state.json')
    if state.get('planned_scope',{}).get('end','')<decision:raise ValueError('Canonical update incomplete for the decision date')
    from source_audit import receipt_ranges
    spans=receipt_ranges()
    for k in ('short_sales','financials','valuation','prices','master'):
        if not any(lo<=decision<=hi for lo,hi in spans[k]):raise ValueError(f'Missing ingestion receipt for {k} on {decision}')
    if full_ranks:
        check=c.execute("""select count(*),count(*) filter(where p.Code is null),
                   count(*) filter(where p.Vo>0 and (p.C is null or p.C<=0)),
                   count(*) filter(where p.Vo>0 and p.C>0)
            from master m left join prices p using(Date,Code) where m.Date=?""",[decision]).fetchall()[0]
        if not check[0] or check[1] or check[2] or not check[3]:raise ValueError('Previous session prices incomplete: '+decision)
    pin=sha(DATA/'.remote.json');historic=HERE/'inputs/derived'
    # Never refresh the frozen research source tree in place.
    folder=HERE/'inputs/live-cache'/pin
    if (historic/'features.json').is_file() and read(historic/'features.json')['manifest_sha']==pin:folder=historic
    sources.DER=signals.DER=folder
    if not (folder/'features.json').is_file():
        folder.mkdir(parents=True,exist_ok=True)
        sources.coverage(c);sources.features(c)
    if sha(DATA/'.remote.json')!=pin:raise ValueError('Storage changed during preparation. Repeat after the pull finishes')
    dest=HERE/'inputs'/('refill-live' if full_ranks else 'live')/day
    if dest.exists() and (dest/'source-pin.json').exists():
        prev=read(dest/'source-pin.json')
        if prev['manifest_sha']!=pin:
            book='refill-live' if full_ranks else 'live'
            if (HERE/'desk'/book/day/'morning.json').exists():raise ValueError('Already saved the morning decision. Use the sealed plan')
        elif prev['decision']==decision and sha(dest/'watch.csv.gz')==prev['watch_sha']:return dest,decision
    # On a source-confirmed day with no disclosures, the latest publication can precede the decision.
    # For the market-wide live builder this is checked against the canonical receipt above.
    signals.build('live',decision,day,full_ranks=full_ranks)
    if sha(DATA/'.remote.json')!=pin:raise ValueError('Cache changed while preparing the watch')
    save(dest/'source-pin.json',dict(decision=decision,entry=day,manifest_sha=pin,watch_sha=sha(dest/'watch.csv.gz'),
       calendar_source=sessions.SOURCE,generated_utc=paper.now()))
    return dest,decision
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['morning','confirm','close','preview'])
    ap.add_argument('--day',default=datetime.now(paper.JST).date().isoformat());ap.add_argument('--case',choices=paper.CASES,default='refill2')
    ap.add_argument('--calendar',type=Path);p=ap.parse_args()
    date.fromisoformat(p.day);paper.verify_frozen()
    refill=p.case=='refill2'
    book=HERE/'desk'/('refill-live' if refill else 'live');target=book/p.day
    if p.action in ('morning','preview'):
        if p.action=='morning':paper.timetable('morning','live',p.day)
        if not (target/'morning.json').exists() or p.action=='preview':
            dest,decision=ready(p.day,p.calendar,full_ranks=refill)
        if p.action=='preview':
            from pandas import DataFrame
            w=paper.watches(frame(dest/'watch.csv.gz'));spec=paper.CASES[p.case]
            orders=paper.make_plan(p.case,w,spec[0]);path=HERE/'desk/preview'/p.day/(p.case+'.csv')
            draft=paper.table(orders,paper.PLAN_FIELDS);draft.insert(0,'decision',decision);draft.insert(1,'entry',p.day)
            draft['mode']='retrospective_plan_only';csv(draft,path);print('Reference plan only:',path);return
    subprocess.run([sys.executable,'-B',str(HERE/'paper.py'),p.action,'--book','live','--case',p.case,'--day',p.day],check=True)
if __name__=='__main__':
    try:main()
    except ValueError as error:raise SystemExit(str(error))

