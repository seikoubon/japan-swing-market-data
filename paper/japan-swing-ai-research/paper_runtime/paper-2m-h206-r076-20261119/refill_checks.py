"""Rehearse the refill paper stages with an isolated book; compare an actual historical day too."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import pandas as pd
import numpy as np
import paper
from core import HERE,QUOTE,frame,csv,read,save,sha,now
from signals import WATCH
from refill_inputs import OUT

def invoke(day,action,folder):
    p=Namespace(case='refill2',day=day,book='rehearsal',nav=None)
    with paper.book_lock(folder):getattr(paper,action)(p,folder)
def input_for(temp,day,decision,w):
    place=temp/'inputs/refill-live'/day
    csv(pd.DataFrame([dict(day=day,decision=decision)]),place/'sessions.csv');csv(w,place/'watch.csv.gz')
def checks():
    with TemporaryDirectory() as td:
        temp=Path(td);shutil.copyfile(HERE/'rules.json',temp/'rules.json')
        paper.HERE=temp
        try:
            book=temp/'desk/isolated'; hist=temp/'inputs/holdout';day='2024-01-04';prev='2023-12-29'
            w=frame(OUT/'inputs/watch.csv.gz');q=frame(OUT/'inputs/quotes.csv.gz')
            w=w[w.day==day];q=q[q.day==day];input_for(temp,day,prev,w)
            invoke(day,'morning',book);invoke(day,'confirm',book)
            assert not (hist/'quotes.csv.gz').exists()
            csv(q,hist/'quotes.csv.gz');invoke(day,'close',book);base=read(book/day/'closing.json')
            expected=frame(OUT/'pair2/daily.csv').iloc[0]
            assert base['end_nav']==expected.nav and base['round_trips']==expected.filled
            # Empty watch still creates a complete day with carried NAV.
            empty='2024-01-05';input_for(temp,empty,day,w.iloc[:0])
            for action in ('morning','confirm','close'):invoke(empty,action,book)
            no=read(book/empty/'closing.json');assert no['examined']==no['fills']==0 and no['end_nav']==base['end_nav']
            # One board exclusion, an unverified short exit and a longer-than-ten queue.
            d='2024-01-09';prices=[4500]*7+[1350]*7
            fake=pd.DataFrame([(empty,d,'R076',i+1,str(71000+i),price) for i,price in enumerate(prices)],columns=WATCH)
            input_for(temp,d,empty,fake);invoke(d,'morning',book);p=book/d
            morning=frame(p/'morning.csv');sub=morning[morning.shares>0];assert sub['rank'].tolist()==[8,9,10,11,12]
            tickets=pd.read_csv(p/'broker.csv',dtype=str,keep_default_na=False)
            tickets.loc[0,['exclude','exclude_reason']]=['1','寄り前の板でストップ高張り付き懸念']
            tickets.loc[1,['borrow_status','fee_per_share','broker','checked_at']]=['available','1.75','test','2024-01-09T08:30:00+09:00']
            csv(tickets,p/'broker.csv');invoke(d,'confirm',book)
            confirmed=frame(p/'confirmed.csv')
            assert len(confirmed)==len(morning) and (confirmed.shares<=morning.shares).all()
            assert (confirmed.shares>0).sum()==4 and confirmed['rank'].max()==12
            skip=confirmed[confirmed.plan_status=='morning_skip'].iloc[0]
            assert skip.shares==0 and skip.exclude_reason==tickets.exclude_reason.iat[0]
            unchanged=~confirmed.code.isin([skip.code,tickets.code.iat[1]])
            assert (confirmed.loc[unchanged,'shares']==morning.loc[unchanged,'shares']).all()
            b=[]
            for o in confirmed.itertuples():
                b.append(dict(day=d,code=o.code,open=1350.,close=1350.,high=1360.,low=1340.,volume=100000,ul=0,ll=0,factor=1.,issue_ok=True,rights=False))
            bars=pd.DataFrame(b,columns=QUOTE);lock=tickets.code.iat[1]
            bars.loc[bars.code==lock,['open','close','high','low','ul']]=[1650.,1650.,1650.,1650.,1]
            csv(bars,hist/'quotes.csv.gz');invoke(d,'close',book);pending=read(p/'closing.json')
            assert pending['end_nav'] is None and pending['unresolved']==1 and pending['round_trips']==3
            f=frame(p/'fills.csv').set_index('code');assert f.loc[lock,'settlement']=='決済未確認' and f.loc[lock,'exit_shares']==0 and pd.isna(f.loc[lock,'pnl'])
            try:paper.last_state(book,'2024-01-10')
            except ValueError:pass
            else:raise AssertionError('Unverified NAV carried forward')
            ev=pd.read_csv(p/'settlements.csv',dtype=str,keep_default_na=False)
            ev.loc[0,['exit_date','exit_yen','evidence']]=[d,'1650','合成テストの当日仮想約定記録'];csv(ev,p/'settlements.csv')
            invoke(d,'close',book);resolved=read(p/'closing.json')
            assert resolved['end_nav']==no['end_nav']-resolved['special_fee_yen'] and resolved['special_fee_yen']>0 and resolved['unresolved']==0
            digest=sha(p/'closing.json');invoke(d,'close',book);assert sha(p/'closing.json')==digest
            save(OUT/'paper-checks.json',dict(utc=now(),historical_parity=day,zero_candidate_day=True,board_exclusion_kept_vacant=True,
                beyond_rank_ten=True,fee_applied=True,uncertain_exit_kept_open=True,confirmed_settlement_idempotent=True))
        finally:paper.HERE=HERE

if __name__=='__main__':checks()

