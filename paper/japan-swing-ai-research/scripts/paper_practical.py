"""Use the existing daily update for five paper accounts. All fills are theoretical."""
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import sys
import numpy as np
import pandas as pd
import paper_no_rss as daily
from paper_drafts import REFERENCE_START, REFERENCE_STATUS, reconstruction
from r2_cache import publish

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'paper_runtime/practical-trading-methods-followup-20261201'
sys.path.insert(0,str(FROZEN))
from prospective import plan,ranks_asof
from practical_replay import Market,LOTS,CLEAN,PAPER,step
from practical_account import initial,CAP
BOOK=ROOT/'output/paper-practical'
START='2026-12-02'

def read(path):return json.loads(path.read_bytes())
def file_once(path,value):
    if path.exists():raise ValueError('既存の確定記録があります '+path.name)
    path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,value)

def run(now,calendar):
    day=now.date().isoformat();stamp=now.isoformat(timespec='seconds')
    registration=BOOK/'accounts.json'
    if not registration.exists():
        file_once(registration,dict(first_day=START,registered=stamp,accounts=PAPER,capital_each=CAP,mode='paper',cost='未計測'))
    elif read(registration)['accounts']!=PAPER:raise ValueError('登録済みの仕様と一致しません')
    available=[x for x in calendar if x<day or (x==day and (now.hour,now.minute)>=(15,30))]
    through=available[-1];next_day=calendar[calendar.index(through)+1]
    eligible_to_plan=next_day>day or (next_day==day and (now.hour,now.minute)<(9,0))
    previous=sorted(BOOK.glob('20??-??-??/closing.json'))
    last=previous[-1].parent.name if previous else ''
    states=read(previous[-1])['states'] if previous else {label:initial() for label in PAPER}
    dates=[x for x in available if x>=START and x>last]
    need_plan=eligible_to_plan and next_day>=START and not (BOOK/next_day/'plan.json').exists()
    if not dates and not need_plan:return dict(status='already_complete',through=through)
    # Both the source coverage and the private R2 manifest are checked by the existing daily runner.
    reason=daily.close_ready(through)
    if reason:raise ValueError(reason)
    first_required=dates[0] if dates else through
    first=(pd.Timestamp(first_required)-pd.DateOffset(months=15)).strftime('%Y-%m-01')
    with TemporaryDirectory(prefix='practical-paper-') as tmp, ExitStack() as stack,np.errstate(all='ignore'):
        m=Market(CLEAN,first,through,Path(tmp),LOTS);stack.callback(m.close)
        if m.days[-1]!=through:raise ValueError('日足が対象日に未到達')
        for d in dates:
            i=m.days.index(d);path=BOOK/d/'plan.json'
            stored=read(path) if path.is_file() else None
            if stored and (stored['filed'][:10]>d or (stored['filed'][:10]==d and stored['filed'][11:16]>='09:00')):
                raise ValueError('予定ファイルが寄り前に固定されていません')
            reference = None
            if stored is None and d >= REFERENCE_START:
                ranks = ranks_asof(m, i-1, d)
                if not all(len(ranks.get(k, [])) >= 10 for k in ('A','B')):
                    raise ValueError('前月末順位を形成できません')
                stored = {'accounts': plan(m, i-1, d, states, calendar, ranks)}
                reference = dict(reconstruction(d, m.days[i-1]), plan=stored)
            logs={};before={k:v['nav'] for k,v in states.items()}
            def collect(k,*args):logs.setdefault(k,[]).append(args)
            for label,name in PAPER.items():
                instructions=stored['accounts'][label] if stored else {'buy':[],'sell_open':[]}
                from paper_actions import verify_market
                verify_market(m,i,states[label])
                step(m,i,name,states[label],{}, {},calendar,collect,frozen=instructions)
            file_once(BOOK/d/'closing.json',dict(day=d,filed=stamp,states=states,previous=before,logs=logs,
                      reconstruction=reference,status=REFERENCE_STATUS if reference else '日足モデル' if stored else '寄り前予定なし・新規注文なし',measured_cost=None))
        if need_plan:
            p=m.days.index(through);rank=ranks_asof(m,p,next_day)
            if not all(len(rank.get(k,[]))>=10 for k in ('A','B')):raise ValueError('前月末順位を形成できません')
            plans=plan(m,p,next_day,states,calendar,rank)
            file_once(BOOK/next_day/'plan.json',dict(day=next_day,decision=through,filed=stamp,accounts=plans,
                 execution='寄り売りと後場引成は別注文。日足による理論約定。',measured_cost=None))
    return dict(status='complete',closed=dates,planned=next_day if need_plan else None)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['update']);parser.parse_args()
    try:
        with daily.holdout.book_lock(BOOK):
            output=run(daily.ledger.now(),daily.paper_inputs.local_calendar())
    except (ValueError,KeyError,OSError,AssertionError) as exc:
        print(json.dumps(dict(status='pending',reason=str(exc)),ensure_ascii=True));sys.exit(2)
    print(json.dumps(output,ensure_ascii=True))
