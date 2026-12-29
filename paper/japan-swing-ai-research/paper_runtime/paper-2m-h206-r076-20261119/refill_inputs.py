"""Restore the full eligible queues and verify their saved prefixes before replay."""
from core import HERE, frame, csv, read, sha, save, now, DATA
from signals import db, days, select_year, feature_tables, WATCH, quotes_for
import numpy as np
import pandas as pd

OUT=HERE/'lot-refill'
def build():
    directory=OUT/'inputs'
    if (directory/'complete.json').exists():
        for name,digest in read(directory/'complete.json')['files'].items():
            assert sha(directory/name)==digest
        return
    frozen=HERE/'inputs/holdout'
    for name,digest in read(frozen/'preflight.json')['files'].items():
        assert sha(frozen/name)==digest
    manifest=read(HERE/'inputs/derived/manifest.json')['files']
    for relative,digest in manifest.items():
        if relative.endswith('.parquet') and relative.split('/')[1] in ('prices','calendar','master','indices'):
            assert sha(DATA/relative)==digest,relative
    s=frame(frozen/'sessions.csv');assert len(s)==698
    con=db();cal=days(con);features=feature_tables(cal);records=[]
    for year,group in s.groupby(s.decision.str[:4]):
        with np.errstate(divide='ignore',invalid='ignore'):
            records.extend(select_year(con,cal,int(year),group.decision.tolist(),features,rank_limit=None))
    w=pd.DataFrame(records,columns=WATCH);w=w[w.strategy.isin(['H206','R076'])]
    old=frame(frozen/'watch.csv.gz');old=old[old.strategy.isin(['H206','R076'])]
    key=['day','strategy','rank']
    def ordered(x):return x[WATCH].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(old),ordered(w[w['rank']<=10]),check_dtype=False)
    assert not w.duplicated(['day','strategy','code']).any()
    assert w.groupby(['day','strategy'])['rank'].apply(lambda x:list(x)==list(range(1,len(x)+1))).all()
    q=quotes_for(con,s,w)
    oldq=frame(frozen/'quotes.csv.gz').merge(old[['day','code']].drop_duplicates(),on=['day','code'])
    qkey=['day','code'];joined=q.set_index(qkey).loc[oldq.set_index(qkey).index]
    pd.testing.assert_frame_equal(joined,oldq.set_index(qkey),check_dtype=False)
    csv(w,directory/'watch.csv.gz');csv(q,directory/'quotes.csv.gz');csv(s,directory/'sessions.csv')
    save(directory/'complete.json',dict(utc=now(),matched_top10=len(old),full_ranks=len(w),max_ranks=w.groupby('strategy')['rank'].max().to_dict(),
        files={name:sha(directory/name) for name in ['sessions.csv','watch.csv.gz','quotes.csv.gz']}))
    print(len(w),'ranks;',len(old),'prefix rows verified')
if __name__=='__main__':build()

