"""Publish inventory, receipt-backed zero-publication months and independent preflight evidence."""
from sources import *
from signals import MARKET,LABELS
from collections import defaultdict
from bisect import bisect_left

def receipt_ranges():
    state=read(DATA/'state.json');ranges=defaultdict(list)
    for record in state['bulk'].values():
        if record.get('start') and record.get('end'):ranges[record['dataset']].append((record['start'],record['end']))
    for r in state['requests'].values():
        day=r.get('params',{}).get('date')
        if day and 'count' in r:ranges[r['dataset']].append((day,day))
    return ranges
def verify_sources():
    c=db();cal=days(c);h=DER/'manifest.json';manifest=read(h)
    assert all(v==read_remote for key,v in manifest['files'].items() for read_remote in [remote_files[key]])
    market=[d for d in cal if d>='2022-01-01'];ranges=receipt_ranges();daily=[]
    for kind,key in [('short_sales','DiscDate'),('valuation','Date'),('financials','DiscDate'),('prices','Date'),('master','Date'),('indices','Date')]:
        data=dict(c.execute(f"select cast({key} as varchar),count(*) from {kind} where {key}>=DATE '2022-01-01' group by 1").fetchall())
        r=ranges[kind]
        for d in market:
            count=data.get(d,0);covered=any(lo<=d<=hi for lo,hi in r)
            status='records' if count else ('covered_no_records' if covered else 'source_missing')
            daily.append((kind,d,count,covered,status))
    day_audit=pd.DataFrame(daily,columns=['source','day','rows','ingestion_receipt','status'])
    csv(day_audit,DER/'daily-coverage.csv')
    if (day_audit.status=='source_missing').any():raise ValueError(day_audit[day_audit.status=='source_missing'].head().to_string())
    if (day_audit.query("source in ['prices','master','valuation','indices']").rows==0).any():raise ValueError('Missing market-wide daily data')
    # Distinguish unreported holdings from an incomplete feed. Include all master-listed issuer-months plus any delisted issuer disclosure.
    universe=c.execute("select distinct Code,strftime(Date,'%Y-%m') as month from master where Date>=DATE '2022-01-01'").df()
    n=pd.read_csv(DER/'short-publication-counts.csv.gz',dtype={'Code':str});n=n[n.month>='2022-01']
    months=universe.merge(n,on=['Code','month'],how='outer',validate='one_to_one')
    short=day_audit[day_audit.source=='short_sales'].copy();short['month']=short.day.str[:7]
    covered=short.groupby('month').ingestion_receipt.all()
    months['source_covered']=months.month.map(covered);months['publications']=months.publications.fillna(0).astype(int)
    months['status']=np.select([months.publications>0,months.source_covered.eq(True)],['published','no_publication'],default='source_missing')
    csv(months.sort_values(['month','Code']),DER/'short-issuer-month-status.csv.gz')
    if months.status.eq('source_missing').any():raise ValueError('Uncovered issuer-months require review')
    anchor=cal[bisect_left(cal,'2022-12-01')-1]
    labels=pd.read_csv(LABELS,dtype={'code':str},keep_default_na=False);old=set(labels.loc[(labels.use_year==2023)&labels.sector.ne(''),'code'])
    eligible=set(c.execute(f"select Code from master where Date=? and {MARKET} and S33 not in ('9999','-','')",[anchor]).df().Code)
    allnormal=set(c.execute(f"select Code from master where Date=? and {MARKET}",[anchor]).df().Code)
    union=sorted(old|eligible);mix=pd.DataFrame(dict(code=union));mix['prior_jpx']=mix.code.isin(old);mix['jq_eligible_sector']=mix.code.isin(eligible);mix['ordinary_eligible_at_anchor']=mix.code.isin(allnormal)
    csv(mix,DER/'annual-universe-overlap.csv')
    p=HERE/'inputs';criteria=['day','strategy','rank','code','reference_close']
    regenerated=frame(p/'check/watch.csv.gz')[criteria];frozen=frame(p/'explore/watch.csv.gz');frozen=frozen[frozen.day>='2023-01-01'][criteria]
    pd.testing.assert_frame_equal(regenerated.sort_values(criteria).reset_index(drop=True),frozen.sort_values(criteria).reset_index(drop=True),check_dtype=False)
    q=frame(p/'check/quotes.csv.gz').sort_values(['day','code']).reset_index(drop=True)
    ref=frame(p/'explore/quotes.csv.gz');ref=ref[ref.day>='2023-01-01'].sort_values(['day','code']).reset_index(drop=True)
    pd.testing.assert_frame_equal(q,ref,check_dtype=False)
    j=dict(utc=now(),source_files=len(manifest['files']),market_days=len(market),begin=market[0],end=market[-1],
        short_status=months.status.value_counts().to_dict(),covered_short_months=int(covered.sum()),issuer_months=len(months),
        scope_2023=dict(anchor=anchor,jpx=len(old),master=len(eligible),intersection=len(old&eligible),jpx_only=len(old-eligible),jpx_only_eligible=len((old-eligible)&allnormal),master_only=len(eligible-old)),
        exact_training_ranks=regenerated.strategy.value_counts().to_dict(),exact_training_bars=len(q))
    save(DER/'source-audit.json',j);print(j)
def stage_check():
    import sys
    sys.path.insert(0,str(WORK/'jp001-common-addendum'))
    from single_order import BAR,EXTRA
    folder=HERE/'inputs/holdout';meta=read(CACHE/'meta.json');dates=pd.Index([d[0] for d in meta['days']]);codes=pd.Index(meta['codes'])
    b=np.memmap(CACHE/'bars.bin',mode='r',dtype=BAR,shape=(len(dates),len(codes)))
    e=np.memmap(CACHE/'execution.bin',mode='r',dtype=EXTRA,shape=b.shape)
    q=frame(folder/'quotes.csv.gz');w=frame(folder/'watch.csv.gz')
    i=dates.get_indexer(q.day);j=codes.get_indexer(q.code);assert (i>0).all() and (j>=0).all()
    for name,arr in [('open',b['o']),('close',b['c']),('volume',b['v']),('high',e['h']),('low',e['l']),('factor',b['f'])]:
        x=q[name].to_numpy(dtype=float);np.testing.assert_allclose(x,arr[i,j],rtol=0,atol=1e-8,equal_nan=True,err_msg=name)
    assert np.array_equal(q.issue_ok,(b['ep'][i,j]>0)&(b['ep'][i,j]==b['ep'][i-1,j]))
    assert np.array_equal(q.rights,b['r'][i,j]!=0)
    i=dates.get_indexer(w.decision);j=codes.get_indexer(w.code);assert (i>=0).all() and (j>=0).all()
    np.testing.assert_allclose(w.reference_close,b['c'][i,j],rtol=0,atol=1e-8)
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='preflight.json'}
    save(folder/'preflight.json',dict(utc=now(),bar_keys=len(q),reference_prices=len(w),source_audit_sha=sha(DER/'source-audit.json'),files=files,
       script_hashes={x:sha(HERE/x) for x in ['signals.py','sources.py','source_audit.py','sessions.py']}))
    print('Stage6 quote rows',len(q),'reference closes',len(w))
if __name__=='__main__':
    import sys
    remote_files=read(DATA/'.remote.json')['files']
    if '--stage' in sys.argv:stage_check()
    else:verify_sources()

