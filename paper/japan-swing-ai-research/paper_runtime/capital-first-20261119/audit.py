"""Independent ledger arithmetic, matched control and canonical raw quote checks."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
DATA=ROOT.parent/'japan-swing-trading/data'
CAPITAL=2_000_000
def load(p):return pd.read_csv(p,dtype={'code':str,'day':str,'decision':str})
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    books={};keys=[];checks={}
    for folder in sorted(OUT.glob('*-*/')):
        if not (folder/'result.json').exists():continue
        d=load(folder/'daily.csv');o=load(folder/'orders.csv.gz');a=load(folder/'attempts.csv.gz');r=json.loads((folder/'result.json').read_bytes())
        assert len(d)==490 and d.day.min()=='2022-01-04' and d.day.max()=='2023-12-29'
        assert (o.decision<o.day).all() and (a.decision<a.day).all()
        assert (o.shares%100==0).all() and (o.shares>0).all()
        assert not o.duplicated(['day','side','code']).any()
        assert o.groupby(['day','side']).size().max()<=5
        assert ((o.shares*o.max_open_yen-o.reserved_yen).abs()<1e-6).all()
        assert (o.reserved_yen<=o.slot_yen+1e-6).all()
        assert np.array_equal(o.filled.to_numpy(),np.where(o.status=='filled',o.shares,0))
        f=o[o.filled>0].copy()
        independent=f.filled*(f.close_yen-f.open_yen)*np.where(f.side=='buy',1,-1)
        np.testing.assert_allclose(independent,f.pnl,atol=1e-4,rtol=0)
        np.testing.assert_allclose(f.filled*f.open_yen,f.entry_yen,atol=1e-4,rtol=0)
        grouped=o.groupby('day').pnl.sum().reindex(d.day,fill_value=0).to_numpy()
        np.testing.assert_allclose(grouped,d.pnl,atol=1e-4,rtol=0)
        expected=CAPITAL+np.cumsum(grouped)
        np.testing.assert_allclose(expected,d.nav,atol=1e-4,rtol=0)
        curve=np.r_[CAPITAL,expected];dd=100*(curve/np.maximum.accumulate(curve)-1).min()
        assert abs(dd-r['dd_pct'])<1e-9 and abs(100*(expected[-1]/CAPITAL-1)-r['net_pct'])<1e-9
        assert int(a.status.eq('under_lot').sum())==r['under_lot']
        assert not a[a.status=='under_lot'].duplicated(['day','side','code']).any()
        assert (a.loc[a.status=='under_lot','slot_yen']+1e-6<a.loc[a.status=='under_lot','max_open_yen']*100).all()
        for side in ('buy','short'):
            actual=o[o.side==side].groupby('day').reserved_yen.sum().reindex(d.day,fill_value=0).to_numpy()
            assert (actual<=d[side+'_cap'].to_numpy()+1e-6).all()
        books[folder.name]=(d,o)
        keys.append(o[['day','decision','code','open_yen','close_yen','reference_close','filled']])
        checks[folder.name]={'sessions':490,'planned_orders':len(o),'fills':len(f),'attempts':len(a),'arithmetic':'passed'}
    for family in ('G01','D01'):
        pair_d,pair_o=books[family+'-pair'];cash_d,cash_o=books[family+'-cash']
        cols=['day','decision','code','shares','filled','reference_close','reserved_yen','pnl']
        left=pair_o[pair_o.side=='buy'][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(left,cash_o[cols].reset_index(drop=True))
        np.testing.assert_allclose(pair_d.nav-cash_d.nav,pair_d.short_pnl.cumsum(),atol=1e-4,rtol=0)
        checks[family+'-matched-control']='same buy codes, quantities, fills and P&L; NAV difference equals cumulative short P&L'
    q=pd.concat(keys).drop_duplicates(['day','code'])
    con=duckdb.connect(config={'threads':2})
    paths=[str(p) for p in sorted((DATA/'clean/prices').glob('*.parquet')) if '2021-09'<=p.stem<='2023-12']
    con.read_parquet(paths,union_by_name=True).create_view('prices')
    con.register('keys',q[['day','decision','code']])
    p=con.execute("""select k.*, p.O, p.C, prev.C as prev_C from keys k
        left join prices p on p.Date=cast(k.day as date) and p.Code=k.code
        left join prices prev on prev.Date=cast(k.decision as date) and prev.Code=k.code""").df()
    joined=q.merge(p,on=['day','decision','code'],validate='one_to_one')
    np.testing.assert_allclose(joined.reference_close,joined.prev_C,atol=1e-8,rtol=0)
    f=joined[joined.filled>0]
    np.testing.assert_allclose(f.open_yen,f.O,atol=1e-8,rtol=0)
    np.testing.assert_allclose(f.close_yen,f.C,atol=1e-8,rtol=0)
    remote=json.loads((DATA/'.remote.json').read_bytes())['files']
    hashes={str(Path(p).relative_to(DATA)).replace('\\','/'):digest(Path(p)) for p in paths}
    assert all(remote[k]==v for k,v in hashes.items())
    result=dict(status='passed',checks=checks,distinct_order_day_codes=len(q),canonical_filled_quotes=len(f),canonical_price_hashes=hashes,
      preopen_causality_tests=4,holdout_evaluated=False)
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='canonical_price_hashes'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
