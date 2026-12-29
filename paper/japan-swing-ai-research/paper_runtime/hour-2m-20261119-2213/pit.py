from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
import duckdb
from engine import OUT, R, save, sha

DATA=R.parent.parent/'japan-swing-trading/data'
def read(kind,cols):
    files=[p for p in sorted((DATA/'clean'/kind).glob('*.parquet')) if '2020-01'<=p.stem<='2023-12']
    con=duckdb.connect(config={'threads':2})
    try:
        data=con.read_parquet([str(p) for p in files],union_by_name=True).project(cols).df()
    finally:con.close()
    p=OUT/('source-'+kind+'.json')
    if not p.exists():
        hashes={f.relative_to(DATA).as_posix():sha(f) for f in files};remote=json.loads((DATA/'.remote.json').read_bytes())['files']
        assert all(remote[k]==h for k,h in hashes.items())
        save(p,hashes)
    return data
class Events:
    def __init__(self,table,date='DiscDate'):
        f=table.copy();f['date']=pd.to_datetime(f[date]).dt.strftime('%Y-%m-%d')
        f=f.dropna(subset=['date','score'])
        self.by={d:g.groupby('Code').score.mean() for d,g in f.groupby('date')}
    def get(self,day,age):
        # A full decision session intervenes after publication, including for weekend filings.
        hi=day.dates[-2];lo=day.dates[-2-age]
        z=[self.by[k] for k in sorted(self.by) if lo<k<=hi]
        if not z:return np.zeros(len(day.ids))
        s=pd.concat(z);return s[~s.index.duplicated(keep='last')].reindex(day.codes).fillna(0).to_numpy()

