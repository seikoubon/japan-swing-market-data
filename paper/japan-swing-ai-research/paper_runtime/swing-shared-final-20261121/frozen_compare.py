"""Verify the same legacy overlap. If any compared input changed, require the original arrays."""
import io,hashlib,os,json
from pathlib import Path
import numpy as np

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def signatures(m, dates, codes):
    selected=np.intersect1d(dates,m.dates[65:])
    keys=np.intersect1d(codes,m.codes)
    js=[m.code_index[k] for k in keys]
    prefix=hashlib.sha256(json.dumps(keys.tolist(),separators=(',',':')).encode())
    rows={}
    for day in selected:
        h=prefix.copy();h.update(day.encode())
        i=m.dates.searchsorted(day)
        for frame in (m.b,m.x):
            h.update(frame[i,js].tobytes())
        rows[str(day)]=h.hexdigest()
    return rows

def full(m,dates,codes,b,x):
    days=np.intersect1d(dates,m.dates[65:])
    keys=np.intersect1d(codes,m.codes)
    js=codes.get_indexer(keys)
    js2=[m.code_index[k] for k in keys]
    rows={}
    for day in days:
        i=dates.searchsorted(day);j=m.dates.searchsorted(day)
        active=(b['ep'][i,js]>0)|(m.b['ep'][j,js2]>0)
        comparison={}
        for fields,old,new in ((('o','c','v','f','r','ep','ok'),b,m.b),(('h','l','va','av','ids'),x,m.x)):
            for field in fields:
                first=old[field][i,js][active]
                second=new[field][j,js2][active]
                diff=~np.isclose(first,second,rtol=1e-12,atol=1e-7,equal_nan=True)
                comparison[field]=int(diff.sum())
        rows[str(day)]=comparison
    return rows

def totals(rows):
    if not rows:raise ValueError('Overlap interval unavailable')
    first=min(rows)
    return {'first':first,'last':max(rows),'differing_values':{
             k:sum(row[k] for row in rows.values()) for k in rows[first]}}

def private_reference(row):
    import gzip,re
    parent=Path(__file__).resolve().parents[3]
    # Load the already-installed paper service module via its normal search path.
    import sys
    service=parent/'japan-swing-ai-research/paper_cloud'
    sys.path.insert(0,str(service))
    try:
        from r2 import connection,STATE_BUCKET,read_bytes
    finally:
        sys.path.pop(0)
    s=connection(os.environ['SWING_S3_ENDPOINT'],os.environ['PAPER_STATE_ACCESS_KEY_ID'],
                 os.environ['PAPER_STATE_SECRET_ACCESS_KEY'])
    try:
        key=row['object_sha']
        if not re.fullmatch('[0-9a-f]{64}',key):raise ValueError('Invalid reference key')
        try:raw=read_bytes(s,STATE_BUCKET,'paper-overnight/v1/resources/'+key)[0]
        except Exception:raise RuntimeError('Reference unavailable') from None
        if digest(raw)!=key or len(raw)!=row['wire']:raise ValueError('Corrupt reference')
        if row['encoding']=='gzip':raw=gzip.decompress(raw)
        elif row['encoding']!='raw':raise ValueError('Invalid codec')
        if len(raw)!=row['bytes'] or digest(raw)!=row['sha256']:raise ValueError('Bad reference shape')
        return raw
    finally:
        s.close()

def verify(m,base,dates,codes,record,load=None):
    signs=signatures(m,dates,codes)
    if signs and all(record['input'].get(day)==h for day,h in signs.items()):
        return totals({d:record['rows'][d] for d in signs})
    def checked(name):
        h=record['original'][name]
        data=load(h) if load else private_reference(record['conditional'][name])
        if digest(data)!=h:raise ValueError('Reference checksum mismatch')
        return data
    if record['original']['meta.json']!=digest((base.CACHE/'meta.json').read_bytes()):
        raise ValueError('Reference shape changed')
    shape=len(dates),len(codes)
    b=np.frombuffer(checked('bars.bin'),dtype=base.BAR).reshape(shape)
    x=np.frombuffer(checked('execution.bin'),dtype=base.EXTRA).reshape(shape)
    print('Frozen comparison rechecked',b.nbytes+x.nbytes,flush=True)
    return totals(full(m,dates,codes,b,x))
