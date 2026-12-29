"""Use the exact previous EDINET filing crosswalk and exclude unresolved originals."""
import json
import duckdb
import numpy as np
import pandas as pd
from engine import R,OUT,sha,save
PREVIOUS=R/'hour-2m-20261119'
PIT=PREVIOUS/'queria-data/eligible_filings.parquet'
SNAP=PREVIOUS/'queria-snapshot'
def load(fields):
    provenance=json.loads((PREVIOUS/'queria-data/provenance.json').read_bytes())
    assert sha(PIT)==provenance['joined_sha']
    for name,digest in provenance['input_hashes'].items():assert sha(SNAP/name)==digest
    c=duckdb.connect(config={'threads':2})
    cols='entry,code,doc,issuer,submitted,cutoff,period_end,period_start,prev_doc,prev_amended,cf_available,correction_mask'
    frame=c.read_parquet(str(PIT)).project(cols).df()
    frame=frame[frame.cf_available & ~frame.correction_mask & (frame.submitted<frame.cutoff)].copy()
    frame=frame[(frame.period_end-frame.period_start).dt.days.between(345,380)]
    facts=c.read_parquet(str(SNAP/'business_results.parquet')).filter("filing_submitted_at < '2024-01-01' AND filing_type='120'").project(','.join(['doc_id','year_offset','fiscal_year','edinet_code','filing_submitted_at']+fields)).df()
    current=facts[facts.year_offset==0].set_index('doc_id');assert current.index.is_unique
    frame=frame.join(current[fields],on='doc')
    old_is_safe=(frame.prev_amended.isna() | (frame.prev_amended>=frame.cutoff))
    frame.loc[~old_is_safe,'prev_doc']=None
    frame=frame.join(current[fields].add_prefix('previous_'),on='prev_doc')
    assert (current.filing_submitted_at.reindex(frame.doc).to_numpy()==frame.submitted.to_numpy()).all()
    assert (current.edinet_code.reindex(frame.doc).to_numpy()==frame.issuer.to_numpy()).all()
    c.close()
    return frame,facts
def group(frame):
    return {k:g.set_index('code') for k,g in frame.groupby('entry')}
def age(x,f,dates):
    published=f.submitted.dt.strftime('%Y-%m-%d').fillna('9999').to_numpy()
    return dates.searchsorted(x.entry)-dates.searchsorted(published,side='right')+1
