"""Point-in-time inputs for the frozen financial and Bank of Japan rules."""
from collections import Counter
import hashlib
import io
from pathlib import Path
import re
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from replay import A,D,OUT,engine,read
from holdout_market import DATA,END,SOURCES,raw,dated_files

SNAP=A/'queria-snapshot'
DATES_COLS=['entry','decision','code','sector']
NUM=['operating_cash_flow','investing_cash_flow','net_assets','net_sales','total_assets','cash_and_equivalents']

def eligible(m):
    frames=[]
    for t in m.sessions:
        x=engine.Day(m,t,m.sectors)
        frames.append(pd.DataFrame(dict(entry=x.entry,decision=x.day,code=x.codes,sector=x.sec)))
    f=pd.concat(frames,ignore_index=True)
    f['cutoff']=pd.to_datetime(f.decision)+pd.Timedelta(days=1)
    return f

def queria_panel(m,key):
    receipt=read(SNAP/'receipt.json')
    manifest=read(SNAP/'manifest.json')
    hashes={}
    for name in ('documents.parquet','business_results.parquet','manifest.json'):
        digest=engine.sha(SNAP/name)
        assert receipt['objects'][name]['sha256']==digest
        hashes[name]=digest
        if name.endswith('.parquet'):
            assert manifest['files'][name]['sha256']==digest
    with duckdb.connect(config={'threads':2}) as con:
        docs=con.execute("""
         select distinct doc_id,edinet_code,sec_code,submit_datetime,period_end,period_start,doc_type_code,
                         parent_doc_id,is_withdrawn,ope_datetime,doc_info_edit_status,disclosure_status
         from read_parquet(?) where submit_datetime < '2026-01-01' and doc_type_code in ('120','130')
        """,[str(SNAP/'documents.parquet')]).df()
        facts=con.execute(f"""
         select doc_id,edinet_code,sec_code,filing_submitted_at as submit_datetime,period_end,filing_sec_code,{','.join(NUM)}
         from read_parquet(?) where filing_submitted_at < '2026-01-01' and filing_type='120' and year_offset=0
        """,[str(SNAP/'business_results.parquet')]).df()
    keys=['doc_id','edinet_code','sec_code','submit_datetime','period_end']
    assert not facts.doc_id.duplicated().any()
    assert (facts.sec_code==facts.filing_sec_code).all()
    metadata=docs.copy()
    ambiguous=docs.groupby('doc_id').period_start.transform('nunique')>1
    docs.loc[ambiguous,'period_start']=pd.NaT
    docs=docs[[*keys,'period_start','doc_type_code','parent_doc_id']].drop_duplicates()
    assert not docs.doc_id.duplicated().any()
    originals=docs.loc[docs.doc_type_code=='120'].copy()
    doc=originals.merge(facts[keys+NUM],on=keys,how='left',validate='one_to_one',indicator=True)
    assert (doc._merge=='both').sum()==len(facts)
    roots={i:i for i in doc.doc_id}
    unavailable={}
    orphan=[]
    for r in docs.loc[docs.doc_type_code=='130'].sort_values('submit_datetime').itertuples():
        root=roots.get(r.parent_doc_id)
        if root:
            roots[r.doc_id]=root
            unavailable.setdefault(root,r.submit_datetime)
        elif pd.notna(r.sec_code):
            orphan.append((str(r.sec_code),r.edinet_code,r.period_end,r.submit_datetime))
    changed=(metadata.is_withdrawn.eq(True)|metadata.doc_info_edit_status.isin(['1','2'])|
             metadata.disclosure_status.isin(['1','2']))
    for doc_id, group in metadata.loc[changed & metadata.doc_type_code.eq('120')].groupby('doc_id'):
        submitted=group.submit_datetime.min()
        observed=group.ope_datetime.dropna().min()
        change=max(observed,submitted) if pd.notna(observed) else submitted
        unavailable[doc_id]=min(unavailable.get(doc_id,change),change)
    # An unlinked amendment with an identified issuer and report date masks the corresponding original.
    for code,issuer,period,stamp in orphan:
        match=doc[(doc.sec_code==code)&(doc.edinet_code==issuer)&(doc.period_end==period)&(doc.submit_datetime<=stamp)]
        if len(match):
            for rid in match.doc_id:
                unavailable[rid]=min(unavailable.get(rid,stamp),stamp)
    doc['amended_at']=doc.doc_id.map(unavailable)
    events=[]
    clean=doc.dropna(subset=['sec_code','period_end','submit_datetime']).sort_values(['submit_datetime','doc_id'])
    for code, g in clean.groupby('sec_code',sort=False):
        accepted=g.period_end.eq(g.period_end.cummax())
        part=g.loc[accepted,['doc_id','submit_datetime','period_start','period_end','amended_at',*NUM]].copy()
        part['code']=str(code)
        events.append(part)
    f=pd.merge_asof(eligible(m).sort_values(['cutoff','code']),
                    pd.concat(events,ignore_index=True).rename(columns={'submit_datetime':'submitted'}).sort_values(['submitted','code']),
                    left_on='cutoff',right_on='submitted',by='code',allow_exact_matches=False,direction='backward')
    assert (f.submitted.dropna()<f.loc[f.submitted.notna(),'cutoff']).all() and not f.duplicated(['entry','code']).any()
    mask=f.amended_at.notna()&(f.amended_at<f.cutoff)
    length=(f.period_end-f.period_start).dt.days.between(345,380)
    if key=='NZ001':
        relevant=f.sector.eq('銀行業')
        required=['operating_cash_flow','cash_and_equivalents','net_assets','total_assets']
    else:
        relevant=pd.Series(True,index=f.index)
        required=['operating_cash_flow','cash_and_equivalents','total_assets']
    usable=f[required].notna().all(axis=1)&length&~mask
    coverage={
      'snapshot':receipt['snapshot'],'hashes':hashes,'published_rows':len(docs),'unlinked_corrections_with_code':len(orphan),
      'point_in_time':'EDINET local JST; cutoff before the midnight following the previous exchange session. Original disclosure id/codes/issuer/date/fiscal end exact join.',
      'as_of_quality':'原提出書類番号に紐づく抽出値。訂正・異動で当時の値が確定できない原報告は利用せず、会社の次の年次まで補完しない。原XBRLとの全件独立照合は未実施。',
      'eligible_stock_days':int(relevant.sum()),'no_joined_filing_stock_days':int((relevant&f.doc_id.isna()).sum()),
      'correction_mask_stock_days':int((relevant&mask).sum()),
      'stock_days_no_usable_fields_or_duration_excluding_amended':int((relevant&~mask&~usable).sum()),
      'usable_stock_days':int((relevant&usable).sum()),
      'usable_by_year':{str(y):{'checked':int(g.relevant.sum()),'usable':int((g.relevant&g.usable).sum()),
                                   'correction':int((g.relevant&g['mask']).sum())}
                        for y,g in f.assign(relevant=relevant,usable=usable,mask=mask).groupby(f.entry.str[:4])},
    }
    proof=f.loc[relevant,['entry','decision','code','doc_id','submitted','amended_at']].copy()
    proof['usable']=usable[relevant]
    proof['masked_correction']=mask[relevant]
    target=OUT/'input-evidence'/f'{key}-filings.parquet'
    target.parent.mkdir(exist_ok=True)
    with duckdb.connect(config={'threads':2}) as con:
        con.from_df(proof).write_parquet(str(target),compression='zstd')
    coverage['evidence_sha256']=engine.sha(target)
    f.loc[mask,NUM]=np.nan
    if key=='NZ001':
        f.loc[~usable,NUM]=np.nan
    else:
        for key_ in ('prev_cf','prev_assets','prev_sales','prev_investing'):
            f[key_]=np.nan
    return {str(k):g.set_index('code') for k,g in f.groupby('entry')},coverage

def boj(m,mod):
    old=D/'boj-liquidity-source.zip'
    original=mod.extract(old)
    manifest=read(SOURCES/'boj-fetch-index.json')
    assert not manifest['errors']
    path=SOURCES/'boj-2024-2025.zip'
    new=mod.extract(path)
    has_revision=[]
    explicit={}
    publication={}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if name.startswith('stat/'):
                date=pd.to_datetime(name[7:13],format='%y%m%d').strftime('%Y-%m-%d')
                body=archive.read(name).decode('cp932')
                if re.search('訂正|修正',body):has_revision.append(date)
        index=archive.read('boj-2025-new.html').decode('utf8')
        for row in re.findall(r'<tr\b.*?</tr>',index,flags=re.I|re.S):
            found=re.search(r'/jd(2025\d{4})\.xlsx',row)
            if not found:
                continue
            day=pd.to_datetime(found[1],format='%Y%m%d').strftime('%Y-%m-%d')
            header=mod.plain(row.split('</td>',1)[0])
            t=re.search(r'(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日',header)
            if t is None:
                continue
            stamp=f'{int(t[1]):04d}-{int(t[2]):02d}-{int(t[3]):02d}'
            assert stamp>day
            f=load_workbook(io.BytesIO(archive.read('xlsx/jd'+found[1]+'.xlsx')),read_only=True,data_only=True)
            s=f.active
            s.reset_dimensions()
            cells=list(s.values)
            assert any('確' in str(r[7] or '') and '報' in str(r[7] or '') for r in cells[:12] if len(r)>7)
            assert any(f'{int(day[5:7])}月{int(day[8:10])}日' in str(v) for v in cells[3])
            record={}
            for row_cells in cells:
                for label,key in mod.LABELS.items():
                    if label in row_cells:
                        v=row_cells[7]
                        if isinstance(v,(int,float)) and np.isfinite(v):
                            assert key not in record
                            record[key]=v
            if any('訂正' in str(v) for row_cells in cells for v in row_cells):
                has_revision.append(day)
            if len(record)==len(mod.LABELS):
                explicit[day]=record
                publication[day]=stamp
            f.close()
    compare=[]
    for day,value in explicit.items():
        if day in new.index:
            assert all(new.loc[day,k]==v for k,v in value.items()),day
            compare.append(day)
    # XLSX is the first officially published format from the 2025-10-06 release.
    # October 3 observation was published on that date; earlier HTML counterparts take priority.
    new=pd.concat([new[new.index<'2025-10-03'],pd.DataFrame.from_dict({k:v for k,v in explicit.items() if k>='2025-10-03'},orient='index')]).sort_index()
    data=pd.concat([original,new]).sort_index()
    assert data.index.is_unique
    data.loc[data.index.isin(has_revision),['completed','eligible']]=np.nan
    d=pd.DatetimeIndex(data.index)
    months=d.to_period('M')
    months=months.where(d.day>=16,months-1)
    elapsed=(d-(months.start_time+pd.to_timedelta(15,unit='d'))).days
    value=data.completed/data.eligible.where(data.eligible>0)
    point=value.groupby(elapsed).transform(lambda s:s.shift().rolling(12,min_periods=4).median())-value
    # An archived value whose posting cannot be confirmed before the target open must be missing.
    available=set()
    used=[]
    for t in m.sessions:
        obs=str(m.dates[t-2]); decision=str(m.dates[t-1]); entry=str(m.dates[t])
        release=publication.get(obs,decision if obs<'2025-10-03' else '9999-12-31')
        score=point.get(obs,np.nan)
        ok=release<=decision and np.isfinite(score)
        if ok:available.add(obs)
        used.append((entry,obs,release,score if ok else np.nan))
    state=pd.DataFrame({'NZ001':point.where(point.index.isin(available))}).reindex(m.dates).NZ001.to_numpy()
    source=OUT/'input-evidence'/'NZ001-boj-days.csv'
    pd.DataFrame(used,columns=['entry','obs','published_date','score']).to_csv(source,index=False)
    return (m.dates,np.column_stack([state,np.full((len(state),2),np.nan)])),{
      'earlier_archive':engine.sha(old),'2024_2025_archive':engine.sha(path),'overlap_exact':compare,
      'revised_observations_excluded':sorted(set(has_revision)),'observation_days_in_archive':len(new),
      'sessions_with_state':len(available),'missing_sessions':len(m.sessions)-len(available),
      'evidence_sha256':engine.sha(source),
      'format_notice':'https://www.boj.or.jp/statistics/outline/notice_2025/not250904b.htm',
      'release_schedule':'https://www.boj.or.jp/statistics/boj/fm/juq/index.htm',
      'old_archive':'https://www3.boj.or.jp/market/jp/menuold_2024.htm',
      'new_archive':'https://www.boj.or.jp/statistics/boj/fm/juq/d_release/jd/2025/index.htm',
      'revision_policy':'Use archived daily final labeled as such and verify publication schedule; any found explicit later correction without a recoverable original is masked.'}

FIN_KEYS=['Code','DocType','CurPerType','CurFYSt','CurFYEn','CurPerEn','DiscDate','DiscTime','DiscNo','NxtFYSt','NxtFYEn']
FIN_NUM=['Sales','OP','TA','FSales','FOP','NxFSales','NxFOP']
FIN_DATES={'CurFYSt','CurFYEn','CurPerEn','DiscDate','NxtFYSt','NxtFYEn'}

def financial_source():
    paths=dated_files('financials','2020-01-01',END)
    clean=raw('financials',','.join([*FIN_KEYS,*FIN_NUM]),'2020-01-01',END)
    archive=sorted((DATA/'raw'/'financials').glob('*.json.parquet'))
    assert archive
    retain='2026-11-16'
    def j(f):
        return f"json_extract_string(payload_json, '$.{f}')"
    def normalized(f):
        expression=j(f)
        if f in FIN_DATES:expression=f'try_cast({expression} as date)'
        if f in FIN_NUM:expression=f'try_cast({expression} as double)'
        if f=='DiscTime':expression=f"strftime(try_cast(concat('2000-01-01 ',{expression}) as timestamp),'%H:%M:%S')"
        return f'{expression} as "{f}"'
    with duckdb.connect(config={'threads':2}) as con:
        retained=con.execute(f"""
         select distinct {','.join(normalized(f) for f in FIN_KEYS+FIN_NUM)}
         from read_parquet(?,union_by_name=true)
         where _observed_at<? and {j('DiscDate')} between '2020-01-01' and ?
         """,[[str(p) for p in archive],retain,END]).df()
        provenance=con.execute("""
         select filename,count(*) n,max(_observed_at) captures
         from read_parquet(?,union_by_name=true,filename=true)
         where _observed_at<? group by filename
         """,[[str(p) for p in archive],retain]).df()
    assert len(retained)>0
    market=clean.loc[clean.DiscDate.le(pd.Timestamp(END))].copy()
    market['DiscTime']=pd.to_datetime('2000-01-01 '+market.DiscTime.fillna(''),errors='coerce',format='%Y-%m-%d %H:%M:%S').dt.strftime('%H:%M:%S')
    label=['Code','DiscNo']
    dup=retained.duplicated(label,keep=False)
    keys=retained.loc[~dup & retained.DiscNo.notna() & retained.DiscTime.notna(),FIN_KEYS+FIN_NUM].copy()
    keys['verified']=True
    matched=market.merge(keys,how='left',on=FIN_KEYS+FIN_NUM,validate='many_to_one')
    verified=matched.verified.eq(True)
    notes={
      'canonical_inputs':{p.name:engine.sha(p) for p in paths},
      'archived_before_2026-11-16':{Path(r.filename).name:{'sha256':engine.sha(r.filename),'observed':r.captures} for r in provenance.itertuples()},
      'raw_projected_rows':len(retained),'ambiguous_projected_rows':int(dup.sum()),'clean_rows':len(matched),
      'verified_clean_rows':int(verified.sum()),'masked_clean_rows':int((~verified).sum()),
      'verification':'同じ開示番号の原行について、2026-11-16の上書き仕様変更より前のローカル生データと日付・時刻・主要数値が一致し、競合する版がない場合のみ使用。別開示番号の訂正記録は残るため、凍結ルールどおり初回の開示を選ぶ。後の版を初回の代わりにしない。',
      'reference':'https://jpx-jquants.com/ja/spec/fin-summary',
      'capture_date_scope':'保存元は公表日時を持つJ-Quants開示レコード。全件のTDnet原本を別途照合していない。'
    }
    return matched,notes

def nh(m):
    from forecast_capacity import prepare,signals
    import forecast_capacity as mod
    f,notes=financial_source()
    def prepare_using(frame,log_name):
        mod.read=lambda kind,columns:frame[columns.split(',')].copy()
        mod.save=lambda p,v:engine.save(OUT/'input-evidence'/log_name,v)
        return prepare(m)
    prior=prepare_using(f,'NH001-unmasked-event-counts.json')
    guarded=f.copy()
    guarded.loc[~guarded.verified.eq(True),FIN_NUM]=np.nan
    model=prepare_using(guarded,'NH001-verified-event-counts.json')
    local=f.loc[f.DocType.str.contains('FinancialStatements_Consolidated_JP',na=False)&f.CurPerType.isin(['2Q','FY'])].sort_values(['DiscDate','DiscTime','DiscNo'])
    grouped=local.groupby(['Code','CurFYSt','CurPerType'],dropna=False)
    notes['first_document_count']=int(grouped.ngroups)
    notes['first_document_masked']=int((~local.drop_duplicates(['Code','CurFYSt','CurPerType']).verified.eq(True)).sum())
    notes['later_statement_versions']=int((grouped.size()-1).sum())
    count=[]
    for t in m.sessions:
        d=engine.Day(m,t,m.sectors)
        original=signals(d,prior)['NH001']>0
        checked=signals(d,model)['NH001']>0
        count.append((d.entry,int(original.sum()),int(checked.sum()),int((original&~checked).sum())))
    csv=OUT/'input-evidence'/'NH001-daily-data-impact.csv'
    pd.DataFrame(count,columns=['entry','base_positive','verified_positive','lost_positive']).to_csv(csv,index=False)
    notes['heldout_positive_stock_days_removed']=sum(x[3] for x in count)
    notes['days_with_any_positive_removed']=sum(x[3]>0 for x in count)
    notes['evidence_sha256']=engine.sha(csv)
    return lambda day:signals(day,model)['NH001'],notes

def build_signal(key,m):
    (OUT/'input-evidence').mkdir(exist_ok=True)
    if key=='NH001':
        return nh(m)
    table,coverage=queria_panel(m,key)
    if key=='QC4':
        import queria_cashflow
        return lambda day:queria_cashflow.signals(day,(table,m.dates))['QC4'],coverage
    import reserve_compliance
    (dates,state),stats=boj(m,reserve_compliance)
    return lambda day:reserve_compliance.signals(day,(dates,state,table))['NZ001'],{'queria':coverage,'boj':stats}
