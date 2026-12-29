"""Use the original two Queria files to independently replay document choice and amendments for actual orders."""
import json
import duckdb
import pandas as pd
from annual import PREVIOUS,SNAP,PIT
from engine import OUT,save,sha,now
def run():
    d=duckdb.connect(config={'threads':2})
    d.read_parquet(str(SNAP/'documents.parquet')).create_view('docs')
    d.read_parquet(str(SNAP/'business_results.parquet')).create_view('facts')
    d.read_parquet(str(OUT/'queria-order-filings.parquet')).create_view('orders')
    d.read_parquet(str(PIT)).create_view('all_eligible')
    d.execute("""create temp table original as select distinct doc_id,sec_code,edinet_code,submit_datetime,period_end from docs
        where doc_type_code='120' and sec_code is not null and period_end is not null and submit_datetime<'2024-01-01'""")
    d.execute("""create temp table events as select distinct doc_id,parent_doc_id,submit_datetime from docs
        where doc_type_code='130' and parent_doc_id is not null and submit_datetime<'2024-01-01'""")
    d.execute("""create temp table corrected as with recursive chain(root,node,submitted) as (
        select e.parent_doc_id,e.doc_id,e.submit_datetime from events e join original o on e.parent_doc_id=o.doc_id
        union all select c.root,e.doc_id,e.submit_datetime from chain c join events e on e.parent_doc_id=c.node and e.submit_datetime>=c.submitted
    ) select root,min(submitted) as first_time from chain group by root""")
    d.execute("""create temp table targets as select distinct day,code,doc,issuer,submitted,cutoff,period_end from orders""")
    d.execute("""create temp table most_recent as select t.day,t.code,o.doc_id,o.submit_datetime,o.edinet_code,o.period_end
        from targets t left join original o on o.sec_code=t.code and o.submit_datetime<t.cutoff
        qualify row_number() over(partition by t.day,t.code order by o.period_end desc nulls last,o.submit_datetime desc nulls last,o.doc_id desc nulls last)=1""")
    n,wrong,after,cf,unique=d.execute("""select count(*),
        count(*) filter(where t.doc is distinct from m.doc_id or t.issuer is distinct from m.edinet_code or t.submitted is distinct from m.submit_datetime or t.period_end is distinct from m.period_end),
        count(*) filter(where a.first_time<t.cutoff),count(*) filter(where b.operating_cash_flow is null or b.filing_submitted_at>=t.cutoff),count(distinct t.doc)
        from targets t join most_recent m using(day,code) left join corrected a on t.doc=a.root
        left join facts b on t.doc=b.doc_id and t.issuer=b.edinet_code and t.code=b.filing_sec_code and t.submitted=b.filing_submitted_at
        and t.period_end=b.period_end and b.filing_type='120' and b.year_offset=0""").fetchall()[0]
    assert n==d.execute('select count(*) from targets').fetchall()[0][0] and (wrong,after,cf)==(0,0,0)
    months=d.execute("""with days as (select min(entry) as entry from all_eligible group by substr(entry,1,7))
        select substr(j.entry,1,4) as yr,count(*) n,count(*) filter(where j.cf_available and not j.correction_mask) good
        from all_eligible j join days using(entry) group by 1 order by 1""").fetchall()
    prior=pd.read_csv(PREVIOUS/'queria-data/annual_coverage.csv').query("universe=='eligible'").set_index('year')
    for year,total,got in months:
        assert (int(prior.at[int(year),'target']),int(prior.at[int(year),'usable']))==(total,got)
    save(OUT/'filed-source-review.json',dict(status='passed',asof=now().isoformat(),unique_security_days=n,unique_actual_filings=unique,latest_valid_filing_mismatches=wrong,
        used_after_unresolved_correction=after,missing_annual_cf_at_decision=cf,eligible_monthstart_counts=[dict(year=y,universe=n,usable=g,pct=100*g/n) for y,n,g in months],
        order_crosswalk_sha=sha(OUT/'queria-order-filings.parquet'),snapshot_manifest_sha=sha(SNAP/'manifest.json')))
    print(n,unique,wrong,after,cf,months,flush=True);d.close()
if __name__=='__main__':run()
