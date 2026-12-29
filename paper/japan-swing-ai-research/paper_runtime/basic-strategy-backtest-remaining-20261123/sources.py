"""Financial snapshots, schedule vintages, and evidence coverage."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd


def finance(db, base, dates, codes):
    db.register("valuation_grid",base[["t","j","code","decision","cap"]])
    result = db.execute("""
        WITH filings AS (
            SELECT Code, DiscDate, DiscTime, DiscNo, CurFYSt, CurFYEn, DocType,
                Sales, OP, NP, coalesce(ShEq,Eq) attributable, Eq, TA, CFO,
                contains(DocType,'_Consolidated_') consolidated
            FROM financials WHERE starts_with(DocType,'FYFinancialStatements_') AND NOT ends_with(DocType,'REIT')
              AND date_diff('day',CurFYSt,CurFYEn) BETWEEN 350 AND 380 AND DiscDate>CurFYEn
        ), vintages AS (
            SELECT g.*, f.* exclude(Code)
            FROM valuation_grid g JOIN filings f ON g.code=f.Code AND f.DiscDate<g.decision
              AND date_diff('day',f.CurFYEn,g.decision) BETWEEN 0 AND 870
            QUALIFY row_number() OVER (PARTITION BY t,j,CurFYEn ORDER BY
                consolidated DESC, DiscDate DESC, DiscTime DESC NULLS LAST, DiscNo DESC)=1
        ), newest AS (
            SELECT *, row_number() OVER (PARTITION BY t,j ORDER BY CurFYEn DESC) r
            FROM vintages
        )
        SELECT g.*, x.DiscDate filing,
            y.DiscDate prior_filing,
            CASE WHEN x.Sales>0 AND y.Sales>0 THEN x.Sales/y.Sales-1 END sales,
            CASE WHEN x.Sales>0 AND y.Sales>0 THEN x.OP/x.Sales-y.OP/y.Sales END margin,
            CASE WHEN y.NP<>0 THEN (x.NP-y.NP)/abs(y.NP) END profit_growth,
            CASE WHEN x.TA>0 THEN (CASE WHEN ends_with(x.DocType,'_JP') THEN x.Eq ELSE x.attributable END)/x.TA END equity,
            CASE WHEN g.cap>0 THEN x.CFO/(g.cap*1e6) END cfo,
            CASE WHEN x.NP<0 THEN 1 WHEN x.NP>=0 THEN 0 ELSE NULL END loss_flag
        FROM valuation_grid g
        LEFT JOIN newest x ON x.t=g.t AND x.j=g.j AND x.r=1 AND date_diff('day',x.CurFYEn,g.decision)<=500
        LEFT JOIN newest y ON y.t=x.t AND y.j=x.j AND y.r=2 AND x.DocType=y.DocType
             AND date_diff('day',y.CurFYEn,x.CurFYSt)=1
        ORDER BY g.t,g.j
    """).df()
    assert not result.duplicated(["t","j"]).any()
    assert (result.filing.dropna()<result.loc[result.filing.notna(),"decision"]).all()
    assert (result.prior_filing.dropna()<result.loc[result.prior_filing.notna(),"decision"]).all()
    fin = {}
    for t, g in result.groupby("t"):
        panel = {}
        for f in ["cap","sales","margin","profit_growth","equity","cfo","loss_flag"]:
            vals = np.full(len(codes),np.nan)
            vals[g.j.to_numpy()] = g[f]
            panel[f] = vals
        fin[int(t)] = panel
    return result,fin


def edinet_coverage(db, root):
    location = root.parent/"japan-swing-trading/reports"
    facts = sorted(location.glob("edinet-benchmark-*/edinet-data/clean/facts/*.parquet"))
    metrics = sorted(location.glob("edinet-benchmark-*/edinet-data/clean/metrics/*.parquet"))
    relative = lambda files:[f.relative_to(root.parent).as_posix() for f in files]
    ans = {"fact_files":len(facts),"metric_files":len(metrics),"inputs":relative(facts+metrics)}
    q = r"""
        SELECT %s AS kind, count(DISTINCT security_code) AS issuers, count(DISTINCT doc_id) AS docs,
               min(substr(submitted_at_jst,1,10)) AS oldest,max(substr(submitted_at_jst,1,10)) AS newest
        FROM read_parquet(?,union_by_name=true)
        WHERE %s GROUP BY 1 ORDER BY 1
    """
    if metrics:
        ans["standardized"] = db.execute(q % ("metric","metric IN ('capex','interest_bearing_debt','pretax_profit','operating_cf','equity_parent','cash_equivalents') AND research_eligible"),[[str(f) for f in metrics]]).df().to_dict("records")
    if facts:
        annual = "date_diff('day',try_cast(period_start AS DATE),try_cast(period_end AS DATE)) BETWEEN 350 AND 380"
        ans["capex_facts"] = db.execute(q % ("CASE WHEN "+annual+" THEN 'annual_period' ELSE 'other_period' END",
            "contains(element,'PurchaseOfPropertyPlantAndEquipment')"),[[str(f) for f in facts]]).df().to_dict("records")
    return ans


def schedule(db, clean, dates, codes, eligible):
    calendar = pd.DatetimeIndex(dates)
    ids = {c:j for j,c in enumerate(codes)}
    schedules = sorted((clean/"earnings_dates").glob("*.parquet"))
    planned = db.execute("""
        SELECT Code,FQName,FYE,PubDate,
          CASE WHEN count(DISTINCT coalesce(SchDate::VARCHAR,''))=1 THEN min(SchDate) END sch,
          count(DISTINCT coalesce(SchDate::VARCHAR,''))>1 ambiguous
        FROM read_parquet(?, union_by_name=true)
        WHERE FQName IN ('1Q','2Q','3Q','FY') AND PubDate IS NOT NULL
        GROUP BY Code,FQName,FYE,PubDate ORDER BY PubDate,Code,FQName,FYE
    """,[[str(f) for f in schedules]]).df()
    actual = db.execute("""
        SELECT Code, CurPerType fq, strftime(CurFYEn,'%m%d') fye, DiscDate,DiscTime
        FROM financials WHERE regexp_matches(DocType,'^(FY|[123]Q)FinancialStatements_')
            AND NOT ends_with(DocType,'REIT') AND DiscDate>=CurPerEn AND CurPerEn IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY Code,CurPerType,CurFYEn,CurPerEn
            ORDER BY DiscDate, DiscTime NULLS FIRST,DiscNo)=1
        ORDER BY DiscDate
    """).df()
    releases, state, by_plan = defaultdict(list), {}, defaultdict(set)
    history, used, next_updates = defaultdict(list), {}, defaultdict(list)
    for q in actual.itertuples(index=False):
        if q.Code in ids:
            releases[(ids[q.Code],q.fq,q.fye)].append((q.DiscDate,q.DiscTime))
    for q in planned.itertuples(index=False):
        if q.Code in ids:
            key=(ids[q.Code],q.FQName,q.FYE)
            a=calendar.searchsorted(q.PubDate,side="right")
            next_updates[a].append((key,q.PubDate,q.sch))
            history[key].append((a,q.sch))
    details, event, exclusions = [], {}, {}
    for a in range(1,len(calendar)-6):
        for key,pub,sch in next_updates[a]:
            if key in state:
                by_plan[state[key][1]].discard(key)
            state[key]=(pub,sch)
            if pd.notna(sch):
                by_plan[sch].add(key)
        if calendar[a].year<2017:
            continue
        target=calendar[a+6]
        picks = set()
        exclusions[a-1]=np.asarray(sorted({k[0] for d in calendar[a:a+7] for k in by_plan[d]}),dtype=int)
        for key in sorted(by_plan[target]):
            j=key[0]
            pub,sch=state[key]
            if j in picks or not eligible[a-1,j] or (calendar[a]-pub).days>180:
                continue
            if (calendar[a]-used.get(key,pd.Timestamp("1900-01-01"))).days<=120:
                continue
            candidates=[(d,clock) for d,clock in releases[key] if abs((d-sch).days)<=60]
            known=[d for d,clock in candidates if d>=sch-pd.Timedelta(days=45) and
                   (d<calendar[a] or (d==calendar[a] and pd.notna(clock) and str(clock)<="08:30:00"))]
            if known:
                continue
            used[key]=calendar[a]
            picks.add(j)
            amended=any(a<at<=a+5 and (pd.isna(pl) or pl!=sch) for at,pl in history[key])
            actual_day=min((d for d,_ in candidates),key=lambda d:abs(d-sch),default=pd.NaT)
            inside=bool(pd.notna(actual_day) and calendar[a]<=actual_day<=calendar[a+5])
            details.append(dict(study="F06",code=codes[j],publication=pub,entry=calendar[a],planned=sch,
                                exit=calendar[a+5],actual=actual_day,amended=amended,
                                actual_day_in_window=inside,source="J-Quants earnings_dates"))
        if picks:
            event[a-1]=np.asarray(sorted(picks),dtype=int)
    info={"schedule_rows":len(planned),"ambiguous_versions":int(planned.ambiguous.sum()),
          "publication_first":str(planned.PubDate.min().date()),"publication_last":str(planned.PubDate.max().date())}
    return event, exclusions, details, schedules, info


def buybacks(root, dates, codes, eligible):
    ref = root/"paper_runtime/issuer-disclosure-20261120-1408/company-source.json"
    audit = root/"paper_runtime/sol-astra-idr26-nz001-20261123/issuer-audit.md"
    source = root/"paper_runtime/sol-astra-idr26-nz001-20261123/official/hosiden-buyback.pdf"
    entries = [(r["date"],"72030",r["source"],r["with_earnings"])
               for r in json.loads(ref.read_text(encoding="utf-8"))["buyback"] if r["kind"]=="new"]
    if source.is_file() and "2019-02-08 15:20" in audit.read_text(encoding="utf-8"):
        entries.append(("2019-02-08","68040","../sol-astra-idr26-nz001-20261123/official/hosiden-buyback.pdf",True))
    ids={c:j for j,c in enumerate(codes)}
    cal=pd.DatetimeIndex(dates)
    out,docs=defaultdict(list),[]
    for day,code,link,earnings in sorted(entries):
        a=cal.searchsorted(day,side="right")
        j=ids[code]
        if a==0 or a+5>=len(dates) or not eligible[a-1,j]:
            continue
        out[a-1].append(j)
        docs.append(dict(study="F04",code=code,publication=day,entry=cal[a],exit=cal[a+5],
                         source=link,with_earnings=earnings))
    return {t:np.array(z,dtype=int) for t,z in out.items()},docs,[ref,audit,source]
