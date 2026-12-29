from bisect import bisect_right
from collections import Counter
from datetime import date
from pathlib import Path
import gzip
import json
import re
import sys
from zipfile import ZipFile

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
IN = Path(__file__).resolve().parent / 'inputs'
REPORTS = ROOT / 'paper_runtime'
DATA = ROOT.parent / 'japan-swing-trading' / 'data' / 'clean'
MARKETS = ('0111', '0112', '0113', '0101', '0102', '0104', '0106', '0107')
db = duckdb.connect(config={'threads': 3})


def panel(name, dates=None):
    paths = sorted((DATA / name).glob('*.parquet'))
    if dates is not None:
        months = {str(d)[:7] for d in dates}
        paths = [p for p in paths if p.stem in months]
    return db.read_parquet([str(x) for x in paths], union_by_name=True)


def calendar(first='2016-11-01', last='2026-11-20'):
    return panel('calendar').filter(f"HolDiv IN ('1','2') AND Date BETWEEN '{first}' AND '{last}'").project('Date::VARCHAR AS day').distinct().order('day').df().day.tolist()


def next_session(day, days):
    i = bisect_right(days, day)
    return days[i] if i < len(days) else None


def four_to_five(code):
    if isinstance(code, str) and re.fullmatch(r'[0-9A-Z]{4}', code):
        return code + '0'
    return None


def graph():
    edges = json.loads((IN / 'relationships.json').read_bytes())
    dates = calendar()
    counts = Counter()
    events = []
    for edge in edges:
        a = four_to_five(edge.get('source', {}).get('code'))
        b = four_to_five(edge.get('target', {}).get('code'))
        published = edge.get('document', {}).get('published')
        if not a or not b or a == b:
            counts['missing or same ticker'] += 1
            continue
        if not isinstance(published, str) or not re.fullmatch(r'20\d\d-\d\d-\d\d', published):
            counts['missing publication day'] += 1
            continue
        if not '2022-01-01' <= published <= '2025-12-31':
            counts['outside study window'] += 1
            continue
        after = next_session(published, dates)
        events.append((edge['id'], a, b, published, after, edge['relation_type'], edge['document'].get('origin'), edge['document'].get('url')))
    f = pd.DataFrame(events, columns=['id','a','b','published','next','kind','origin','url'])
    print('losses', counts, 'rows', len(f), 'pairs',len(f[['a','b']].drop_duplicates()), 'dates',f['published'].nunique())
    print('kinds', f.kind.value_counts().to_dict()); print('origins',f.origin.value_counts().to_dict())
    print('rows and distinct dates by year',f.groupby(f.published.str[:4]).agg(edges=('id','size'),dates=('published','nunique')).to_dict('index'))
    db.register('events',f)
    m = panel('master',f['next']).project('Date,Code,CoName,Mkt,S33')
    b = panel('prices',f['next']).project('Date,Code,O,C,Va,Vo')
    db.register('j_master',m); db.register('j_bars',b)
    joined = db.sql('''select e.*, a.CoName a_name, b.CoName b_name, a.S33 a_sector, b.S33 b_sector,
          a.Mkt a_market, b.Mkt b_market, x.C/x.O-1 a_oc, y.C/y.O-1 b_oc
        from events e
        left join j_master a on e.a=a.Code and e.next::date=a.Date
        left join j_master b on e.b=b.Code and e.next::date=b.Date
        left join j_bars x on e.a=x.Code and e.next::date=x.Date and x.O>0 and x.C>0
        left join j_bars y on e.b=y.Code and e.next::date=y.Date and y.O>0 and y.C>0
        order by published,a,b,id''').df()
    assert len(joined)==len(f)
    ordinary = joined[joined.a_market.isin(MARKETS)&joined.b_market.isin(MARKETS)].copy()
    usable = ordinary.dropna(subset=['a_oc','b_oc']).copy()
    same=usable.a_sector.eq(usable.b_sector)
    print('ordinary pair rows',len(ordinary),'with both prices',len(usable),'cross-sector',int((~same).sum()),'cross-sector distinct dates',usable.loc[~same,'published'].nunique())
    print(usable[(usable.a.isin(['21210','36350','94700','72030']))&(~same)][['a','b','published','next','kind','a_name','b_name','url']].head(9).to_string(index=False))
    print(usable.loc[~same,['a','b','published','next','kind','a_name','b_name','url']].head(9).to_string(index=False))


def benefits():
    dates = pd.read_csv(REPORTS/'japan-calendar-events-20261122/dividend-stock-events.csv',dtype={'code':str})
    unknown = dates[dates.benefit.eq('unknown')]
    m = json.loads((IN/'yutai-master.json').read_bytes())
    n = json.loads((IN/'yutai-notices.json').read_bytes())
    print('exact schema stock',m['stocks'][0]); print('study unknown rows',len(unknown),'issuers',unknown.code.nunique()); print('snapshot version',m.get('version'))
    for key,rows in n.items():
        days=[x['date'] for x in rows if x.get('date')]
        print(key,len(rows),min(days,default=None), max(days,default=None))
    notes=pd.DataFrame(n['yutaiChanges'])
    notes['code5']=notes.code.map(four_to_five)
    print('matching codes',len(set(notes.code5)&set(unknown.code)),'published no later than target dates',len(unknown.merge(notes,left_on='code',right_on='code5').query('date <= record_date')))
    print('unknown codes',unknown.groupby(['code','issuer']).size().sort_values(ascending=False).head(24).to_dict())


def large_holdings():
    base = ROOT.parent/'japan-swing-trading'/'reports'
    seen = {}
    raw_days = set()
    for raw in sorted(base.glob('edinet-benchmark-*/edinet-data/raw/lists/*.json.gz')):
        payload=json.loads(gzip.decompress(raw.read_bytes()))
        if 'payload' in payload: payload=payload['payload']
        if 'response' in payload: payload=payload['response']
        data=payload.get('results',[])
        md=payload.get('metadata',{})
        day=(md.get('parameter') or {}).get('date')
        if day: raw_days.add(day)
        for row in data:
            if row.get('docID') and row.get('ordinanceCode')=='060':
                seen[row['docID']]=row
    result=pd.DataFrame(seen.values())
    print('raw list dates',len(raw_days),min(raw_days,default=None), max(raw_days,default=None),'holding rows',len(result))
    if not len(result): return
    print(result.groupby(['docTypeCode',result.submitDateTime.str[:4]],dropna=False).size().to_string())
    print('codes',result[['secCode','edinetCode','subjectEdinetCode','issuerEdinetCode','parentDocID']].notna().sum().to_dict())
    show=result.dropna(subset=['issuerEdinetCode']).sort_values('submitDateTime',ascending=False).drop_duplicates('issuerEdinetCode').head(12)
    print(show[['docID','issuerEdinetCode','submitDateTime','docTypeCode','docDescription','parentDocID']].to_string(index=False))


def nikkei():
    anchor=pd.read_csv(IN/'nikkei-current.csv',dtype={'code':str})
    print('snapshot',len(anchor),anchor.code.nunique(),anchor.as_of_date.unique().tolist())
    current=set(anchor.code)
    reference=[('2022-04-04','8303','8591'),('2022-09-29','8355','6594'),('2022-10-03','3103','6273'),('2022-10-03','6703','7741'),('2022-10-04','1333','5831'),('2023-04-03','5703','6723'),('2023-04-03','5707','9201'),('2023-10-02','7003','6920'),('2023-10-02','8628','9843'),('2023-10-02','3101','4661'),('2024-04-01','5232','6146'),('2024-04-01','5541','6526'),('2024-04-01','5202','4385'),('2024-10-01','3863','4307'),('2024-10-01','4631','7453'),('2024-10-01','2531','3092'),('2025-04-01','9301','6532'),('2025-07-04','9613','6963'),('2025-10-01','7762','3697'),('2025-11-05','6594','4062')]
    days=calendar('2022-01-01','2026-11-20')
    panel_dates=sorted({x[0] for x in reference}|{days[days.index(x[0])-1] for x in reference})
    m=panel('master',panel_dates).project('Date::varchar AS day, Code, CoName').df()
    bars=panel('prices',panel_dates).project('Date::varchar AS day, Code, O,C,Va,Vo').df()
    m=m[m.day.isin(panel_dates)].set_index(['day','Code'])
    bars=bars[bars.day.isin(panel_dates)].set_index(['day','Code'])
    print('removal members now',sum(rem in current for _,rem,add in reference),'additions members now',sum(add in current for _,rem,add in reference))
    for d in ['2022-10-03','2023-10-02','2025-11-05']:
        before=days[days.index(d)-1]; mult=[]
        for event,rem,add in reference:
            if event!=d: continue
            rows=[]
            for code in (rem,add):
                key=(d,code+'0'); prev=(before,code+'0');
                rows.append((code,code in current, m.index.isin([prev]).any(),m.index.isin([key]).any(),float(bars.loc[key,'Va']) if key in bars.index else None))
            print('event',d,before,rows)
    s=pd.read_csv(IN/'nikkei-toyota-stooq.csv').query("date >= '2022-01-01' and date <= '2025-12-31'")
    v=panel('prices',s.date).filter("Code='72030'").project('Date::varchar as date,C,O,Vo,AdjFactor').df()
    v=s.merge(v,on='date',validate='one_to_one').sort_values('date')
    raw=v.close/v.C
    d=v.close.pct_change().sub(v.C.pct_change()).abs().dropna()*10000
    print('stooq toyota dates',len(v),'raw ratio from-to',raw.min(),raw.max(),'return diff bp median p95 max',d.median(),d.quantile(.95),d.max(),'differences > 10bp',sum(d>10),'market volume exact',sum(v.volume.eq(v.Vo)))
    worst=v.loc[d.nlargest(5).index,['date','C','close','AdjFactor']].copy(); worst['return_diff_bp']=d.loc[worst.index]
    print(worst.to_string(index=False))
    actions=pd.read_csv(REPORTS/'japan-calendar-events-20261122/dividend-stock-events.csv',dtype={'code':str})
    print('dates with >10bp matching known dividends', sorted(set(v.loc[d[d>10].index,'date']) & set(actions[actions.code.eq('72030')].ex_date)))


def read_factor(key):
    with ZipFile(IN/f'{key}.zip') as z:
        return pd.read_csv(z.open(z.namelist()[0]))


def jkp():
    import numpy as np
    for f in IN.glob('*.zip'):
        if f.stem.split('-')[-1] not in ('daily','monthly'): continue
        x=read_factor(f.stem)
        print('factor rows', f.stem,len(x), x.date.min(),x.date.max(),x.name.nunique())
        if 'n_stocks_min' in x:
            x=x[x.date.between('2022-01-01','2025-12-31')]
            legs=pd.to_numeric(x['n_stocks_min'],errors='coerce')
            print('study count',len(x),'median stock count min leg',legs.median(),'minimum',legs.min())
    days=calendar('2021-12-01','2026-11-20')
    tp=panel('indices',days).filter("Code='0000'").project('Date::varchar AS date, O, C').df().sort_values('date')
    tp['c_to_c']=tp.C.pct_change()
    tp['intraday']=tp.C/tp.O-1
    fx=pd.read_csv(REPORTS/'fx-source-audit-20261119/usd_jpy.csv').rename(columns={'Date':'date'}).sort_values('date')
    tp=tp.merge(fx,how='left',on='date',validate='one_to_one')
    tp['c_to_c_usd']=(tp.C/tp.USDJPY).pct_change(fill_method=None)
    m=read_factor('mkt-daily')[['date','ret']].rename(columns={'ret':'mkt'})
    u=tp.merge(m,on='date',validate='one_to_one')
    for first,last in [('2022-01-01','2023-12-31'),('2024-01-01','2025-12-31')]:
        z=u[u.date.between(first,last)].copy()
        print('period',first,last,'n',len(z),'nFX',z.c_to_c_usd.notna().sum(),'corr',z[['mkt','intraday','c_to_c','c_to_c_usd']].corr().mkt.to_dict())
        print('calendar missing from JKP',len(set(tp[tp.date.between(first,last)].date)-set(z.date)))
    themes=read_factor('all_themes-daily').pivot(index='date',columns='name',values='ret').reset_index()
    selected=['value','momentum','short_term_reversal','low_risk']
    daily=pd.read_csv(REPORTS/'preopen-registered39-full703-20261122/daily.csv').rename(columns={'day':'date'})
    a=daily.merge(tp[['date','intraday']],on='date',validate='one_to_one').merge(themes[['date',*selected]],on='date',validate='one_to_one')
    a=a[a.date.between('2024-01-01','2025-12-31')].dropna(subset=[*selected,'intraday']).copy()
    a['difference']=(a.ai_pnl/a.ai_start_equity-a.simple_pnl/a.simple_start_equity)
    print('existing selector return difference diagnostic n',len(a),'corr',a[[*selected,'intraday','difference']].corr().difference.to_dict())
    for names in ([],['intraday'],['intraday',*selected]):
        cols=np.column_stack([np.ones(len(a)),a[names].to_numpy()])
        y=a.difference.to_numpy(); coef=np.linalg.lstsq(cols,y,rcond=None)[0]
        r2=1-((y-cols@coef)**2).sum()/((y-y.mean())**2).sum()
        print('ex-post OLS',names,'intercept bp/day',coef[0]*1e4,'r2',r2,'coefs',coef[1:].tolist())


def spreads():
    import numpy as np
    from edge_reference import edge
    dates=calendar('2022-11-01','2026-01-07')
    endpoints=['2023-05-31','2023-09-29','2024-12-30','2025-12-30']
    out=[]
    for d in endpoints:
        end=dates.index(d)
        win=dates[end-59:end+1]
        mas=panel('master',win).filter(f"Date='{d}' AND Mkt IN {MARKETS}").project('Code,ScaleCat,S33').df().set_index('Code')
        rhs=panel('prices',win).filter(f"Date between '{win[0]}' and '{d}'").project('Date::varchar as day,Code,O,H,L,C,Vo,Va,AdjFactor').df()
        for name in ['O','H','L','C','Vo','Va','AdjFactor']:
            rhs[name]=pd.to_numeric(rhs[name],errors='coerce')
        rhs=rhs[(rhs.Code.isin(mas.index))&rhs.day.isin(win)].sort_values('day')
        for code,z in rhs.groupby('Code',sort=False):
            if z.day.tolist()!=win or not z.Vo.gt(0).all() or not z.AdjFactor.eq(1).all(): continue
            if not (z[['O','H','L','C']]>0).all().all() or not (z.H>=z.L).all() or not z.C.iloc[-1]>=500 or not z.C.iloc[-1]<=3000: continue
            a=edge(*(z[k].to_numpy() for k in ('O','H','L','C')),sign=True)
            if not np.isfinite(a): continue
            out.append((d,code,mas.loc[code,'ScaleCat'],mas.loc[code,'S33'],z.Va.median(),a*1e4,abs(a)*1e4))
    f=pd.DataFrame(out,columns=['date','code','scale','sector','adv','signed','edge'])
    f['tier']=f.scale.map({'TOPIX Core30':'Top100','TOPIX Large70':'Top100','TOPIX Mid400':'Mid400','TOPIX Small 1':'Small','TOPIX Small 2':'Small'}).fillna('Other')
    z=f.groupby(['date','tier']).agg(n=('code','size'),med=('edge','median'),p90=('edge',lambda x:x.quantile(.9)),negative=('signed',lambda x:x.lt(0).mean()),adv=('adv','median'))
    print(z.to_string())
    p=f[f.date.eq(endpoints[0])].merge(f[f.date.eq(endpoints[1])],on='code',suffixes=('_pre','_post'),validate='one_to_one')
    p=p[p.tier_pre.eq(p.tier_post)].copy();p['edge_diff']=p.edge_post-p.edge_pre
    print('pre post same names own differences',p.groupby('tier_pre').edge_diff.agg(['count','median','mean']).to_string())
    for date,z in f.groupby('date'):
        print(date,'Spearman EDGE vs ADV',z.edge.rank().corr(z.adv.rank()),'n',len(z),'neg share',z.signed.lt(0).mean())


def earnings_event():
    from tse_stage2_reference import Stmt, _pick_signal, compute_all_signals
    cols=['Code','DiscDate','DiscTime','DiscNo','DocType','CurPerType','CurFYEn','EPS','FEPS','DivAnn','FDivAnn']
    j=panel('financials',[f'{y}-{m:02d}-01' for y in range(2022,2026) for m in range(1,13)]).project(','.join(cols)).df()
    for name in ['EPS','FEPS','DivAnn','FDivAnn']:
        j[name]=pd.to_numeric(j[name],errors='coerce')
    j=j.dropna(subset=['DiscDate','DiscNo','Code']).sort_values(['Code','DiscDate','DiscTime','DiscNo'],na_position='first')
    j=j.drop_duplicates(cols).reset_index(drop=True)
    def val(v): return None if pd.isna(v) else v
    groups={}; date_idx={}
    for code,rows in j.groupby('Code',sort=False):
        g=[]
        for idx,x in zip(rows.index,rows.itertuples(index=False)):
            g.append(Stmt(idx,code,str(x.DiscDate.date()),val(x.DiscTime),val(x.CurPerType),str(val(x.CurFYEn)),val(x.EPS),val(x.FEPS),val(x.DivAnn),val(x.FDivAnn)))
        groups[code]=g
    eps,dps,date_idx=compute_all_signals(groups)
    scope=j[j.DiscDate.dt.strftime('%Y-%m').isin(['2024-11','2025-05']) & j.DiscTime.str.fullmatch(r'\d{2}:\d{2}:\d{2}',na=False)]
    scope=scope[scope.DocType.str.contains('FinancialStatements_Consolidated|EarnForecastRevision|DividendForecastRevision',na=False)]
    count=Counter(); examples=[]
    for i,r in zip(scope.index,scope.itertuples(index=False)):
        codes=date_idx[(r.Code,str(r.DiscDate.date()))]
        typ='dividend' if 'DividendForecastRevision' in r.DocType else 'earnings'
        picked,selected=_pick_signal(codes,typ,eps,dps)
        if picked is None: continue
        true,ref=_pick_signal([i],typ,eps,dps)
        count['matched']+=1
        if picked==i: continue
        count['different document']+=1
        future_time=j.at[picked,'DiscTime']
        if pd.isna(future_time) or future_time<=r.DiscTime:
            count['same or earlier time']+=1
            continue
        count['strictly later']+=1
        if ref and ref.direction!=selected.direction:
            count['different direction from same DocNo']+=1
        if ref is None:
            count['substituted for no value']+=1
        examples.append((r.Code,str(r.DiscDate.date()),r.DiscNo,r.DiscTime,r.DocType,j.at[picked,'DiscNo'],future_time,j.at[picked,'DocType'],None if ref is None else (ref.metric,ref.direction,ref.surprise_pct),(selected.metric,selected.direction,selected.surprise_pct)))
    print('facts',len(j),'scope events',len(scope),'counts',count)
    print('sample clock pairs',*examples[:20],sep='\n')



def jsf():
    import numpy as np
    s=(IN/'jsf-notices.html').read_text(encoding='utf-8')
    official={f'https://www.taisyaku.jp{x}' for x in re.findall(r'"url"\s*:\s*"(/media/20[^"\s]+\.pdf)"',s)}
    x=json.loads((IN/'taisyaku-news.json').read_bytes())
    keyed={r['url']:r for r in x}
    first,last=min(r['date'] for r in x),max(r['date'] for r in x)
    range_urls={u for u in official if first.replace('-','') <= u.rsplit('/',1)[-1][:8] <= last.replace('-','')}
    print('official full archive',len(official),'github range',first,last,'range official',len(range_urls),
          'overlap unique',len(range_urls & keyed.keys()),'not found in GitHub',len(range_urls-keyed.keys()))
    samples=[
        ('2022-05-30','2022-05-31','1419','stop removal'),
        ('2023-08-23','2023-08-24','1434','stop'),
        ('2023-08-23','2023-08-24','2840','stop ETF'),
        ('2023-08-23','2023-08-24','3041','stop'),
        ('2023-08-23','2023-08-24','5244','stop'),
        ('2023-08-23','2023-08-24','2305','warning'),
        ('2023-12-04','2023-12-05','6537','stop'),
        ('2024-04-30','2024-05-01','181A','stop partial removal'),
        ('2024-04-30','2024-05-01','182A','stop partial removal'),
        ('2024-04-30','2024-05-01','183A','stop partial removal'),
        ('2026-11-20','2026-11-24','3179','stop partial removal'),
    ]
    days=calendar('2022-04-01','2026-11-25')
    for notify,effective,short,action in samples:
        code=four_to_five(short)
        prior=days[days.index(notify)-1]
        after2=next_session(effective,days)
        scope=[prior,notify,effective]+([after2] if after2 else [])
        a=panel('margin_alert',scope).filter(f"Code='{code}' AND AppDate BETWEEN '{prior}' AND '{effective}'")
        alerts=[]
        for app,pub,reason,vol in a.project('AppDate,PubDate,PubReason,ShrtStdOut').order('AppDate,PubDate').fetchall():
            reason=reason or ''
            flags=[k for k in ['RestrictedByJSF','PrecautionByJSF','Restricted','DailyPublication'] if f"'{k}': '1'" in reason]
            alerts.append((str(app),str(pub),flags,vol))
        p=panel('prices',scope).filter(f"Code='{code}' AND Date BETWEEN '{notify}' AND '{effective}'").project('Date,O,C').order('Date').fetchall()
        print(notify,effective,short,action,alerts, [(str(d),o,c) for d,o,c in p])
    print('GitHub 3179',[(r['date'],r['summary']) for r in x if r['date']=='2026-11-20' and r['url'].endswith('seigenkaizyo.pdf')])


def margin_transition():
    dates=calendar('2026-07-01','2026-11-22')
    p=panel('margin',dates).filter("Date BETWEEN '2026-07-01' AND '2026-11-20'").project(
          'Date::varchar as d, PubDate::varchar as pub,Code,IssType,LongVal,ShrtVal,LongVol,ShrtVol').df()
    p['period']=p.d.ge('2026-09-25').map({True:'daily',False:'weekly'})
    for k, x in p.groupby('period'):
        print('period',k,len(x),'dates',x.d.nunique(),'firstlast',x.d.min(),x.d.max(),
              'PubDate null',x.pub.isna().sum(),'pubDate present dates',x.pub.nunique(),
              'both value non-null',(x.LongVal.notna()&x.ShrtVal.notna()).sum())
        print('distinct codes by date',x.groupby('d').Code.nunique().describe().to_dict())
    a=p.loc[p.period.eq('daily')].copy()
    ds={d:i for i,d in enumerate(dates)}
    a['expected_pub']=a.d.map(lambda d: next_session(d,dates))
    a['different']=a.expected_pub.ne(a.pub) & a.expected_pub.notna()
    print('public dates not next schedule',a.loc[a.different].groupby(['d','expected_pub','pub'],dropna=False).size().to_dict())
    print('date pub 4 records',a[['d','pub']].drop_duplicates().sort_values('d').head(10).to_dict('records'))
    print('duplicate application code dates',p.duplicated(['d','Code']).sum())
    a=a[a.pub.notna()].sort_values(['Code','d'])
    a['borrow_delta']=a.groupby('Code').ShrtVol.diff()
    a['next_trade']=a.pub.map(lambda x:next_session(x,dates))
    print('valid decision days',a.next_trade.nunique(),'available Code/d pairs',a[['Code','next_trade']].drop_duplicates().shape[0])
    first=a[a.pub.eq(a.pub.min())].sort_values('Code')
    print('first official sample',first[first.Code.eq('86970')].to_dict('records'))


if __name__=='__main__':
    refs={'graph':graph,'benefits':benefits,'large_holdings':large_holdings,'nikkei':nikkei,'jkp':jkp,'spreads':spreads,'earnings_event':earnings_event,'jsf':jsf,'margin_transition':margin_transition}
    refs[sys.argv[1]]()
