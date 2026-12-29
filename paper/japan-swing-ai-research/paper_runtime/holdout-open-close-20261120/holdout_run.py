"""One fixed held-out run for the six requested buy-only candidates."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay import OUT, R, STUDIES, CAPITAL, engine, read, long_replay
from holdout_market import HeldoutMarket, START, END, SOURCES

FREEZE=OUT/'holdout-protocol.json'
OOS=OUT/'holdout'

def freeze():
    candidates={}
    for key,(study,batch,module) in STUDIES.items():
        spec=read(study/batch/'freeze.json')
        candidates[key]={'rule':spec['rules'][key],'slots':spec['slots']['long'],
            'prior_freeze':str((study/batch/'freeze.json').relative_to(R)), 'verified_source_code_sha256':spec['code'],
            'prior_orders_sha256':engine.sha(study/batch/(key+'-long')/'orders.csv.gz')}
    office=R.parent/'paper_runtime/open-close-exploration-20261119'
    for idea in read(office/'plan.json')['ideas']:
        if idea['id'] in ('OC-23','OC-18'):
            candidates[idea['id']]={**idea,'slots':5,'source_rule_sha256':engine.sha(office/'run.py'),
              'eligibility':'Original OP/CL and adjustment continuity, daily cash-stock universe, November prior sector panel, median 20d turnover >=100m, raw prior lot <=500000 including original 5bp eligibility calculation. No additional 60-day eligibility gate for OC-23. OC-18 still requires beta 60 returns as encoded.',
              'adapter':'Keep rank by 20d value descending / code ascending. Scan below rank 10 only if necessary to find 5 one-lot-affordable names. 2m budget + limit-price reservation as for other candidates. 0bp; old 5m uses 10bp.',
              'qualification':'On the 2022–2023 200万円 adapter, at least one round trip and zero capital/closing exceptions. No P&L selection gate for running held-out comparison.'}
    if not FREEZE.exists():
        engine.save(FREEZE,{'frozen_at_jst':engine.now().isoformat(),'execution_order':['MC04','QC4','NZ001','NH001','OC-23','OC-18'],
          'period':[START,END],'warmup':'Observations preceding evaluation may initialize frozen rolling signals. No tuning or selection uses the outcome period.',
          'unused_period_basis':'Availability search of exact candidates and related versions in home registries, source scripts, work archive, reports and ledgers. Registered forms, 500m OC forms and QC4 reinvestment stop on 2023-12-29. The 2024-2026 H206/R076 workplace paper experiment is a different strategy. Global independent external experiments cannot be excluded.',
          'candidates':candidates, 'principal_yen':CAPITAL,'roundtrip_bp':0,'lot':100,
          'budget':'min(2000000, previous NAV); equally reserved per archived slot; 100 shares rounded down using previous raw close + ordinary upper daily price limit. Unaffordable names passed in rank order. Once sent no resizing, substitution or backfill.',
          'execution':'TSE market-on-open/market-on-close at raw day O/C for normal auctions, full planned quantity, no slippage, fees or partial fills. Frozen original one-price upper limit entry skipped; one-price lower limit exit marked at the published close with unrealized status and disqualifies. A day quote cannot establish auction allocations, intra-session halts, or stop executions. Missing closing quote after a model entry is marked at entry with unknown P&L and disqualifies. Unknown flat-bar limit flags stay unfilled/unconfirmed and disqualify. No fills on absent open or old-model corporate action/listing exception.',
          'benchmark':'200万円 cash (0% before interest) with the same session timeline.',
          'evaluation':'Initial two-year primary gate unchanged for paper-observation consideration: both calendar years positive, >=100 filled days, >=250 round trips, max DD >=-15%, no unresolved auction/capital exceptions. Report the exact share of missing input; insufficient verified PIT evidence remains on hold. No inference of realized broker fills from day bars.',
          'concentration':'Aggregate monthly and security P&L, largest absolute month/security as share of total absolute grouped P&L; also report each best and worst in yen.',
          'data_gate':'Unavailable or ambiguous first public financial/statistical records masked, never zero construct substitute fundamentals. Eligibility follows existing yearly November list and same continuous listing. All public timestamps must satisfy the respective frozen cutoff.'})
    return read(FREEZE)

def statistics(d,o):
    curve=np.r_[CAPITAL,d.nav]
    fills=o[o.filled>0].copy()
    def aggregate(group):
        p=group.groupby('key').pnl.sum().sort_values()
        total=p.abs().sum()
        if len(p)==0:
            return {'largest_abs_key':None,'largest_abs_share_pct':None,'best':None,'worst':None}
        a=p.abs().idxmax()
        return {'largest_abs_key':str(a),'largest_abs_yen':float(p[a]),
                'largest_abs_share_pct':100*abs(float(p[a]))/float(total) if total else None,
                'best':[str(p.index[-1]),float(p.iloc[-1])],'worst':[str(p.index[0]),float(p.iloc[0])]}
    ys={str(y):{'pct':100*(g.nav.iat[-1]/g.start.iat[0]-1),'yen':int(round(g.pnl.sum())),
                'sessions':len(g), 'days':int((g.buy>0).sum())} for y,g in d.groupby(d.day.str[:4])}
    return {
        'period':[d.day.iat[0],d.day.iat[-1]],'sessions':len(d),'annual':ys,
        'total_pct':100*(curve[-1]/CAPITAL-1),'total_yen':int(round(d.pnl.sum())),
        'max_dd_pct':100*np.min(curve/np.maximum.accumulate(curve)-1),
        'days':int((d.buy>0).sum()),'mean_names':float(d.buy.mean()),'fills':int(d.buy.sum()),
        'mean_names_active':float(d.loc[d.buy>0,'buy'].mean()) if (d.buy>0).any() else 0.,
        'util_pct':100*float(d.utilization.mean()),'under_lot':int(d.under_lot.sum()),
        'full_days':int((d.buy==5).sum()),'names':int(fills.code.nunique()),
        'locks':int(d.locks.sum()),'bounds':int(d.bounds.sum()),
        'by_security':aggregate(fills.assign(key=fills.code)),'by_month':aggregate(d.assign(key=d.day.str[:7])),
        'note':'日次の平均銘柄数と稼働率には無取引日を含む。損益集中率はグループ別損益の絶対額合計が分母。',
    }

def write_detail(folder,d,o,summary):
    o.loc[o.filled>0].groupby('code').pnl.agg(['sum','count']).sort_values('sum').to_csv(folder/'security-pnl.csv')
    d.groupby(d.day.str[:7]).agg(pnl=('pnl','sum'),filled=('buy','sum'),days=('buy',lambda s:(s>0).sum())).to_csv(folder/'monthly-pnl.csv')
    flags=o[o['execution_note'].ne('')] if 'execution_note' in o else o[(o.filled==0)|o.locked_exit|o.bound_exception]
    flags.to_csv(folder/'execution-exceptions.csv',index=False)
    summary['exception_counts']={k:int(v) for k,v in flags.execution_note.value_counts().items()} if 'execution_note' in flags else {}
    summary['unresolved']=int(flags.execution_note.isin(['locked_exit_mark','missing_close_mark','flat_flags_unknown']).sum()) if 'execution_note' in flags else 0
    engine.save(folder/'summary.json',summary)

def heldout_market():
    m=HeldoutMarket()
    for k in ('panels',):
        setattr(engine,k,lambda market:market.sectors)
    return m

def main(keys):
    protocol=freeze()
    market=heldout_market()
    engine.save(OUT/'holdout-market.json',market.source_info)
    for key in keys:
        spec=protocol['candidates'][key]
        period=protocol['period']
        assert period==[START,END]
        folder=OOS/key
        print('preparing',key,flush=True)
        if key=='MC04':
            mod=importlib.import_module('micro_queue')
            mod.matching.panels=lambda m:m.sectors
            model=mod.matching.Matched(market,mod.H[key][-1])
            signal,oc=model.predict,None
            proof={'micro_queue':engine.sha(Path(mod.__file__)),
                   'matched':engine.sha(R/'hour-2m-20261119/matched.py')}
            assert proof['micro_queue']==spec['verified_source_code_sha256']
        elif key in ('QC4','NZ001','NH001'):
            from holdout_financial import build_signal
            signal,proof=build_signal(key,market)
            oc=None
        else:
            from oc_replay import build_oc
            previous=read(OUT/'oc-adaptation'/key/'summary.json')
            assert previous['days']>0 and previous['locks']==previous['bounds']==previous['unresolved']==0
            oc,proof=build_oc(key,market)
            signal=None
        assert not folder.exists()
        engine.save(OUT/'frozen-inputs'/(key+'.json'),{'time':engine.now().isoformat(),
            'protocol_sha256':engine.sha(FREEZE),'candidate':spec,'source_inputs':proof,
            'market':engine.sha(OUT/'holdout-market.json'),'runner_sha256':engine.sha(Path(__file__)),
            'replay_sha256':engine.sha(OUT/'replay.py'),'market_adapter_sha256':engine.sha(OUT/'holdout_market.py'),
            'signal_adapter_sha256':engine.sha(OUT/'holdout_financial.py') if key in ('QC4','NZ001','NH001') else
            engine.sha(OUT/'oc_replay.py') if key.startswith('OC-') else None})
        d,o=long_replay(market,key,signal,market.sessions,spec['slots'],folder,oc=oc,strict=True)
        s=statistics(d,o);s['candidate']=key
        write_detail(folder,d,o,s)
        print(key,s['total_pct'],s['days'],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['freeze']:
        freeze()
    else:
        main(sys.argv[1:])
