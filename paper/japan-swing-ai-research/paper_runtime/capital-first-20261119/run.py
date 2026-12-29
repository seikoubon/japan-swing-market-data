"""Capital-first O-C allocation screening. All plans depend on t-1 or earlier."""
import hashlib, json, sys, time, warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
CACHE=ROOT/'paper_cloud/historical-overlap'
FLAGS=ROOT/'paper_runtime/candidate-search-t-20261119/flags.npz'
LABELS=ROOT/'paper_runtime/autonomous-sector-20261118/round2/sectors.csv'
PAPER=ROOT/'paper_runtime/paper-2m-h206-r076-20261119'
sys.path.insert(0,str(PAPER))
from core import upper, execute
BAR=np.dtype([('o','<f8'),('c','<f8'),('v','<f8'),('f','<f8'),('ep','<i4'),('r','u1'),('ok','u1')])
EXTRA=np.dtype([('h','<f8'),('l','<f8'),('va','<f8'),('av','<f8',(2,)),('ids','<i4',(2,))])
CAPITAL=2_000_000

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item()),encoding='utf8')
    tmp.replace(path)
def csv(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig',compression='gzip' if str(path).endswith('.gz') else None)

def freeze():
    previous=[ROOT/'paper_runtime/overnight-extended-20261119/research_inventory.json',
              ROOT/'paper_runtime/open-close-hour-zero-20261119/results.csv',
              ROOT/'paper_runtime/short-open-close-hour-20261119/short-results.csv',
              ROOT/'paper_runtime/open-close-exploration-20261119/plan.json']
    oldbuys=pd.read_csv(previous[1]); oldshort=pd.read_csv(previous[2])
    nearby=['H143','H144','H147','H222','H267','H281','S250','S251','S253','S318']
    prior=pd.concat([oldbuys[['id','name','condition']],oldshort[['id','name','condition']]])
    csv(prior[prior.id.isin(nearby)],OUT/'related-prior-ideas.csv')
    protocol=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),period=['2022-01-04','2023-12-29'],
      principal=CAPITAL,roundtrip_bp=0,lot=100,max_names_per_side=5,history_sessions=60,
      families={
        'G01':{'name':'整数注文の期待対数成長','objective':'mean(log(1 + historical_scenario_pnl / 2000000))',
               'difference':'H143の等金額・分散最小化とは異なり、200万円口座の整数注文・現金込みの対数残高を直接最大化。'},
        'D01':{'name':'整数注文の利益と下方損益の釣り合い','objective':'mean(pnl) - 0.5 * sqrt(mean(min(pnl,0)^2))',
               'difference':'H143は全分散、S250は売り束の最悪3日平均。今回は買いを含む全60日の負側二乗平均と利益の差を使い、短期の極端日だけに目的を置かない。'}},
      counting='2系統の新しい資金配分仮説×買い単独/買い売り併用=4案。現金対照2件は件数外。新規の独立した価格シグナル発見とは数えない。既存500万円シグナルの条件違いを新案に数えない。',
      universe='前年11月最終市場日で固定された国内普通株業種リスト、当時の適格フラグ・同一上場区間。前日まで連続60有効日、20日売買代金中央値>=1億円、前日100株<=50万円。現在銘柄一覧で絞らない。',
      selection='各側5固定枠。60日の寄り引け収益を前日終値ベースの予定投資額に適用した仮想円損益で貪欲選択。利益平均が正の方向のみ。各追加段階で枠/上限価格の連続株数に相当するスコア改善順、同値は流動性降順、コード順。100株を予約できなければ順位順の次候補へ。整数株数で目的改善しない候補も次へ。正の改善がなければ現金。',
      sizing='各枠の上限は買い単独40万円、併用20万円。前日未調整終値+通常制限値幅で予約し100株単位切捨て。各側予約総額を買い単独min(200万円,NAV)、併用min(100万円,pair NAV/2,cash NAV/2)以内。全株数は寄り前に固定。当日始値での数量変更や次候補への補充なし。',
      short='買いを先に固定。売りは買いと重ならない株を、買い+既選択売りの60日円損益に追加して同じ目的を改善する順に採用。売建可否・特別空売り料・貸株料・個別価格規制適用・証券会社余力未確認。全て売建可、追加料0円の仮定。',
      cash_control='対照は併用と同一日・同一コード・同一株数の買い注文をそのままコピーして売り枠を現金化。両口座で買いを維持できるよう共通の小さい側予算を使用。',
      execution='寄付/引け。企業行動・上場区間不整合・寄りなし・不利な一本値ストップの新規約定は見送り。約定後の不利な一本値引けは仮想評価として別計数し、有望判定から外す。通常値幅以外の予約例外・枠超過も計数。取引停止時の翌日決済は一次探索では再現しない。',
      metrics='累積収益とDDは200万円に対する日次純資産。平均稼働率は毎日の寄り建玉総額/開始NAVの全490日平均。取引日数は1件以上約定した日。単元不足は各側各日、予約単価100株が固定枠を超えたため実際に走査して除外した銘柄件数。同じ銘柄を同日同側で再計数しない。',
      promising='探索用保留候補:累積>0、両年>0、取引日>=100、約定>=250、DD>=-15%、引けロック仮定0、枠例外0。併用は追加で同一買い現金対照より累積が高くDDが悪化しない。深掘り/採用判断ではない。',
      no_holdout=True,related_prior=nearby,prior_counts={'home_inventory':127,'work_buys':len(oldbuys),'work_shorts':len(oldshort)},
      prior_hashes={str(p.relative_to(ROOT)):sha(p) for p in previous},
      source_urls=['https://www.jpx.co.jp/equities/trading/domestic/06.html','https://www.jpx.co.jp/equities/trading/regulations/02.html'],
      limitation='探索期は過去に繰り返し使用済み。現在取得版の履歴訂正を含む。モデルは過去60日のシナリオ選択であり、過去の注文成績自体を60日学習するものではない。')
    path=OUT/'protocol.json'
    if not path.exists():save(path,protocol)
    else:assert json.loads(path.read_bytes())['families']==protocol['families']

class Market:
    def __init__(self):
        z=np.load(FLAGS,allow_pickle=False)
        cal=z['dates'];self.codes=z['codes'];assert cal[-1]=='2023-12-29'
        meta=json.loads((CACHE/'meta.json').read_bytes())
        assert list(self.codes)==meta['codes'] and list(cal)==[x[0] for x in meta['days'][:len(cal)]]
        start=int(cal.searchsorted('2022-01-04'))-80
        self.dates=cal[start:]
        raw=np.memmap(CACHE/'bars.bin',mode='r',dtype=BAR,shape=(len(cal),len(self.codes)))
        self.b=raw[start:];self.x=np.memmap(CACHE/'execution.bin',mode='r',dtype=EXTRA,shape=raw.shape)[start:]
        self.ul=z['ul'][start:];self.ll=z['ll'][start:]
        b,x=self.b,self.x
        valid=(b['ok']==1)&(b['r']==0)&(b['ep']>0)&(b['v']>0)&(b['o']>0)&(b['c']>0)&(b['f']>0)&(x['l']>0)&(x['h']>=x['l'])
        self.streak=np.zeros(valid.shape,dtype=np.int16);self.streak[0]=valid[0]
        for t in range(1,len(self.dates)):
            self.streak[t]=np.where(valid[t],1+self.streak[t-1]*(b['ep'][t]==b['ep'][t-1]),0)
        self.liq=pd.DataFrame(np.where(valid,x['va'],np.nan)).rolling(20,min_periods=20).median().to_numpy()
        with np.errstate(invalid='ignore',divide='ignore'):
            self.intra=np.where(valid,b['c']/b['o']-1,np.nan)
        self.eligible=np.zeros_like(valid);labels=pd.read_csv(LABELS,dtype={'code':str},keep_default_na=False)
        for year in (2021,2022,2023):
            names=set(labels.loc[(labels.use_year==year)&labels.sector.ne(''),'code'])
            anchor=int(cal.searchsorted(f'{year-1}-12-01'))-1
            ix=np.flatnonzero(np.char.startswith(self.dates,str(year)))
            self.eligible[ix]=(valid[ix]&(self.streak[ix]>=60)&(self.liq[ix]>=1e8)&(b['c'][ix]*100<=500_000)&np.isin(self.codes,list(names))&(b['ep'][ix]==raw['ep'][anchor]))
        self.sessions=list(np.flatnonzero(self.dates>='2022-01-04'))
        assert len(self.sessions)==490 and self.dates[-1]=='2023-12-29'
        save(OUT/'inputs.json',dict(flags=sha(FLAGS),labels=sha(LABELS),meta=sha(CACHE/'meta.json'),
          first=str(self.dates[0]),last=str(self.dates[-1]),sessions=490,
          mapped_slices={k:hashlib.sha256(memoryview(v).cast('B')).hexdigest() for k,v in [('bars',self.b),('execution',self.x)]},
          code=sha(Path(__file__)),engine=sha(PAPER/'core.py'),protocol=sha(OUT/'protocol.json'),holdout_evaluated=False))

def objective(pnl,family):
    if family=='G01':return np.log1p(pnl/CAPITAL).mean(axis=0)
    return pnl.mean(axis=0)-.5*np.sqrt(np.minimum(pnl,0).__pow__(2).mean(axis=0))

def select(ids,codes,ref,liq,hist,budget,side,family,initial=None,exclude=()):
    """Only prior data; no current-day quote argument exists."""
    sign=1 if side=='buy' else -1
    h=sign*hist; aggregate=np.zeros(60) if initial is None else initial.copy()
    limit=np.array([upper(float(p)) for p in ref]);slot=budget/5
    # Fractional holdings rank candidates only; submitted holdings are always integer lots.
    ranking_scenarios=h*(slot/limit*ref)[None,:]
    available=np.isfinite(h).all(0)&(h.mean(0)>0)&~np.isin(ids,list(exclude))
    orders=[];examined=[]
    for position in range(1,6):
        score=objective(aggregate[:,None]+ranking_scenarios,family)-objective(aggregate,family)
        priority=np.lexsort((codes,-liq,-np.where(available,score,-np.inf)))
        found=False
        for rank,j in enumerate(priority,1):
            if not available[j] or score[j]<=1e-14:continue
            available[j]=False
            qty=int(np.floor((slot+1e-8)/(100*limit[j])))*100
            state='under_lot' if not qty else 'submit'
            actual=h[:,j]*(qty*ref[j])
            if qty and objective(aggregate+actual,family)<=objective(aggregate,family)+1e-14:state='no_integer_improvement';qty=0
            examined.append(dict(side=side,position=position,rank=rank,code=str(codes[j]),reference_close=float(ref[j]),max_open_yen=float(limit[j]),slot_yen=slot,shares=qty,status=state,score=float(score[j])))
            if not qty:continue
            orders.append(dict(j=int(ids[j]),code=str(codes[j]),side=side,rank=rank,slot_yen=slot,reference_close=float(ref[j]),max_open_yen=float(limit[j]),shares=qty,reserved_yen=float(qty*limit[j]),plan_status='submit',fee_per_share=0.,borrow_status='unknown' if side=='short' else 'na',fee_basis='assumed_zero' if side=='short' else 'na'))
            aggregate+=actual;found=True;break
        if not found:break
    assert len(orders)<=5 and sum(o['reserved_yen'] for o in orders)<=budget+1e-6
    return orders,examined,aggregate

def make_plan(m,t,budget,family,paired):
    d=t-1;ids=np.flatnonzero(m.eligible[d]);hist=m.intra[d-59:d+1,ids]
    args=(ids,m.codes[ids],m.b['c'][d,ids],m.liq[d,ids],hist,budget)
    buys,examined,agg=select(*args,'buy',family)
    shorts=[]
    if paired:
        shorts,attempts,_=select(*args,'short',family,initial=agg,exclude=[o['j'] for o in buys]);examined+=attempts
    return buys+shorts,examined

def settle(m,t,orders):
    result=[]
    for o in orders:
        j=o['j'];b=m.b[t,j];x=m.x[t,j]
        q=dict(open=float(b['o']),close=float(b['c']),high=float(x['h']),low=float(x['l']),volume=float(b['v']),
          factor=float(b['f']),ul=int(m.ul[t,j]),ll=int(m.ll[t,j]),rights=bool(b['r']),issue_ok=bool(b['ep']>0 and b['ep']==m.b[t-1,j]['ep'] and b['ok']==1))
        r=execute(o,q)
        result.append(dict(day=str(m.dates[t]),decision=str(m.dates[t-1]),**{k:v for k,v in o.items() if k!='j'},**r))
    return result

def summarize(daily,orders,attempts):
    d=pd.DataFrame(daily);o=pd.DataFrame(orders);a=pd.DataFrame(attempts)
    nav=np.r_[CAPITAL,d.nav.to_numpy()];dd=float(100*np.min(nav/np.maximum.accumulate(nav)-1))
    years={y:100*(g.nav.iloc[-1]/g.start_nav.iloc[0]-1) for y,g in d.groupby(d.day.str[:4])}
    fills=o[o.filled>0] if len(o) else o
    return dict(net_pct=100*(nav[-1]/CAPITAL-1),dd_pct=dd,trade_days=int((d.fills>0).sum()),trades=len(fills),
      mean_utilization_pct=float((100*(d.buy_gross+d.short_gross)/d.start_nav).mean()),
      mean_buy_utilization_pct=float((100*d.buy_gross/d.start_nav).mean()),mean_short_utilization_pct=float((100*d.short_gross/d.start_nav).mean()),
      under_lot=int((a.status=='under_lot').sum()) if len(a) else 0,
      under_lot_days=int(a.loc[a.status=='under_lot','day'].nunique()) if len(a) else 0,
      entries_unfilled=int((o.filled==0).sum()) if len(o) else 0,
      locked_exit_assumptions=int(o.locked_exit.sum()) if len(o) else 0,
      bound_exceptions=int(o.bound_exception.sum()) if len(o) else 0,
      sleeve_breaches=int(d.sleeve_breach.sum()),annual=years,final_nav=float(nav[-1]),roundtrip_bp=0)

def run_family(m,family):
    folders={k:OUT/(family+'-'+k) for k in ('long','pair','cash')}
    if all((p/'result.json').is_file() for p in folders.values()):return
    assert not any((p/'started.json').exists() for p in folders.values()),'Partial run: audit before restart'
    for p in folders.values():
        p.mkdir(exist_ok=True);save(p/'started.json',dict(utc=datetime.now(timezone.utc).isoformat(),protocol=sha(OUT/'protocol.json'),code=sha(Path(__file__))))
    nav={k:float(CAPITAL) for k in folders};ds={k:[] for k in folders};os={k:[] for k in folders};ats={k:[] for k in folders}
    for step,t in enumerate(m.sessions):
        budgets={'long':min(CAPITAL,nav['long']),'pair':min(CAPITAL,nav['pair'],nav['cash'])/2}
        long,la=make_plan(m,t,budgets['long'],family,False)
        pair,pa=make_plan(m,t,budgets['pair'],family,True)
        plans={'long':long,'pair':pair,'cash':[o.copy() for o in pair if o['side']=='buy']}
        attempts={'long':la,'pair':pa,'cash':[a.copy() for a in pa if a['side']=='buy']}
        for key in folders:
            done=settle(m,t,plans[key]);buy=sum(o['entry_yen'] for o in done if o['side']=='buy');short=sum(o['entry_yen'] for o in done if o['side']=='short')
            budget=budgets['long'] if key=='long' else budgets['pair'];pnl=sum(o['pnl'] for o in done)
            ds[key].append(dict(day=str(m.dates[t]),decision=str(m.dates[t-1]),start_nav=nav[key],nav=nav[key]+pnl,pnl=pnl,buy_gross=buy,short_gross=short,
              buy_cap=budget,short_cap=budget if key=='pair' else 0,
              fills=sum(o['filled']>0 for o in done),buy_pnl=sum(o['pnl'] for o in done if o['side']=='buy'),short_pnl=sum(o['pnl'] for o in done if o['side']=='short'),
              sleeve_breach=bool(buy>budget+1e-6 or (key=='pair' and short>budget+1e-6))))
            nav[key]+=pnl;assert nav[key]>0
            os[key]+=done;ats[key]+=[dict(day=str(m.dates[t]),decision=str(m.dates[t-1]),**a) for a in attempts[key]]
        if step%100==0:print(family,step,'/490',flush=True)
    stats={}
    for k,p in folders.items():
        csv(pd.DataFrame(ds[k]),p/'daily.csv');csv(pd.DataFrame(os[k]),p/'orders.csv.gz');csv(pd.DataFrame(ats[k]),p/'attempts.csv.gz')
        r=summarize(ds[k],os[k],ats[k]);r.update(id=family+'-'+k,control=k=='cash',short_borrow='unverified, assumed available' if k=='pair' else 'not applicable',special_short_fee='unverified, assumed zero' if k=='pair' else 'not applicable')
        r['promising']=bool(k!='cash' and r['net_pct']>0 and min(r['annual'].values())>0 and r['trade_days']>=100 and r['trades']>=250 and r['dd_pct']>=-15 and not(r['locked_exit_assumptions'] or r['bound_exceptions'] or r['sleeve_breaches']))
        stats[k]=r
    stats['pair']['delta_vs_cash_pp']=stats['pair']['net_pct']-stats['cash']['net_pct']
    stats['pair']['dd_delta_vs_cash_pp']=stats['pair']['dd_pct']-stats['cash']['dd_pct']
    stats['pair']['promising'] &= stats['pair']['delta_vs_cash_pp']>0 and stats['pair']['dd_delta_vs_cash_pp']>=0
    for k,p in folders.items():save(p/'result.json',stats[k])

def main():
    import psutil
    started=time.perf_counter();freeze();m=Market()
    for family in ('G01','D01'):run_family(m,family)
    results=[json.loads(p.read_bytes()) for p in sorted(OUT.glob('*-*/result.json'))]
    flat=[dict(**{k:v for k,v in r.items() if k!='annual'},year2022=r['annual']['2022'],year2023=r['annual']['2023']) for r in results]
    csv(pd.DataFrame(flat),OUT/'results.csv')
    save(OUT/'registry.json',dict(new_allocation_families=2,new_strategy_cases=4,cash_controls=2,independent_new_alpha_signals=0,
      status='一次探索完了・深掘り未実施',candidates=[r for r in results if r['promising']],all_results=results,
      seconds=time.perf_counter()-started,rss_mb=psutil.Process().memory_info().rss/2**20,holdout_evaluated=False))
    print(pd.DataFrame(flat)[['id','net_pct','dd_pct','trade_days','mean_utilization_pct','under_lot','promising']].to_string(index=False),flush=True)
if __name__=='__main__':
    with warnings.catch_warnings(),np.errstate(invalid='ignore',divide='ignore'):
        warnings.simplefilter('ignore',RuntimeWarning);main()
