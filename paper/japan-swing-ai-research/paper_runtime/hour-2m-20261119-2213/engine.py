"""Single-pass, time-bounded primary screening from previously validated market inputs."""
import sys, json, hashlib, importlib, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

OUT=Path(__file__).resolve().parent
R=OUT.parent
sys.path.insert(0,str(R/'capital-first-20261119'))
import run as base
base.OUT=OUT
START=datetime.fromisoformat("2026-11-19T22:13:56+09:00")
CUTOFF=START.timestamp()+55*60
def now(): return datetime.now().astimezone()
def save(p,x): base.save(p,x)
def sha(p): return base.sha(p)
def scan_prior():
    sources=[R/'capital-first-20261119/registry.json',R/'overnight-extended-20261119/research_inventory.json',
        base.ROOT/'paper_runtime/open-close-exploration-20261119/plan.json',base.ROOT/'paper_runtime/open-close-hour-zero-20261119/results.csv',
        base.ROOT/'paper_runtime/short-open-close-hour-20261119/short-results.csv']
    return {p.name:sha(p) for p in sources}

def prepare():
    protocol=OUT/'protocol.json'
    if not protocol.exists():
        save(protocol,dict(start=START.isoformat(),new_batch_cutoff='21:47:41 JST',end_target='21:51:41 JST',period=['2022-01-04','2023-12-29'],prior=scan_prior(),
            selection='各仮説の符号付き得点。正は買い、負は売り、絶対値降順。同点は20日売買代金中央値降順、コード昇順。前日まで連続60有効日、日次流動性1億円以上（20日中央値）、前年11月末の普通株リスト。分割を含む60日は順位計算から除外。',capital='元本200万円。買い単独5枠・最大200万円。併用各5枠。前日NAV・元本の小さい方を上限とし、併用の買いと現金対照は両NAVの小さい方の半分。売りも同額。前日終値＋通常制限値幅で固定枠内の株数を100株単位で予約。単元不足は全順位を繰り下げ。',execution='既存core.executeで寄り・引け。空売り可能、特別料・貸株料・往復費用0を仮定。引けストップ時の仮想決済を数える。現金対照の買いはコード・株数・約定まで共通。',registration='両年プラス、100取引日以上、250約定以上、DDが−15%以上、引けロック・値幅例外・側予算超過0。併用は売り約定100日以上、対照超過収益が正、DD悪化なし。仮登録は売建・費用を後続確認する研究候補。',counting='同じ経済仮説の買い単独と併用は1系統2案、現金対照は別。閾値違いを系統数に数えない。'))
    return base.Market()

def panels(m):
    lab=pd.read_csv(base.LABELS,dtype={'code':str}).dropna(subset=['sector'])
    return {y:lab[lab.use_year==y].set_index('code').sector.reindex(m.codes).fillna('').to_numpy() for y in [2021,2022,2023]}

class Day:
    def __init__(self,m,t,sectors):
        d=t-1; past=slice(d-59,d+1)
        ids=np.flatnonzero(m.eligible[d] & (m.b['f'][past]==1).all(axis=0))
        self.ids=ids;self.codes=m.codes[ids];self.dates=m.dates[past];self.day=str(m.dates[d]);self.entry=str(m.dates[t])
        self.sec=sectors[int(self.day[:4])][ids];self.liq=m.liq[d,ids]
        for key,arr in [('o',m.b['o']),('c',m.b['c']),('v',m.b['v']),('h',m.x['h']),('l',m.x['l']),('va',m.x['va'])]:
            setattr(self,key,arr[past,ids])
        self.i=self.c/self.o-1;self.ret=self.c[1:]/self.c[:-1]-1
        self.vwap=self.va/self.v
    def neutral(self,signal):
        group=pd.Series(signal).groupby(self.sec)
        return signal-group.transform('median').where(group.transform('count')>=8).to_numpy()

def plan(x,score,sleeve,side,slots=5):
    sign=1 if side=='buy' else -1; selected=[]; rejected=0
    order=np.lexsort((x.codes,-x.liq,-np.nan_to_num(sign*score,nan=-np.inf)))
    for j in order:
        if not np.isfinite(score[j]) or score[j]*sign<=0:break
        price=float(x.c[-1,j]); ceiling=base.upper(price)
        qty=int(sleeve/slots//(ceiling*100))*100
        if qty==0:
            rejected+=1;continue
        selected.append(dict(j=int(x.ids[j]),code=str(x.codes[j]),side=side,shares=qty,reference_close=price,max_open_yen=ceiling,
            rank=len(selected)+rejected+1,reserved_yen=qty*ceiling,fee_per_share=0,plan_status='submit'))
        if len(selected)==slots:break
    return selected,rejected

def evaluate(m,tag,mod):
    folder=OUT/tag
    if folder.exists(): raise RuntimeError('Batch already started: '+tag)
    if now().timestamp()>CUTOFF:raise SystemExit('cutoff')
    folder.mkdir()
    long_slots,side_slots=getattr(mod,'SLOTS',(5,5))
    assert 1<=long_slots<=5 and 1<=side_slots<=5
    save(folder/'freeze.json',dict(time=now().isoformat(),rules=mod.RULES,code=sha(Path(mod.__file__)),engine=sha(Path(__file__)),protocol=sha(OUT/'protocol.json'),slots={'long':long_slots,'pair_per_side':side_slots}))
    aux=mod.prepare(m) if hasattr(mod,'prepare') else None
    sectors=panels(m); cases={}; fills={}
    for key in mod.RULES:
        for acct in ('long','pair','cash'):cases[key,acct]=[];fills[key,acct]=[]
    for t in m.sessions:
        day=Day(m,t,sectors); scores=mod.signals(day,aux)
        assert scores.keys()==mod.RULES.keys()
        for key,s in scores.items():
            nav={a:cases[key,a][-1]['nav'] if cases[key,a] else 2e6 for a in ('long','pair','cash')}
            half=min(2e6,nav['pair'])/2
            full=min(2e6,nav['long']);L,lu=plan(day,s,full,'buy',long_slots);B,bu=plan(day,s,half,'buy',side_slots);S,su=plan(day,s,half,'short',side_slots)
            lf,bf,sf=[base.settle(m,t,orders) for orders in (L,B,S)]
            for acct,orders,skips,cap in [('long',lf,lu,full),('pair',bf+sf,bu+su,half),('cash',bf,bu,half)]:
                buys=[o for o in orders if o['side']=='buy'];shorts=[o for o in orders if o['side']=='short']
                gross=[sum(o['entry_yen'] for o in side) for side in (buys,shorts)]
                pnl=sum(o['pnl'] for o in orders);st=nav[acct]
                assert sum(gross)<=st+1e-5 and max(gross)<=cap+1e-5
                row=dict(day=day.entry,start=st,nav=st+pnl,pnl=pnl,buy=sum(o['filled']>0 for o in buys),short=sum(o['filled']>0 for o in shorts),under_lot=skips,
                    utilization=sum(gross)/st,breach=int(max(gross)>cap+1e-5),submitted=len(orders),locks=sum(o['locked_exit'] for o in orders),bounds=sum(o['bound_exception'] for o in orders))
                cases[key,acct].append(row);fills[key,acct].extend(orders)
    result=[]
    for (key,acct),rows in cases.items():
        path=folder/(key+'-'+acct);path.mkdir()
        d=pd.DataFrame(rows);d.to_csv(path/'daily.csv',index=False)
        o=pd.DataFrame(fills[key,acct]);o.to_csv(path/'orders.csv.gz',index=False)
        n=d.buy+d.short;curve=np.r_[2e6,d.nav];years=[100*(g.nav.iat[-1]/g.start.iat[0]-1) for _,g in d.groupby(d.day.str[:4])]
        assert len(d)==490 and np.allclose(d.start+d.pnl,d.nav) and n.max()<=10
        result.append(dict(id=key,account=acct,name=mod.RULES[key][0],annual22=years[0],annual23=years[1],total=100*(curve[-1]/2e6-1),
            dd=100*(curve/np.maximum.accumulate(curve)-1).min(),days=int((n>0).sum()),buy_days=int((d.buy>0).sum()),short_days=int((d.short>0).sum()),
            both_days=int(((d.buy>0)&(d.short>0)).sum()),trades=int(n.sum()),distinct=int(o.loc[o.filled>0,'code'].nunique()) if len(o) else 0,
            mean_names=n.mean(),mean_buy=d.buy.mean(),mean_short=d.short.mean(),full_days=int((n==({'long':long_slots,'cash':side_slots,'pair':2*side_slots}[acct])).sum()),
            utilization=100*d.utilization.mean(),under_lot=int(d.under_lot.sum()),locked=int(d.locks.sum()),exceptions=int(d.breach.sum()+d.bounds.sum())))
    for r in result:
        control=next(v for v in result if v['id']==r['id'] and v['account']=='cash')
        pair=r['account']=='pair'
        r['excess']=r['total']-control['total'] if pair else None;r['dd_gain']=r['dd']-control['dd'] if pair else None
        r['registered']=bool(r['account']!='cash' and min(r['annual22'],r['annual23'])>0 and r['days']>=100 and r['trades']>=250 and r['dd']>=-15 and not(r['locked'] or r['exceptions']) and (not pair or (r['short_days']>=100 and r['excess']>0 and r['dd_gain']>=0)))
    save(folder/'results.json',result);print(tag,len(result),[r['id']+'-'+r['account'] for r in result if r['registered']],flush=True)

if __name__=='__main__':
    warnings.simplefilter('ignore',RuntimeWarning)
    m=prepare()
    for tag in sys.argv[1:]:evaluate(m,tag,importlib.import_module(tag))

