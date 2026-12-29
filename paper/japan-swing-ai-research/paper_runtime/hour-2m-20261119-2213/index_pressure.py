"""Condition a stock's next open-to-close response on historical index-product shocks with block stability."""
import itertools,json,time,warnings,sys
from types import SimpleNamespace
import duckdb
import numpy as np
import pandas as pd
from engine import OUT,base,save,sha,prepare,evaluate,now,CUTOFF
from pit import DATA
RULES={
'XP01':['日次リセット型指数商品のヘッジ再調整','日経225現物連動の日中リターン×{2×日経2倍の直前20日売買代金中央値＋6×日経マイナス2倍の同代金} / 現物型同代金。指数上昇時は双方とも理論上の買いリバランス、下落時は売り。L(L−1)が2と6。売買代金は純資産の代理に過ぎず、実際のヘッジ約定は不明。','J1は強気と弱気商品の向きの違い。レバレッジを一定に戻すため両方で同方向になる取引圧力を仮説とする。'],
'XP02':['強気・弱気型が日中に同時に割高・割安になる場合の在庫','日経正負2倍の商品の日中対数リターンから、それぞれの指数レバレッジに基づく理論日中対数リターンを引く。両残差が同符号の場合に限り小さい方。作成・償還のできる仲介者の共通在庫制約の代理であり、NAV差ではない。','J1とJ6の関連拡張。同指数ETFの価格差・売買熱に共通するため既存系統。'],
'XP03':['環境関連株の選別需要が国内の普通株へ移る局面','国内のカーボン効率型とクリーンテック型の両方がTOPIX商品を同じ向きに上回るか下回る日について弱い方の相対日中対数収益をとる。異なる環境株バスケットで一致した価格需要を用いる。保有フローの直接測定ではない。','J5はインカム選好。本案は環境株に対する機関投資家の選別需要が同一候補内で持続するという仮説。'],
'XP04':['資本効率・ガバナンスを重視する指数への選別','ガバナンス・クオリティー商品とJPX日経400商品がTOPIX商品に同方向で勝ち負けした日のうち、弱い方の相対日中対数収益を利用。銘柄構成・業種構成・取引の薄さの影響も含む。','XP03と同じ投資方針を明示したバスケットへの選別の系統。環境とガバナンスの違いは新規系統に加算しない。']}
COMMON=' 判定日を含む直近3日の平均（2日以上有効）を、それ以前60日の中央値・標準偏差で標準化し、絶対値0.7以上。504日履歴を2×252日に分け、各窓で同方向イベント上位候補に対し、反対方向で日経連動型の3日日中値動きと自社3日日中が最も近い日を照合。各側から直近順に候補を扱い5取引日未満の重複を飛ばし、各群最大10。自社の3日日中、過去5日値幅、指数3日日中の距離が現時点に近い順でそれぞれ8日選択し、両群の距離順位同士を組にする。各窓で8組から4組を選ぶ全70通りの平均翌日対TOPIX日中差の10～90%点が同じ符号なら弱い端を採用。2期間も同符号なら弱い効果の絶対値順。'
# Use independent same/opposite matches to the same current market/stock state.
COMMON=COMMON.replace('同方向イベント上位候補に対し、反対方向で日経連動型の3日日中値動きと自社3日日中が最も近い日を照合。','当日の特徴に対して同方向群と逆方向群を別々に照合。')
MASK=np.zeros((70,8),dtype='f')
for i,comb in enumerate(itertools.combinations(range(8),4)):MASK[i,list(comb)]=.25
def setup():
    names=['13060','13210','15700','13570','26420','26370','26360','13640']
    files=[p for p in sorted((DATA/'clean/prices').glob('*.parquet')) if '2018-01'<=p.stem<='2023-12']
    hashes={p.relative_to(DATA).as_posix():sha(p) for p in files};rem=json.loads((DATA/'.remote.json').read_bytes())['files']
    assert all(rem[k]==h for k,h in hashes.items())
    db=duckdb.connect(config={'threads':2});d=db.read_parquet(list(map(str,files))).filter('Code in ('+','.join(repr(k) for k in names)+') and O>0 and C>0 and Vo>0 and Va>0 and AdjFactor=1').project('Date,Code,ln(C/O) as ret, Va').df();db.close()
    d.Date=d.Date.dt.strftime('%Y-%m-%d');z=np.load(base.FLAGS,allow_pickle=False);full=z['dates'];start=full.searchsorted('2019-01-01');cal=full[start:];ret=d.pivot(index='Date',columns='Code',values='ret').reindex(cal);vol=d.pivot(index='Date',columns='Code',values='Va').reindex(cal);dv=vol.shift().rolling(20,min_periods=15).median()
    underlying=np.expm1(ret['13210']);plus=ret['15700']-np.log1p(2*underlying);minus=ret['13570']-np.log1p(-2*underlying)
    def agree(a,b):return (np.sign(a)*np.minimum(abs(a),abs(b))).where(a*b>0)
    r=ret['13060'];fac=[underlying*(2*dv['15700']+6*dv['13570'])/dv['13210'],agree(plus,minus),agree(ret['26420']-r,ret['26370']-r),agree(ret['26360']-r,ret['13640']-r)]
    by={}
    for k,v in zip(RULES,fac):
        a=v.rolling(3,min_periods=2).mean();hist=a.shift().rolling(60,min_periods=20);by[k]=((a-hist.median())/hist.std().where(hist.std()>0)).to_numpy()
    shape=(len(full),len(z['codes']));b=np.memmap(base.CACHE/'bars.bin',mode='r',dtype=base.BAR,shape=shape)[start:];x=np.memmap(base.CACHE/'execution.bin',mode='r',dtype=base.EXTRA,shape=shape)[start:]
    valid=(b['ok']==1)&(b['r']==0)&(b['f']==1)&(b['v']>0)&(b['c']>0)&(b['o']>0)
    intr=np.where(valid,np.log(b['c']/b['o']),np.nan).astype('f');own=pd.DataFrame(intr).rolling(3).sum().to_numpy(dtype='f')
    width=pd.DataFrame(np.where(valid,np.log(x['h']/x['l']),np.nan)).rolling(5).mean().to_numpy(dtype='f')
    save(OUT/'index-pressure-inputs.json',dict(files=hashes,codes=names,finite_signal_days={k:int(np.isfinite(a[cal>='2022-01-01']).sum()) for k,a in by.items()}))
    return cal,b['ep'],by,ret['13210'].rolling(3).sum().to_numpy(),own,width,intr-r.to_numpy()[:,None]
def score(x,info,k):
    cal,ep,ff,market,own,width,y=info;f=ff[k];d=cal.searchsorted(x.day);ids=x.ids;empty=np.zeros(len(ids));state=f[d]
    if not np.isfinite(state) or abs(state)<.7:return empty
    segments=[]
    for lo,hi in ((d-504,d-252),(d-252,d)):
        outcomes=[]
        for s in (1,-1):
            rows=[]
            for i in range(hi-1,lo-1,-1):
                if f[i]*np.sign(state)*s>=.7 and (not rows or rows[-1]-i>=5):
                    rows.append(i)
                    if len(rows)==10:break
            if len(rows)<8:return empty
            rows=np.array(rows);a=own[np.ix_(rows,ids)];w=width[np.ix_(rows,ids)];v=y[np.ix_(rows+1,ids)]
            delta=((a-own[d,ids])/.05)**2+((w-width[d,ids])/.025)**2+(((market[rows]-market[d])/.035)**2)[:,None]
            ok=(ep[np.ix_(rows,ids)]==ep[d,ids])&(ep[np.ix_(rows+1,ids)]==ep[d,ids])&np.isfinite(v)&np.isfinite(delta)
            delta=np.where(ok,delta,np.inf);ix=np.argsort(delta,axis=0,kind='stable')[:8]
            outcomes.append(np.where(np.take_along_axis(delta,ix,0)<=9,np.take_along_axis(v,ix,0),np.nan))
        diff=(outcomes[0]-outcomes[1]).astype('f');boot=MASK@diff;low,high=np.partition(boot,[7,62],axis=0)[[7,62]]
        segments.append(np.where(low>0,low,np.where(high<0,high,0)))
    a,b=segments;return np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0)
def run():
    warnings.simplefilter('ignore',RuntimeWarning);m=prepare();data=setup();dur=[]
    for k,v in RULES.items():
        if CUTOFF-now().timestamp()<=max(dur or [0])*1.15:break
        st=time.monotonic();mod=SimpleNamespace(__file__=__file__,RULES={k:[v[0],v[1]+COMMON,v[2]]},signals=lambda x,a:{k:score(x,data,k)})
        evaluate(m,'index_'+k,mod);dur.append(time.monotonic()-st)
if __name__=='__main__':run()
