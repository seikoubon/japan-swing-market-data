"""Directionality test for lead groups. Compare forward and time-reversed lag products in past blocks."""
import sys,itertools,time,warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd
import duckdb
from engine import R,OUT,prepare,evaluate,now,CUTOFF,sha,save
from annual import load,group
from pit import Events,read
RULES={
'DN01':['決算公表株による事業環境の異業種への伝達','現在の直近10公表営業日に正式四半期・本決算を出した企業を発信候補とする。発信側の寄り窓を日中が同方向に確認した部分（小さい方）で、公表のない異業種株に先行する価格発見を推定。','H074は同業1社の公表に対する銘柄選択。これは異業種間の情報伝達で既存N1と関係するが発生源を公開四半期情報の到着に限定。'],
'DN02':['資産時価の変化が大きい企業から事業株への波及','包括利益と親会社帰属利益の差の絶対値/純資産が同業中央値を超える企業の寄り窓（日中の向きは問わない）を発信側にする。受け手は差の絶対値が同業以下の異業種。保有資産再評価の早い株が他株の評価に先行する仮説。','AR01は自社の包括利益変化をそのまま使う。関連する企業再評価の系統として集計。'],
'DN03':['空売り残を積んだ銘柄で含み損が急変する場合の波及','直近10公表営業日で大口空売り報告が正味0.2ポイント以上増えた銘柄の上昇日だけの日中収益を発信側にし、直接の増加報告がない異業種株に波及する在庫リスクを推定。','U4は同一保有主体の公表変更のグラフ。共通主体を仮定せず、混雑するショートの価格損失を資金制約代理にする。'],
'DN04':['現金支出を負担する資本財企業が知らせる設備循環','投資CFのマイナス幅/総資産が同業中央値より大きい企業。発信側の商いの増えた日のVWAP前日比を使い、受け手は別業種の売上/資産が同業中央値以上の企業。設備投資側の資金流入が実需銘柄に先行する仮説。','L2の設備企業間伝播の既存系統の拡張。今回は資金の使い道と売上資産比から投資側・供給側の代理を定める。'],
'DN05':['利食い圧力が年次の最大利益を出した株から同業外へ移る','最新の同一年次報告の5年比較で経常利益が全年度正かつ直近が最大の企業を発信元にする。寄り付きが上昇し日中は下落した日の下落幅を用い、5年全て正で自己最高益ではない異業種に波及する利益確定を予測。','QH1は5年営業CFの下限による押し目耐性。最高益群の売り越し様の価格と異業種・他社への先行関係を使う。']}
COMMON=' 発信候補内で20日代金上位48社。最低8社。前日までの49日列から発信群日次中央値と対象全適格株の日中中央値を引き、48個の時系列対で発信→受信の標準化積から逆時系列（受信→発信）の積を引く。4営業日×12ブロックのうち6ブロックを取る全924組で10%点～90%点がゼロを跨がない係数を使う。異業種から係数絶対値0.15以上上位3社の予測方向一致で中央値順。係数は因果の証明ではない。'
MASK=np.zeros((924,12),dtype='f')
for row,idx in enumerate(itertools.combinations(range(12),6)):MASK[row,list(idx)]=1/6
def norm(v):
    return ((v-v.mean(0))/np.maximum(v.std(0),1e-8)).astype('f')
def setup():
    names=['comprehensive_income','profit_attributable_to_owners','net_assets','ordinary_income','investing_cash_flow','total_assets','net_sales']
    f,docs=load(names);p=docs.pivot(index='doc_id',columns='year_offset',values='ordinary_income').reindex(columns=[-4,-3,-2,-1,0])
    allpos=(p>0).all(1);best=p.iloc[:,-1].eq(p.max(1))
    f['record']=f.doc.map(best.where(allpos))
    q=read('financials','Code,DiscDate,DocType')
    q=q[q.DocType.str.contains('FinancialStatements',na=False)].drop_duplicates(['Code','DiscDate'])
    releases=Events(q.assign(score=1))
    src=R/'candidate-search-ab-20261119/events.parquet';x=duckdb.read_parquet(str(src)).filter("valid AND calc<=publication AND publication<'2024-01-01'").project('Code,publication,holder,calc,current_ratio-previous_ratio AS change').df()
    x=x.drop_duplicates(['Code','publication','holder','calc'],keep=False).groupby(['Code','publication'],as_index=False).change.sum()
    x['date']=pd.to_datetime(x.publication).dt.strftime('%Y-%m-%d')
    return group(f),releases,{d:g.set_index('Code').change for d,g in x.groupby('date')}
def predict(x,info,k):
    book,rel,pos=info;f=book[x.entry].reindex(x.codes);intr=x.i[-49:];gap=np.log(x.o[-49:]/x.c[-50:-1]);n=len(x.codes)
    if k=='DN01':
        fresh=rel.get(x,10)!=0;leaders=fresh;targets=~fresh;raw=np.where(gap*intr>0,np.sign(gap)*np.minimum(abs(gap),abs(intr)),0)
    elif k=='DN02':
        mark=((f.comprehensive_income-f.profit_attributable_to_owners).abs()/f.net_assets.where(f.net_assets>0)).to_numpy();dev=x.neutral(mark)
        leaders=dev>0;targets=dev<=0;raw=gap
    elif k=='DN03':
        seen=[pos[d] for d in x.dates[-11:-1] if d in pos];values=pd.concat(seen).groupby(level=0).sum().reindex(x.codes).fillna(0).to_numpy() if seen else np.zeros(n)
        leaders=values>=.002;targets=~leaders;raw=np.maximum(intr,0)
    elif k=='DN04':
        size=f.total_assets.where(f.total_assets>0);invest=(-f.investing_cash_flow/size).to_numpy();sales=(f.net_sales/size).to_numpy()
        leaders=(invest>0)&(x.neutral(invest)>0);targets=x.neutral(sales)>=0;avg=pd.DataFrame(x.va).rolling(5).mean().shift().to_numpy()
        raw=np.where(x.va[-49:]>avg[-49:],np.log(x.vwap[-49:]/x.vwap[-50:-1]),0)
    else:
        leaders=f.record.eq(True).to_numpy();targets=f.record.eq(False).to_numpy();raw=np.where((gap>0)&(intr<0),intr,0)
    src=np.flatnonzero(leaders);src=src[np.argsort(-x.liq[src],kind='stable')[:48]];dest=np.flatnonzero(targets)
    out=np.zeros(n)
    if len(src)<8 or not len(dest):return out
    u=raw[:,src];u=u-np.median(u,axis=1)[:,None];v=intr[:,dest]-np.median(intr,axis=1)[:,None]
    a=norm(u[:-1]);b=norm(v[1:]);back_a=norm(u[1:]);back_b=norm(v[:-1])
    parts=np.stack([(a[i:i+4].T@b[i:i+4]-back_a[i:i+4].T@back_b[i:i+4])/4 for i in range(0,48,4)])
    surprise=np.clip((u[-1]-u[:-1].mean(0))/np.maximum(u[:-1].std(0),1e-8),-4,4)
    for i in range(0,len(dest),32):
        sl=slice(i,i+32);q=parts[:,:,sl];boot=(MASK@q.reshape(12,-1)).reshape(-1,*q.shape[1:])
        low,high=np.partition(boot,[92,831],axis=0)[[92,831]];coef=np.where(low>0,low,np.where(high<0,high,0))
        coef*=x.sec[src,None]!=x.sec[dest[sl]][None,:]
        ix=np.argsort(-abs(coef),axis=0,kind='stable')[:3];beta=np.take_along_axis(coef,ix,axis=0)
        pred=surprise[ix]*beta*v[:,sl].std(0);state=(abs(beta)>=.15).all(0)&(np.sign(pred)==np.sign(pred[0])).all(0)
        out[dest[sl]]=np.where(state,np.median(pred,axis=0),0)
    return out
def run(keys):
    warnings.simplefilter('ignore',RuntimeWarning);m=prepare();data=setup();dur=[]
    for k in keys:
        left=CUTOFF-now().timestamp()
        if left<0 or (dur and left+75<max(dur[-2:])*1.25):break
        start=time.monotonic();name,idea,prior=RULES[k]
        mod=SimpleNamespace(__file__=__file__,RULES={k:[name,idea+COMMON,prior]},signals=lambda x,a:{k:predict(x,data,k)})
        evaluate(m,'direction_'+k,mod);dur.append(time.monotonic()-start)
        print(k,round(dur[-1]),flush=True)
if __name__=='__main__':run(sys.argv[1:] or list(RULES))
