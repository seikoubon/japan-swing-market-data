"""Use the frozen cross-stock conditional estimator for specific visibility and path hypotheses."""
import sys,time,warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd
from engine import now,CUTOFF,evaluate,prepare
from micro_queue import matching,MATCH
def ranks(v):
    return pd.DataFrame(v).rank(axis=1,ascending=False,method='min').to_numpy()
def listed(x,mode):
    liq=x.va[-6:];value=ranks(liq);vol=ranks(x.v[-6:]);ret=x.ret[-6:]
    if mode=='AT01':
        rank=value;new=(rank[-1]<=20)&(rank[:-1].min(0)>20)
        control=(rank[-1]>20)&(rank[-1]<=40)&(rank[:-1].min(0)>20)
        s=np.where(new,np.sign(ret[-1]),np.where(control,-np.sign(ret[-1]),0))
        return s,rank[-1],rank[:-1].min(0)-rank[-1],ret[-1],np.log(liq[-1]/x.liq)
    if mode=='AT02':
        state=(vol[-1]<=20)&(value[-1]>40)&(vol[:-1].min(0)>20)
        inv=(value[-1]<=20)&(vol[-1]>40)&(value[:-1].min(0)>20)
        s=np.where(state,np.sign(ret[-1]),np.where(inv,-np.sign(ret[-1]),0))
        return s,vol[-1]-value[-1],ret[-1],x.c[-1],np.log(liq[-1]/x.liq)
    if mode=='AT03':
        up=ranks(ret);down=ranks(-ret);hot=(up[-1]<=20)&(up[:-1].min(0)>20);cold=(down[-1]<=20)&(down[:-1].min(0)>20)
        prior=(np.sign(ret[:-1])==np.sign(ret[-1])).sum(0);s=np.where((hot|cold)&(prior<=2),np.sign(ret[-1]),0)
        return s,np.minimum(up[-1],down[-1]),prior,np.log(liq[-1]/x.liq),abs(ret[-1])
    if mode=='AT04':
        h=x.h[-42:-2].max(0);l=x.l[-42:-2].min(0)
        up=(x.o[-1]>h)&(x.l[-1]>h);dn=(x.o[-1]<l)&(x.h[-1]<l)
        # No trading yesterday or the preceding day in the interval left between the two daily ranges.
        s=np.where(up&(x.h[-2]<x.l[-1]),1,np.where(dn&(x.l[-2]>x.h[-1]),-1,0))
        size=np.where(up,np.log(x.l[-1]/x.h[-2]),np.where(dn,np.log(x.l[-2]/x.h[-1]),0))
        return s,size,ret[-1],np.log(liq[-1]/x.liq),np.log(x.h[-1]/x.l[-1])
    if mode=='AT05':
        intr=np.log1p(x.i[-20:]);sc=np.sign(np.log(x.c[-1]/x.c[-21]));amplitude=np.abs(intr).sum(0);dirn=(np.sign(intr)==sc).sum(0)
        single=abs(intr).max(0)/np.maximum(amplitude,1e-9)
        s=np.where((dirn>=12)&(single<.2),sc,np.where((dirn<=10)&(single>.35),-sc,0))
        return s,single,dirn,np.log(x.c[-1]/x.c[-21]),np.log(liq[-1]/x.liq)
    # Salient year-boundary reference; no calendar-year end closing price is in a 60-day window after March.
    idx=[j for j in range(1,len(x.dates)) if x.dates[j][:4]!=x.dates[j-1][:4]]
    empty=np.zeros(len(x.ids))
    if not idx:return empty,empty,empty,empty,empty
    i=idx[-1]-1
    if not 5<=59-i<=40:return empty,empty,empty,empty,empty
    p=x.c[i];cross=(x.c[-1]-p)*(x.c[-2]-p)<0
    dwell=np.sign(x.c[-7:-2]-p)
    s=np.where(cross&(np.sum(dwell==np.sign(x.c[-2]-p),axis=0)>=4),np.sign(x.c[-1]-p),0)
    return s,abs(x.c[-1]/p-1),np.log(liq[-1]/x.liq),np.log(x.c[-1]/x.c[-6]),x.liq
DESC={
'AT01':['売買代金上位への初登場による追加注文','前日まで5日間20位圏外の普通株。今日代金20位以内なら値動き方向、21～40位に留まった銘柄は逆方向。順位は判定日適格普通株集合内の代理ランキング。','自社代金急増A2と異なり、他社の商いで変わる境界を使う。実際の証券会社の表示順位は未確認。'],
'AT02':['安い株が出来高順位だけで目立つ場合の個人参加','過去5日圏外から出来高20位内・代金40位外へ入れば前日リターン方向、逆の代金だけ上位なら反対。株価と2種類の順位差を照合。','AT01と共通する売買ランキングの可視性で同系統。'],
'AT03':['騰落率上位への単発登場で始まる追随','昨日まで5日間同じ向きの20位圏外、値上りまたは値下り20位内になり直前5日のうち同方向が2日以下。掲載翌日の追随方向。','AT01と同じ他社とのランキング境界への初登場で同系統。'],
'AT04':['過去の値域と前日の値域の間に注文が成立していないギャップ','2日前より前の40日高値を上方の前日安値が上回り、2日前高値よりも上。逆向きも対称。その間に近い価格で取引されなかった状態が維持した値付けを順方向。','H高値更新・窓継続の既存系統。単なる終値突破に加え上下の取引値域が完全に離れたときに限定。'],
'AT05':['じわじわ生じた累積収益と一回で生じた累積収益の認知の違い','20日終値方向のうち、日中が同方向12日以上かつ最大日中絶対値が全絶対値の20%未満なら順方向。10日以下かつ35%超なら逆方向。目立ちにくい累積情報の追認。','H263は毎日の終値と陰線の逆行。累積情報の時間集中による反応はA2などの時間分布と関連するが、売買代金でなく価格変化の知覚を仮説にする。'],
'AT06':['年初来損益がゼロを跨ぐときの売買','対前年最終取引日終値の損益が判定日に符号転換、5～40営業日後で直前の5日間のうち4日以上で旧側を維持。新しい損益の向きへ。','X2は月内受渡、MC06は実取引原価。共通の年初来損益表示に基づく参照点の関連案。']}
def run():
    warnings.simplefilter('ignore',RuntimeWarning);m=prepare();dur=[]
    for k,v in DESC.items():
        left=CUTOFF-now().timestamp()
        if left<=0 or (dur and left<max(dur[-2:])*1.2):break
        start=time.monotonic();fn=lambda x,k=k:listed(x,k);mod=SimpleNamespace(__file__=__file__,RULES={k:[v[0],v[1]+MATCH,v[2]]},prepare=lambda m:matching.Matched(m,fn),signals=lambda x,a:{k:a.predict(x)})
        evaluate(m,'attention_'+k,mod);dur.append(time.monotonic()-start)
        print(k,round(dur[-1]),flush=True)
if __name__=='__main__':run()
