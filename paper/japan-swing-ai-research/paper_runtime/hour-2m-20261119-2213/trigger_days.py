import numpy as np
from engine import OUT,save
SLOTS=(3,3)
RULES={
'TR01':['空売り価格規制の推定境界での売り圧力の持越し','前々日終値から前日安値への下落率が10～12%の株を発動側、8～10%未満を未発動側。双方、下落幅の3分の1以上を引けまでに取り戻し、前々日にはトリガー推定なし。発動側は翌日買い、未発動側は売り、戻した比率順。','日々の業種空売り比率H051とは異なる。個別株が価格規制境界を越えたかによる一時的な気配の非対称。'],
'TR02':['空売り価格規制推定の終了後の値付け','2日前に推定抵触し前日には再抵触しなかった銘柄。前日代金が抵触日の75%以下。前日日中がプラスで高値引け側なら抑えられた売り再開を売り、マイナスで安値引け側なら一巡を買い。前日実体絶対値順。','TR01の同じ規制による経過日の違いであり同系統。'],
'TR03':['価格規制の推定発動が同業の代替銘柄に及ぼす圧力','同業のうち少なくとも1社が昨日新規に推定抵触。直前40日で日中相関0.5以上、同業で流動性中央値超の別株を代替の売り先として売る。昨日は再抵触せず前々日のみの解除側が唯一の波なら反対に買う。候補本人に昨日・前々日の抵触があれば除外。相関×抵触企業の安値下落幅順。','CR03の貸株制限の代替先と共通するため、規制波及という同系統で整理。']}
def prepare(m):
    save(OUT/'trigger-assumptions.json',dict(source='https://www.jpx.co.jp/equities/trading/regulations/02.html',method='基準価格を未調整の前日終値で近似。公式の銘柄別一覧、特別気配由来の基準価格と適用除外は未照合。前日までの60日間の権利・分割等は共通母集団フィルターで除外。'))
def signals(x,_):
    drop=1-x.l[-3:]/x.c[-4:-1];hit=drop>=.10;recent=hit[-1];older=hit[-2]
    recovered=(x.c[-1]-x.l[-1])/np.maximum(x.c[-2]-x.l[-1],.01)
    valid=(~older)&(recovered>=1/3);first=np.where(valid&recent&(drop[-1]<=.12),recovered,np.where(valid&~recent&(drop[-1]>=.08),-recovered,0))
    loc=(x.c[-1]-x.l[-1])/np.maximum(x.h[-1]-x.l[-1],.01)-.5
    second=np.where(older&~recent&(x.va[-1]<=.75*x.va[-2])&(x.i[-1]*loc>0),-x.i[-1],0)
    release=older&~recent;new=recent&~older;score=np.zeros(len(x.ids));liq=x.neutral(np.log(x.liq))
    history=x.i[-43:-3];z=(history-history.mean(0))/np.maximum(np.linalg.norm(history-history.mean(0),axis=0),1e-8)
    for s in np.unique(x.sec):
        g=np.flatnonzero(x.sec==s);start=g[new[g]];end=g[release[g]]
        if bool(len(start))==bool(len(end)):continue
        sources=start if len(start) else end;d=g[~(recent[g]|older[g])&(liq[g]>0)]
        if not len(d):continue
        corr=z[:,d].T@z[:,sources];shock=drop[-1 if len(start) else -2,sources]
        strength=np.max(np.where(corr>=.5,corr*shock,0),axis=1)
        score[d]=(-1 if len(start) else 1)*strength
    return dict(TR01=first,TR02=second,TR03=score)
