"""Successive hypothesis batches using the preceding study's fixed historical peer estimator."""
import time,sys,warnings,importlib.util
from types import SimpleNamespace
import numpy as np
from engine import R,prepare,evaluate,now,CUTOFF
path=R/'hour-2m-20261119/matched.py'
spec=importlib.util.spec_from_file_location('prior_matching',path);matching=importlib.util.module_from_spec(spec);spec.loader.exec_module(matching)
H={}
def rule(code,name,definition,prior):
    def register(fn):
        H[code]=(name,definition,prior,fn)
        return fn
    return register
MATCH=' 直近30判断日で、仮説が同方向となる他社を当日の4指標の横断順位で照合する。距離上限0.25、各日最大8近傍、最低10日の翌日日中予測の中央値と仮説が同符号の場合にその予測順。前回の照合器を固定。'
@rule('MC01','値幅の中心と実際の約定重心の継続的な乖離','直近5日でVWAPが日中高安の中点より高い日数と低い日数の差。商いが日中の上または下側に偏った方向を次の寄り後の実需方向とする。差、VWAPと中点の相対乖離、5日間の高安幅分散、過去20日代金を照合。','N1は発信他社の終値−VWAP。自社の実取引の価格分布がレンジのどちらを継続して重くしたかを使う。')
def mass(x):
    centre=(x.h+x.l)/2;skew=(x.vwap-centre)/np.maximum(x.h-x.l,.01);s=np.sign(skew[-5:]).sum(0)
    return s,s,skew[-5:].mean(0),np.log(x.h[-5:]/x.l[-5:]).std(0),x.liq
@rule('MC02','取引代金一日分を消化した後に現れる価格方向','先行20日の日額中央値に達するまで直近から最大8日を集め、その直前の非重複期間でも同じ日額を消化するまで遡る。直近の消化日数が短くなったときはその期間の寄り引け方向、長くなったときは反対方向。日数差、2区間の日中差、直近の商い比、日中幅を照合。','A2は商いの時間重心。本案は一定金額の注文量を吸収するのに要する営業日という時計で価格過程を比較。')
def volume_clock(x):
    va=x.va[-16:][::-1];ri=np.log1p(x.i[-16:][::-1]);target=np.median(x.va[-36:-16],0);cum=va.cumsum(0)
    first=(cum<target).sum(0)+1;idx=np.arange(len(first));used=cum[np.minimum(first-1,15),idx];total=(cum<used+target).sum(0)+1
    second=total-first;rr=ri.cumsum(0);one=rr[np.minimum(first-1,15),idx];two=rr[np.minimum(total-1,15),idx]-one
    s=np.where((first<=8)&(second>0)&(second<=8)&(total<=16),np.sign(second-first)*one,0)
    return s,second-first,one-two,x.va[-1]/x.liq,np.log(x.h[-1]/x.l[-1])
@rule('MC03','夜間と日中の株価指数感応度が逆向きな株のヘッジ需要','過去30日で業種を問わない全適格株中央値への夜間βと日中βが逆符号。直近3日の市場寄り窓に対して夜間βから期待される方向と逆の日中が出た銘柄では、夜間ヘッジ側の方向へ寄り後に戻る仮説。両β、夜間ギャップ累積、個別日中累積を照合。','S317は夜間値動きから日中への直接伝達。本案は夜間と日中の反対符号の共通リスク負担を使う。')
def hedge(x):
    gap=np.log(x.o[1:]/x.c[:-1]);day=np.log1p(x.i)
    def beta(a):
        v=a[-33:-3];m=np.median(v,axis=1);m=m-m.mean();return (v*m[:,None]).sum(0)/max(m@m,1e-10)
    g,d=beta(gap),beta(day);market=np.median(gap[-3:],axis=1).sum();own=day[-3:].sum(0);expected=g*market
    return np.where((g*d<0)&(own*expected<0),expected,0),g,d,gap[-3:].sum(0),own
@rule('MC04','損切り価格を一日だけ割り込んだ後の玉整理','前日安値がそれ以前の20日間の全終値を割り込んだが終値はその水準より上へ戻るなら、終値で損切りせずに済んだ側を買い、上方の利確の対称形は売る。両方成立なら休む。越えた幅、戻した幅、20日終値の散らばり、代金比を照合。','H079等の整数価格と異なり、過去終値から機械的に決まる価格が場中だけ踏まれたケース。既存の支持抵抗・反転の関連案として集計。')
def barriers(x):
    prior=x.c[-21:-1];lo=prior.min(0);hi=prior.max(0);p=x.c[-1]
    lower=(x.l[-1]<lo)&(p>lo);upper=(x.h[-1]>hi)&(p<hi)
    direction=lower.astype(int)-upper.astype(int);edge=np.where(direction>0,lo,hi)
    return direction,np.where(direction>0,lo-x.l[-1],x.h[-1]-hi)/p,abs(p-edge)/p,prior.std(0)/p,x.va[-1]/x.liq
@rule('MC05','連続するオークション間の売買方向の交互性が外れた日','直前20回で日中の値動き符号が前日と逆になる比率を計算。比率65%以上で前日が前々日と同方向なら、通常の交互性に戻るとして前日と逆方向。逆に交互比率35%以下で符号が変われば元の持続方向へ戻る。交互比率、前日・前々日実体、代金比。','H047は特定曜日。価格水準から離れた個別取引の符号遷移・在庫調整仮説。')
def alternating(x):
    i=x.i;z=np.sign(i[-23:-1]);p=(z[1:]*z[:-1]<0).mean(0);change=i[-1]*i[-2];s=np.where(((p>=.65)&(change>0))|((p<=.35)&(change<0)),-i[-1],0)
    return s,p,i[-1],i[-2],x.va[-1]/x.liq
@rule('MC06','売買集中が始値と終値どちらの価格帯に重なったか','昨日の始値と終値の各±0.75%の帯に、過去20日の各VWAPが入った日の売買代金を累計。両価格帯が重ならず、大きい側の代金が他方の2倍以上なら、過去の商いの厚いアンカーに戻る方向。ただし終値側が厚い場合は直近実体の続伸を仮定。','A1/M1と同じ取得原価帯の機構。始値・終値で帯を定義する拡張として記録。')
def auction_anchor(x):
    op=x.o[-1];cl=x.c[-1];p=x.vwap[-21:-1];v=x.va[-21:-1]
    oa=(v*(abs(p/op-1)<=.0075)).sum(0);ca=(v*(abs(p/cl-1)<=.0075)).sum(0)
    balance=(ca-oa)/np.maximum(ca+oa,1)
    return np.where((abs(cl/op-1)>.015)&(abs(balance)>=1/3),np.sign(balance)*x.i[-1],0),balance,x.i[-1],(oa+ca)/v.sum(0),x.liq
@rule('MC07','同業に似た株だけが寄りの値付けを拒む','先行20日の日中相関が最大の同業1社を選ぶ。直近2日の寄り窓がペア間で逆向き、昨日の日中は同方向なら、強く寄った側の圧力をもう一社へ伝えるのではなく自社の寄り方向の持続を予測。自社窓、相手窓、相関、自社代金比で照合。','G1の同業窓と日中の相対格差の拡張。閾値違いとして新規系統には含めない。')
def paired_open(x):
    i=np.log1p(x.i);gap=np.log(x.o[-2:]/x.c[-3:-1]).sum(0);other=np.zeros(len(gap));corr=other.copy();day=other.copy()
    for sec in np.unique(x.sec):
        g=np.flatnonzero(x.sec==sec)
        if len(g)<5:continue
        v=i[-22:-2,g];v=(v-v.mean(0))/np.maximum(v.std(0),1e-8);a=v.T@v/len(v);np.fill_diagonal(a,-np.inf);ix=np.argmax(a,axis=1)
        other[g]=gap[g[ix]];corr[g]=a[np.arange(len(g)),ix];day[g]=i[-1,g[ix]]
    s=np.where((gap*other<0)&(i[-1]*day>0)&(corr>=.4),gap,0)
    return s,gap,other,corr,x.va[-1]/x.liq
def run(keys):
    warnings.simplefilter('ignore',RuntimeWarning);m=prepare();times=[]
    for key in keys:
        left=CUTOFF-now().timestamp()
        if left<=0 or (times and left+45<max(times[-2:])*1.3):break
        name,definition,old,fn=H[key];start=time.monotonic()
        mod=SimpleNamespace(__file__=__file__,RULES={key:[name,definition+MATCH,old]},prepare=lambda market:matching.Matched(market,fn),signals=lambda x,m:{key:m.predict(x)})
        evaluate(m,'micro_'+key,mod);times.append(time.monotonic()-start)
        print(key,round(times[-1],2),flush=True)
if __name__=='__main__':run(sys.argv[1:] or list(H))
