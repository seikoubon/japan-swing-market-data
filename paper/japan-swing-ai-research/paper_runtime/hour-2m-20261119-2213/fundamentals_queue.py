"""Cross-sectional historical analogues conditional on disclosed multi-year business economics."""
import warnings,time,sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from engine import prepare,evaluate,now,CUTOFF
from annual import load,group
from micro_queue import matching,MATCH
FIELDS=['ordinary_income','net_income','profit_attributable_to_owners','total_assets','net_assets','net_sales','dividend_per_share','basic_eps','operating_cash_flow','financing_cash_flow','investing_cash_flow','cash_and_equivalents']
RULES={
'BF01':['損益分岐売上からの余裕の同業差','最新の年次書類の連続5年度で経常利益=限界利益率×売上＋固定項を推定。傾き正・切片負・R²0.5以上に限る。直近売上/推定損益分岐売上−1が同業中央値より高い株は買い、低い株は売り。余裕の差・回帰R²・個社の5日日中・稼働代金比を過去同方向の他社と照合。','G4は設備回転、生産性を比較。過去の利益関数から損益分岐点までの距離を推定する。'],
'BF02':['累積留保資本から得た増分利益','同一書類内の5年で前半2年平均から後半2年平均へ純資産が5%以上増加した企業。増分経常利益/増分純資産から前半利益/純資産を引き、プラス側を買い、マイナス側を売る。収益差、資本増加率、前日業種超過、株価を照合。','E1は資本残高の説明差。蓄積した資本の限界生産性を既存資本の稼ぎと比較。'],
'BF03':['配当の引き上げを簡単に取り消さない企業','5年の1株配当とEPSがすべて正。4回のEPS変化のなかに増益・減益が両方ある場合、増益時に増配した割合から減益時に減配した割合を引く。同業中央値との差を配当の下方硬直性の強さとして順方向に売買。硬直差、直近EPS変化、5日日中、単元価格を照合。','B2は支払時期。減益時に配当を据え置き増益時に上げるかの複数年の反応関数。H172との近縁案として既存系統に含む。'],
'BF04':['売上の伸びのうち利益ではなく外部調達を要した部分','5年度の売上変化率と財務CF/前期総資産の4組。売上が伸びる年ほど財務CFの流入が増す感応度を求める。4点の相関絶対値0.5以上。同業より感応度が高い企業は直近業種5日の日中が下落なら売り、同業より低い企業は業種上昇で買い。感応度、業種5日、個社の3日窓、流動性で照合。','QV2は当年の営業CF悪化を埋める財務CF。売上を拡大するために社外資金が必要だった度合いを複数年から求める。'],
'BF05':['利益が少数年度に集中する株式の割引','連続5年度の経常利益を絶対値にして各年構成比の二乗和を求め、同じ会社の売上構成比二乗和を引く。利益の時間集中が同業より強い側は売り、弱い側は買い。集中差、直近利益符号、5日高安幅、業種比代金を照合。','H270は日次株価の歪度。本案は事業利益が少数年の特需に依存することに対する価格付け。'],
'BF06':['売上の拡大に対する現金運転余力の劣化','売上増加かつ直近営業CFは正の企業で、現金同等物/売上が年次5回のうち4期間で何回低下したかを計測。同業の低下頻度との差を逆向きに売買し、増収で営業資金が必要になる傾向を推定。低下頻度、最新増収率、5日日中、流動性で照合。','QC4の現金と営業CFの同業水準差は使わないが、現金余力の系統の拡張として扱う。']}
def setup():
    f,docs=load(FIELDS)
    def arr(k):return docs.pivot(index='doc_id',columns='year_offset',values=k).reindex(columns=[-4,-3,-2,-1,0])
    yrs=arr('fiscal_year');valid=(np.diff(yrs.to_numpy(),axis=1)==1).all(1)
    def vals(k):return arr(k).to_numpy()
    sales=vals('net_sales');profit=vals('ordinary_income');equity=vals('net_assets');assets=vals('total_assets')
    cf=vals('operating_cash_flow');fin=vals('financing_cash_flow');cash=vals('cash_and_equivalents')
    div=vals('dividend_per_share');eps=vals('basic_eps')
    sx=sales-sales.mean(1)[:,None];py=profit-profit.mean(1)[:,None];slope=(sx*py).sum(1)/(sx*sx).sum(1)
    corr2=(sx*py).sum(1)**2/((sx*sx).sum(1)*(py*py).sum(1));intercept=profit.mean(1)-slope*sales.mean(1)
    be=-intercept/slope;security=np.where((slope>0)&(intercept<0)&(corr2>=.5)&(sales>0).all(1),sales[:,-1]/be-1,np.nan)
    old=equity[:,:2].mean(1);new=equity[:,-2:].mean(1);growth=(new-old)/old
    prod=(profit[:,-2:].mean(1)-profit[:,:2].mean(1))/(new-old)-profit[:,:2].mean(1)/old
    prod=np.where((old>0)&(new>0)&(growth>=.05),prod,np.nan)
    de=np.diff(eps,axis=1);dd=np.diff(div,axis=1);hi=de>0;lo=de<0
    rat=np.where((div>0).all(1)&(eps>0).all(1)&hi.any(1)&lo.any(1),(hi&(dd>0)).sum(1)/hi.sum(1)-(lo&(dd<0)).sum(1)/lo.sum(1),np.nan)
    g=np.diff(sales,axis=1)/sales[:,:-1];capital=fin[:,1:]/assets[:,:-1]
    gx=g-g.mean(1)[:,None];cy=capital-capital.mean(1)[:,None];coef=(gx*cy).sum(1)/(gx*gx).sum(1)
    corr=(gx*cy).sum(1)/np.sqrt((gx*gx).sum(1)*(cy*cy).sum(1));coef=np.where((abs(corr)>=.5)&(sales>0).all(1)&(assets>0).all(1),coef,np.nan)
    hhi=(abs(profit)/abs(profit).sum(1)[:,None])**2-(sales/sales.sum(1)[:,None])**2
    decay=(np.diff(cash/sales,axis=1)<0).mean(1);decay=np.where(np.isfinite(cash).all(1)&(sales>0).all(1)&(g[:,-1]>0)&(cf[:,-1]>0),decay,np.nan)
    stats=pd.DataFrame(dict(break_even=security,fit=corr2,product=prod,growth=growth,ratchet=rat,eps_change=de[:,-1]/eps[:,-2],financing=coef,concentration=hhi.sum(1),profit=np.sign(profit[:,-1]),decay=decay,sales_change=g[:,-1]),index=yrs.index)
    return group(f[['entry','code','doc']].join(stats.where(valid[:,None]*np.ones(stats.shape,dtype=bool)),on='doc'))
def feature(x,book,k):
    if x.entry not in book:
        empty=np.full(len(x.codes),np.nan);return [empty]*5
    f=book[x.entry].reindex(x.codes);i=np.log1p(x.i[-5:]).sum(0);v=x.va[-1]/x.liq;sector=i-x.neutral(i)
    if k=='BF01':s=x.neutral(f.break_even.to_numpy());return s,s,f.fit,i,v
    if k=='BF02':return f['product'].to_numpy(),f['product'],f.growth,x.neutral(x.i[-1]),x.c[-1]
    if k=='BF03':s=x.neutral(f.ratchet.to_numpy());return s,s,f.eps_change,i,x.c[-1]
    if k=='BF04':
        c=x.neutral(f.financing.to_numpy());return np.where(c*sector<0,-c,0),c,sector,np.log(x.o[-3:]/x.c[-4:-1]).sum(0),x.liq
    if k=='BF05':
        c=x.neutral(f.concentration.to_numpy());return -c,c,f.profit,np.log(x.h[-5:]/x.l[-5:]).mean(0),x.neutral(np.log(v))
    c=x.neutral(f.decay.to_numpy());return -c,c,f.sales_change,i,x.liq
def run(keys):
    warnings.simplefilter('ignore',RuntimeWarning);m=prepare();book=setup();times=[]
    for k in keys:
        left=CUTOFF-now().timestamp()
        if left<0 or (times and left+60<max(times[-2:])*1.25):break
        start=time.monotonic();name,desc,old=RULES[k]
        mod=SimpleNamespace(__file__=__file__,RULES={k:[name,desc+MATCH+' 参照可能な比較例は2022年最初の適格日から。',old]},prepare=lambda mm:matching.Matched(mm,lambda x:feature(x,book,k)),signals=lambda x,e:{k:e.predict(x)})
        evaluate(m,'fundamental_'+k,mod);times.append(time.monotonic()-start)
if __name__=='__main__':run(sys.argv[1:] or list(RULES))
