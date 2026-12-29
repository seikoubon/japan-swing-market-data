"""Compare disclosure choices using first-published comparable fiscal-year statements."""
import numpy as np
import pandas as pd
from pit import Events, read
from engine import OUT, save

RULES = {
    'JG01': ['次期業績予想を一斉に控えた企業の不確実性',
             '日本基準連結の初回本決算。過去2回とも次期売上・営業利益・純利益を全て掲載し、最新回には3項目全てが欠損する場合を予想保留の代理とする。正反対の2期全保留から3項目そろって再開なら買い、保留なら売り。最新本決算の総資産に対する営業利益の絶対値順。公表の翌市場日を置き15日。',
             'Z4は公表された点予想の偏り、T2は発表予定公表。決算そのものは公表された時の次期予想掲載の変化。明示的な非開示理由は未確認。'],
    'JG02': ['売上は示すが来期利益を示さない時の評価',
             '日本基準連結の初回本決算で売上の次期予想は正、最新実績と前年度実績の売上・利益が利用可能。前の2回は売上と営業・経常利益の次期予想が掲載されたのに最新は利益2項目のみ欠損なら売り。反対に2回続けて売上のみから利益両項目の掲載に戻れば買い。次期売上と実績売上の差の絶対比順、公開後15日。',
             'JG01と共通する次期予想の開示選択。最新の売上予想が残る部分保留のケース。'],
    'JG03': ['ゼロ利益目標の直上・直下で非対称になる価格形成',
             '来期売上が正で来期営業利益率は±2%以内の非ゼロ、今期実績営業利益率は来期と同じ符号、かつ絶対値2%以内。前年・前々年の本決算から見た来期営業利益率がともに±4%以上であり、利益率が損益ゼロ付近へ移った時だけ継続の符号へ。利益率のゼロまでの距離が小さい順、発表後15日。',
             'Y5は黒字転換と価格の乖離。ここでは赤字・黒字それぞれのまま、今期・来期がゼロ利益目標のどちらの側で定着するか。'],
    'JG04': ['経営が売上計画だけを据え置いてコスト見通しを改定',
             '同じ会計期間の2Q・3Qにおいて予想売上の変化1%以内。営業利益の改定が年間売上の1ポイント以上、前年同期と比較した直近単独四半期の費用率変化（売上−営業利益）/売上が改定利益と反対符号なら改定方向、同符号なら逆。費用率が動かなければ見送り。公開後10日。',
             'B3は営業外利益、QN2は年次営業CF。営業費用の新しい実績と、売上の変更を伴わない通期費用改定の一致。ただし費用の吸収という観点でCA03の関連案。']
}
FAMILIES = {'JG01':'次期会社予想の掲載を選択する際の情報量','JG02':'次期会社予想の掲載を選択する際の情報量',
            'JG04':'既存の営業費用変化と業績の再評価'}
EXTENSIONS = frozenset({'JG04'})

def prepare(market):
    numeric = ['Sales','OP','TA','NxFSales','NxFOP','NxFOdP','NxFNp','FSales','FOP']
    cols=['Code','DocType','CurPerType','CurFYSt','CurFYEn','CurPerEn','DiscDate','DiscTime','DiscNo','NxtFYSt','NxtFYEn']+numeric
    f=read('financials',','.join(cols))
    f=f[f.DocType.str.endswith('FinancialStatements_Consolidated_JP',na=False)&f.DiscTime.notna()&(f.DiscDate>=f.CurPerEn)].copy()
    for col in numeric:
        f[col]=pd.to_numeric(f[col],errors='coerce')
    f=f.sort_values(['DiscDate','DiscTime','DiscNo']).drop_duplicates(['Code','CurFYSt','CurPerType'])
    a=f[f.CurPerType=='FY'].sort_values(['Code','CurFYEn']).copy()
    one=a.groupby('Code').shift()
    two=a.groupby('Code').shift(2)
    continuity=(a.CurFYSt-one.CurFYEn).dt.days.eq(1)&(one.CurFYSt-two.CurFYEn).dt.days.eq(1)&(two.DiscDate<one.DiscDate)&(one.DiscDate<a.DiscDate)
    for z in (a,one,two):
        continuity &= (z.CurFYEn-z.CurFYSt).dt.days.between(345,380)
    recent=continuity&(a.TA>0)&(a.Sales>0)&a.OP.notna()&one.OP.notna()
    quarter=['NxFSales','NxFOP','NxFNp']
    present=[z[quarter].notna().all(1) for z in (a,one,two)]
    absent=[z[quarter].isna().all(1) for z in (a,one,two)]
    adj=(a.NxtFYSt-a.CurFYEn).dt.days.eq(1)&(a.NxtFYEn-a.NxtFYSt).dt.days.between(345,380)
    size=(a.OP/a.TA).abs()
    a['JG01']=np.where(recent&present[1]&present[2]&absent[0],-size,
                        np.where(recent&present[0]&absent[1]&absent[2]&adj,size,np.nan))
    all_sale=(a.NxFSales>0)&(one.NxFSales>0)&(two.NxFSales>0)
    pair=['NxFOP','NxFOdP']
    before=[z[pair].notna().all(1) for z in (a,one,two)]
    withheld=[z[pair].isna().all(1) for z in (a,one,two)]
    top=(a.NxFSales/a.Sales-1).abs()
    a['JG02']=np.where(recent&adj&all_sale&before[1]&before[2]&withheld[0],-top,
                        np.where(recent&adj&all_sale&before[0]&withheld[1]&withheld[2],top,np.nan))
    relative=a.NxFOP/a.NxFSales.where(a.NxFSales>0)
    own=a.OP/a.Sales
    oldrate=one.NxFOP/one.NxFSales.where(one.NxFSales>0)
    old2rate=two.NxFOP/two.NxFSales.where(two.NxFSales>0)
    a['JG03']=np.where(recent&adj&(abs(relative)<=.02)&(abs(own)<=.02)&(own*relative>0)&(abs(oldrate)>=.04)&(abs(old2rate)>=.04),
                       np.sign(relative)*(.02000001-abs(relative)),np.nan)
    f['ord']=f.CurPerType.map({'1Q':1,'2Q':2,'3Q':3,'FY':4})
    f.sort_values(['Code','CurFYSt','ord'],inplace=True)
    old=f.groupby(['Code','CurFYSt']).shift()
    sequential=f.ord==old.ord+1
    f['sales_quarter']=(f.Sales-old.Sales).where(sequential&(old.DiscDate<f.DiscDate)&((f.CurPerEn-old.CurPerEn).dt.days.between(70,110)))
    f['op_quarter']=f.OP-old.OP
    f['forecast_delta']=((f.FOP-old.FOP)/old.FSales).where(sequential & (old.FSales>0)&((f.FSales/old.FSales-1).abs()<=.01))
    f=f[f.ord.isin([2,3])].copy()
    f['cost']=1-f.op_quarter/f.sales_quarter.where(f.sales_quarter>0)
    previous=f.groupby(['Code','ord']).shift()
    yrs=(f.CurFYSt-previous.CurFYSt).dt.days.between(345,385)&(previous.DiscDate<f.DiscDate)
    change=f.cost-previous.cost
    f['JG04']=np.where(yrs &(abs(f.forecast_delta)>=.01)&(change!=0),-np.sign(change)*abs(f.forecast_delta),np.nan)
    tables={k: (f if k=='JG04' else a) for k in RULES}
    save(OUT/'forecast-choices-events.json', {k:int(z[k].notna().sum()) for k,z in tables.items()})
    return {k: Events(z[['Code','DiscDate',k]].rename(columns={k:'score'})) for k,z in tables.items()}

def signals(day, events):
    return {k:e.get(day,10 if k=='JG04' else 15) for k,e in events.items()}
