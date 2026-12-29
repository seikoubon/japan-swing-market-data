"""Use fixed public cash dates with within-name, same-offset historical placebo controls."""
import numpy as np
import pandas as pd
from engine import OUT,base,save
from annual import load,group
RULES={
'PM01':['公的年金受取日前後の小口株の現物需給','偶数月15日（休日は直前の市場日）から5市場日以内。前年から同じ日付規則の奇数月を対照とする。昨日の100株終値が15万円以下の株に制限。過去の当該株の日中反応が入金月と対照で安定して違う場合の方向。個別の受給者の売買は観測しない。','S239は賞与月の中旬。実施日が法定周期で分かる家計収入と入金のない月を分ける。'],
'PM02':['家計入金日の小売・サービス株の価格形成','PM01と同じ支払日と奇数月の対照。小売・サービス・食料品の株で、支払日前5日間に対市場日中が負なら過去の正の入金月効果を買い、正なら負の効果を売る。支払いに基づく消費を先に見積もる向きの代理。','PM01と同じ支払サイクルの別経路で同系統。実購買は未観測。'],
'PM03':['源泉納付日前後の企業の流動性負担','一般の源泉所得税納期限である毎月10日（休日なら次の市場日）の前2日～後2日と、その5営業日前の同曜日付近を比較。最新公表年次の現金/資産が業種中央値より低く、営業CF/資産も同業以下の株に限定。現金が外に出る前後で株主の企業評価が過去一貫して異なる方向。個社の納付額や納期特例は未確認。','X2は月内受渡、Y4は決算期の資金。所得税の預り金を納める月中の共通期日への株価反応。']}
COMMON=' 同一オフセットの過去直近最大18回。各イベントと対照の個社対市場日中収益差を7回以上比較し、古い半分と新しい半分の双方で有効3回以上、中央値の符号が揃い、全体の2/3以上で同符号の株だけ。翌日価格を使う過去日はいずれも判定引けまで、同一上場区間・分割日は除く。弱い半分の中央値絶対値順。'
RULES={k:[v[0],v[1]+COMMON,v[2]] for k,v in RULES.items()}
def prepare(m):
    f,_=load(['cash_and_equivalents','total_assets','operating_cash_flow']);book=group(f)
    z=np.load(base.FLAGS,allow_pickle=False);cal=z['dates'];names=z['codes']
    b=np.memmap(base.CACHE/'bars.bin',mode='r',dtype=base.BAR,shape=(len(cal),len(names)))
    valid=(b['ok']==1)&(b['r']==0)&(b['f']==1)&(b['v']>0)&(b['o']>0)&(b['c']>0)
    ret=np.where(valid,np.log(b['c']/b['o']),np.nan).astype('f');ret-=np.nanmedian(ret,axis=1)[:,None]
    pr=[];tax=[]
    for year in range(2017,2024):
        for month in range(1,13):
            k=f'{year}-{month:02d}';mid=cal.searchsorted(k+'-15',side='right')-1;ten=cal.searchsorted(k+'-10')
            if ten-7>=0 and ten+2<len(cal):tax.append((ten,ten-5))
            if month%2:
                odd=mid
            elif odd>0 and mid<len(cal):pr.append((mid,odd))
    save(OUT/'scheduled-cash-dates.json',dict(source_pension='https://www.nenkin.go.jp/section/faq/jukyu/uketori/uketori/shiharaiduki/20140421-01.html',source_tax='https://www.nta.go.jp/publication/pamph/gensen/shikata_r03/pdf/02.pdf',calendar='既存の東証市場日で銀行営業日を近似。',pension_2022_23=[str(cal[a]) for a,b in pr if cal[a]>='2022-01-01'],tax_2022_23=[str(cal[a]) for a,b in tax if cal[a]>='2022-01-01']))
    return cal,ret,b['ep'],book,np.array(pr),np.array(tax)
def estimate(x,info,kind):
    cal,ret,ep,book,pr,tax=info;t=cal.searchsorted(x.entry);ids=x.ids;anchors=pr if kind=='p' else tax;lb,ub=(0,4) if kind=='p' else (-2,2)
    possible=np.flatnonzero((t-anchors[:,0]>=lb)&(t-anchors[:,0]<=ub))
    if not len(possible):return np.zeros(len(ids)),None
    j=possible[-1];offset=t-anchors[j,0]
    dates=anchors[max(0,j-18):j]+offset
    if len(dates)<7:return np.zeros(len(ids)),None
    a,b=dates.T;assert max(a.max(),b.max())<t
    value=ret[np.ix_(a,ids)]-ret[np.ix_(b,ids)]
    ok=(ep[np.ix_(a,ids)]==ep[t-1,ids])&(ep[np.ix_(b,ids)]==ep[t-1,ids]);value=np.where(ok,value,np.nan)
    h=len(value)//2;u=np.nanmedian(value[:h],axis=0);v=np.nanmedian(value[h:],axis=0);count=np.isfinite(value).sum(0)
    valid=(count>=7)&(np.isfinite(value[:h]).sum(0)>=3)&(np.isfinite(value[h:]).sum(0)>=3)&(u*v>0)&((np.sign(value)==np.sign(u)).sum(0)>=2*count/3)
    return np.where(valid,np.sign(u)*np.minimum(abs(u),abs(v)),0),t-anchors[j,0]
def signals(x,a):
    pr,offset=estimate(x,a,'p');tx,_=estimate(x,a,'t');f=a[3][x.entry].reindex(x.codes);size=f.total_assets.where(f.total_assets>0)
    eligible=(x.neutral((f.cash_and_equivalents/size).to_numpy())<0)&(x.neutral((f.operating_cash_flow/size).to_numpy())<=0)
    momentum=np.zeros(len(pr))
    if offset is not None:
        q=x.i[-(5+offset):len(x.i)-offset] if offset else x.i[-5:]
        v=np.log1p(q).sum(0);momentum=v-np.median(v)
    return dict(PM01=np.where(x.c[-1]<=1500,pr,0),PM02=np.where(np.isin(x.sec,['小売業','サービス業','食料品'])&(momentum*pr<0),pr,0),PM03=np.where(eligible,tx,0))
