"""Separately match investor-flow composition at the same post-publication offset."""
import json
import numpy as np
import pandas as pd
from engine import R,OUT,base,sha,save
RULES={
'WF01':['営業日数によって反転する投資家の売買活発度','外国人の週次総額と営業日あたり総額の先週比が逆方向。休日の長短により額面と日率の印象が逆の週を選び、本当の日率変化の向きの過去反応を使う。','I2は主体間の総額シェア。休日数による週次集計の錯覚を単独で抽出。'],
'WF02':['海外投資家が買いを引く時と売りを増やす時の違い','外国人の純買率の絶対値が2%以上。週当たり営業日で割った買額・売額の各々を直前8週中央値と比較。買い越しのうち買い増要因と売り手不在要因、売り越しのうち売り増と買い手不在を区別。強い側の参加増加−弱い側の参加低下の対数差に純額の符号を掛けて分類。','H229は海外純額の方向。本案はその方向を揃えて能動的な注文増と逆側の注文欠如を比較。'],
'WF03':['委託の売買が片側に偏った時の自己勘定の流動性供給','主体別の委託売りの構成比二乗和と委託買いの構成比二乗和の差を測る。どちらかに集中し自己勘定の売買総額/全体総額が前8週中央値超の週、集中側の方向を分類。','I1は個人現金の純額集中。売り側と買い側を別母数として構成の非対称と自己の参加を捉える。'],
'WF04':['個人が同じ純額を一週でまとめるか数週に分けるか','連続4週の個人現金の純買額の合計が正または負で、直近2週は同方向。直近1週の絶対純額が4週の絶対純額合計の半分を超えるか、4分の1未満かで集中度を区別し、4週純額の向きに対する発注の集中・分散として推定。','I1は同じ週の主体間集中。複数週で同じ主体の発注が前後に分かれる研究。'],
'WF05':['法人2群の現物需給を金融部門が吸収しなくなった週','事業法人・その他法人の合算純額と、銀行・保険・その他金融の合算が2週続けて反対方向。法人側の純額変化と金融側が吸収した絶対額の変化が逆方向なら、吸収の不足・回復を法人の売買方向に合わせて分類。','D3は法人2群の対立、D5は部門間の票数。本案は資金吸収の変化だが、主体間移転の関連案として保守的に扱う。']}
COMMON=' 公表済み原本に時刻照合のある週のみ。公表後1市場日を待った次の4寄り。直近156公表内で同じ経過日、同じ純額方向（WF02/04/05のみ）、分類値正負を比較。同方向の絶対分類値上位12週と、事前市場5日騰落および全体の1日当たり総額が最も近い逆方向週を重複なく対応、距離1以内・最低5組。各社の対市場翌日日中差の中央値と、組の2/3以上の符号一致を求める。'
RULES={k:[v[0],v[1]+COMMON,v[2]] for k,v in RULES.items()}
def prepare(m):
    p=R/'investor-flow-source-audit-20261119/usable.json';f=pd.DataFrame(json.loads(p.read_bytes())).sort_values('publication').reset_index(drop=True)
    assert (f.end<f.publication).all() and f.metadata_no_later_than_publication.all()
    cal=np.load(base.FLAGS,allow_pickle=False)['dates'];names=m.codes;assert cal[-1]=='2023-12-29'
    b=np.memmap(base.CACHE/'bars.bin',mode='r',dtype=base.BAR,shape=(len(cal),len(names)))
    n=cal.searchsorted(f.end.to_numpy(),side='right')-cal.searchsorted(f.start.to_numpy());n=pd.Series(np.where(n>0,n,np.nan))
    adj=pd.to_datetime(f.end).diff().dt.days.between(5,9)
    gross=f.FrgnTot;raw=np.log(gross/gross.shift());per=np.log((gross/n)/(gross/n).shift())
    rate=f.FrgnBal/f.FrgnTot;buy=f.FrgnBuy/n;sell=f.FrgnSell/n
    br=np.log(buy/buy.shift().rolling(8).median());sr=np.log(sell/sell.shift().rolling(8).median())
    participants=['IndCash','IndMargin','Frgn','SecCo','InvTr','BusCo','OthCo','InsCo','Bank','TrstBnk','OthFin']
    def hhi(side):
        z=f[[k+side for k in participants]];return z.div(z.sum(1),axis=0).pow(2).sum(1)
    concentration=hhi('Buy')-hhi('Sell');marketshare=f.PropTot/f.TotTot
    ind=f.IndCashBal;balance=ind.rolling(4).sum();fraction=ind.abs()/ind.abs().rolling(4).sum()
    corp=f.BusCoBal+f.OthCoBal;fin=f.BankBal+f.InsCoBal+f.OthFinBal
    active=corp.abs().diff();capacity=fin.abs().diff();roles=(corp*fin<0)&(corp.shift()*fin.shift()<0)&(corp*corp.shift()>0)
    direction=np.sign(corp)
    scores=[per.where((per*raw<0)&adj),(np.sign(rate)*(br+sr)).where(rate.abs()>=.02),concentration.where(marketshare>marketshare.shift().rolling(8).median()),
       (np.sign(balance)*(fraction-.375)).where(((fraction>.5)|(fraction<.25))&(ind*ind.shift()>0)&(ind*balance>0)&(adj.rolling(3).sum()==3)),
       (direction*(active-capacity)/f.TotTot).where((active*capacity<0)&roles&adj)]
    buckets=[np.ones(len(f)),np.sign(rate),np.ones(len(f)),np.sign(balance),direction]
    # The broad market itself is the previously available median of valid stocks at each close.
    ok=(b['ep']>0)&(b['ok']==1)&(b['r']==0)&(b['f']==1)&(b['v']>0)&(b['o']>0)&(b['c']>0)
    rr=np.where(ok,np.log(b['c']/b['o']),np.nan).astype('f');market=np.nanmedian(rr,axis=1);rr-=market[:,None]
    before=cal.searchsorted(f.publication.to_numpy())-1;trend=pd.Series(market).rolling(5).sum().to_numpy()[np.maximum(before,0)]
    first=cal.searchsorted(f.publication.to_numpy(),side='right')+1
    save(OUT/'weekly-source.json',dict(input=str(p),sha=sha(p),sample_end=str(cal[-1])))
    return cal,first,np.stack(scores),np.stack(buckets),trend,np.log(f.TotTot/n).to_numpy(),b['ep'],rr
def signals(x,a):
    cal,first,scores,buckets,trend,turn,ep,ret=a;t=cal.searchsorted(x.entry);j=first.searchsorted(t,side='right')-1;offset=t-first[j];out={k:np.zeros(len(x.ids)) for k in RULES}
    if j<0 or not 0<=offset<4:return out
    old=np.arange(max(0,j-156),j);old=old[(first[old]+offset<t)&np.isfinite(trend[old])&np.isfinite(turn[old])]
    for k,s,buck in zip(RULES,scores,buckets):
        if not np.isfinite(s[j]) or s[j]==0:continue
        valid=old[buck[old]==buck[j]];one=valid[s[valid]*s[j]>0];two=valid[s[valid]*s[j]<0].tolist();pairs=[]
        for h in one[np.argsort(-abs(s[one]),kind='stable')[:12]]:
            if not two:break
            v=np.array(two);d=((turn[v]-turn[h])/.5)**2+((trend[v]-trend[h])/.05)**2;idx=np.argmin(d)
            if d[idx]<=1:pairs.append((first[h]+offset,first[v[idx]]+offset));two.pop(idx)
        if len(pairs)<5:continue
        u,v=np.array(pairs).T;ids=x.ids;delta=ret[np.ix_(u,ids)]-ret[np.ix_(v,ids)]
        delta=np.where((ep[np.ix_(u,ids)]==ep[t-1,ids])&(ep[np.ix_(v,ids)]==ep[t-1,ids]),delta,np.nan);n=np.isfinite(delta).sum(0);s0=np.nanmedian(delta,axis=0)
        out[k]=np.where((n>=5)&((np.sign(delta)==np.sign(s0)).sum(0)>=2*n/3),s0,np.nan)
    return out
