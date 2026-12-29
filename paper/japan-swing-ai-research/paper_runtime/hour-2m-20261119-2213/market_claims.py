"""Fundamental price anchors calculated from information available before the order day."""
import numpy as np
import pandas as pd
from engine import OUT,base,save
from annual import load,group
SLOTS=(3,3)
RULES={
'VM01':['負債全額を差し引いた現金が支える株価の下限','直近年次の現金同等物から負債総額（総資産−純資産）を引く。正の残額/前日推定時価総額が25%以上で営業CFもプラス。5日日中が同業に負けた場合にのみ買い。反対側は現金残余プラスだが同10%未満で営業CFが負かつ同業に勝った場合に売り。カバー率または10%からの不足幅で順位。推定時価総額は年次発行済株数×前日終値。','QC4は現金補充と保有水準の相対差。負債を全額現金で払った残りを市場でいくらで買うかという清算価値仮説。'],
'VM02':['株価が要求する永続成長率と内部資金で続けられる成長率','単純な残余利益モデル。要求収益率8%を共通固定、最新ROEが8%超でPBRが1.25超、理論上の逆算成長率が−20%～8%未満。g市場=(PBR×8%−ROE)/(PBR−1)。3年の各年のROE×(1−配当/EPS)の中央値が市場gより2ポイント以上高ければ買い、低ければ売り。その差順。正のEPS、配当/EPSは0～1とし、欠損を除く。','前回QV1は売上倍率が同じ同業のCF利回り差。ここでは株価が要求する残余利益成長と内部留保による成長能力を照合。'],
'VM03':['事業を成長させずに得る利益で株価と純資産をともに超えられるか','直近5年の連続比較で正のEPS、発行済株数の毎年の変化5%以内。同じ年次書類の5年中央値EPS/8%を無成長の利益価値とする。前日終値が利益価値と直近BPSの両方より20%以上安ければ買い、両方より20%以上高ければ売り。近い方からの対数距離順。','VM02と同じ利益価値・純資産の整合性という系統。無成長の二つの基準との距離を用いる。'],
'VM04':['負債控除後の現金余力が縮小期の営業赤字を何年吸収できるか','年次営業CFが2年とも負、売上が減少。負債控除後に現金が残る会社で、残余現金/最近2年の平均営業CF流出が3年以上かつ残余現金/推定時価総額が20%以上なら買い。1年未満かつ同10%未満なら売り。余命年数または1年までの不足順。実際の清算価格・債務期限・継続予測は不明。','VM01と共通する負債控除後の現金下限に、過去の営業赤字で減る速度を加えた同系統。']}
def prepare(m):
    keys=['cash_and_equivalents','total_assets','net_assets','net_assets_per_share','total_issued_shares','roe','basic_eps','dividend_per_share','operating_cash_flow','net_sales']
    f,docs=load(keys)
    def pivot(k):return docs.pivot(index='doc_id',columns='year_offset',values=k).reindex(columns=range(-4,1))
    years=pivot('fiscal_year');regular3=(np.diff(years.to_numpy()[:,-3:],axis=1)==1).all(1);regular5=(np.diff(years.to_numpy(),axis=1)==1).all(1)
    roe=pivot('roe').to_numpy()[:,-3:];eps=pivot('basic_eps').to_numpy();div=pivot('dividend_per_share').to_numpy()[:,-3:];payout=div/eps[:,-3:]
    g=np.median(roe*(1-payout),axis=1)
    good=regular3&(eps[:,-3:]>0).all(1)&(payout>=0).all(1)&(payout<=1).all(1)&np.isfinite(roe).all(1)
    shares=pivot('total_issued_shares').to_numpy();stable=(shares>0).all(1)&(abs(shares[:,1:]/shares[:,:-1]-1)<=.05).all(1)
    stats=pd.DataFrame(dict(sustainable=np.where(good,g,np.nan),power=np.where(regular5&stable&(eps>0).all(1),np.median(eps,axis=1)/.08,np.nan)),index=years.index)
    f=f.join(stats,on='doc');flags=np.load(base.FLAGS,allow_pickle=False);cal=flags['dates'];codes=flags['codes'];b=np.memmap(base.CACHE/'bars.bin',mode='r',dtype=base.BAR,shape=(len(cal),len(codes)))
    ids=pd.Index(codes).get_indexer(f.code);assert (ids>=0).all()
    pos=cal.searchsorted(f.period_end.dt.strftime('%Y-%m-%d'),side='right')-1;last=cal.searchsorted(f.entry)-1
    assert (pos<=last).all() and pos.min()>=0
    jumps=np.cumsum((b['f']>0)&(b['f']!=1),axis=0,dtype=np.int16)
    safe=(b['ep'][pos,ids]>0)&(b['ep'][pos,ids]==b['ep'][last,ids])&(jumps[pos,ids]==jumps[last,ids])
    save(OUT/'market-claims-guards.json',dict(annual_issuer_days=len(f),same_interval_without_observed_split=int(safe.sum()),rate_pct=8,limitation='株数は最新利用可能な年次発行済数。後発の増減資・自己株控除との差は残り得る。期末以後の上場区間と分割を照合。'))
    return group(f[safe])
def signals(x,g):
    f=g[x.entry].reindex(x.codes);price=x.c[-1];equity=f.net_assets;assets=f.total_assets;net=f.cash_and_equivalents-(assets-equity)
    cap=f.total_issued_shares*price;cover=(net/cap).where((cap>0)&(assets>=equity)&(equity>0)&(net>0))
    rel=x.neutral(np.log1p(x.i[-5:]).sum(0));cf=f.operating_cash_flow
    one=np.where((cover>=.25)&(cf>0)&(rel<0),cover,np.where((cover<.1)&(cf<0)&(rel>0),cover-.1,np.nan))
    bps=f.net_assets_per_share.where(f.net_assets_per_share>0);pb=price/bps
    implied=((pb*.08-f.roe)/(pb-1)).where((pb>1.25)&(f.roe>.08));delta=f.sustainable-implied
    two=np.where((implied>=-.2)&(implied<.08)&(abs(delta)>=.02),delta,np.nan)
    a=np.log(f.power/price);b=np.log(bps/price);three=np.where((a>=-np.log(.8))&(b>=-np.log(.8)),np.minimum(a,b),np.where((a<=-np.log(1.2))&(b<=-np.log(1.2)),np.maximum(a,b),np.nan))
    runway=net/(-(cf+f.previous_operating_cash_flow)/2);contract=(cf<0)&(f.previous_operating_cash_flow<0)&(f.net_sales<f.previous_net_sales)
    four=np.where(contract&(runway>=3)&(cover>=.2),runway,np.where(contract&(runway<1)&(cover<.1),runway-1,np.nan))
    return dict(VM01=one,VM02=two,VM03=three,VM04=four)
