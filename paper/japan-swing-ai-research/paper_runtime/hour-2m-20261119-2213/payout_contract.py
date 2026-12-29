"""Separate temporary payouts from a stable shareholder-equity dividend policy proxy."""
import numpy as np
import pandas as pd
from engine import OUT,save
from pit import read,Events
RULES={
'PA01':['一時的な配当の跳ねが実績利回りに残る期間','同一社・同じ会計範囲の日本基準年次短信で、過去2年の配当は正で互いの差が15%以内。今回1株配当が過去2年中央値から上下30%以上外れ、同時に明示した次期予想配当が以前の中央値の10%以内に戻ったら、実績に残る異常な増配を売り、異常な減配を買う。発行済株数の各年変化は5%以内。予想と最新実績の比率差順、1市場日待って20日。特別配当や記念配当の名目自体は未取得。','J5は高配当株への回転、H171は無配からの開始。発表済みの次期見通しが元の水準を明示する一時配当の表示効果。'],
'PA02':['利益配当性向より自己資本配当率を維持する会社','連続3年の正のEPS・BPS・1株配当。配当/BPSの変動係数が10%以下かつ配当/EPSの半分未満の企業で、最新の次期予想EPSが当期と15%以上違う。過去中央値の配当/BPSを最新BPSに掛けた配当額と、配当/EPS中央値を次期EPSに掛けた配当額を比較。公表予想が前者に10%以内、後者に20%以上離れた場合に差の向きへ。1日待って20日。公式の配当政策の採用は未確認。','BF03やH172の配当下方硬直性の拡張。純資産基準に沿う額かを比較する。']}
def prepare(m):
    q=read('financials','Code,DiscDate,DiscTime,DiscNo,DocType,CurFYSt,CurFYEn,NxtFYSt,NxtFYEn,DivAnn,NxFDivAnn,NxFEPS,EPS,BPS,ShOutFY')
    q=q[q.DocType.isin(['FYFinancialStatements_Consolidated_JP','FYFinancialStatements_NonConsolidated_JP'])&q.DiscTime.notna()&(q.DiscDate>=q.CurFYEn)].copy()
    q=q.sort_values(['DiscDate','DiscTime','DiscNo']).drop_duplicates(['Code','CurFYEn','DocType'])
    q=q.drop_duplicates(['Code','CurFYEn'],keep=False).sort_values(['Code','CurFYEn'])
    for k in ['DivAnn','NxFDivAnn','NxFEPS','EPS','BPS','ShOutFY']:q[k]=pd.to_numeric(q[k],errors='coerce')
    g=q.groupby('Code');one=g.shift(1);two=g.shift(2)
    valid=(q.DocType==one.DocType)&(q.DocType==two.DocType)&(q.CurFYSt-one.CurFYEn).dt.days.eq(1)&(one.CurFYSt-two.CurFYEn).dt.days.eq(1)&(q.NxtFYSt-q.CurFYEn).dt.days.eq(1)
    for f in [q,one,two]:valid&=(f.CurFYEn-f.CurFYSt).dt.days.between(345,380)&(f.ShOutFY>0)
    valid&=(q.NxtFYEn-q.NxtFYSt).dt.days.between(345,380)&(one.DiscDate<q.DiscDate)&(two.DiscDate<one.DiscDate)&((q.ShOutFY/one.ShOutFY-1).abs()<=.05)&((one.ShOutFY/two.ShOutFY-1).abs()<=.05)
    med=(one.DivAnn+two.DivAnn)/2;hist=(one.DivAnn/two.DivAnn-1).abs()
    spike=q.DivAnn/med-1;reset=q.NxFDivAnn/med-1
    q['PA01']=((q.NxFDivAnn-q.DivAnn)/med).where(valid&(one.DivAnn>0)&(two.DivAnn>0)&(q.DivAnn>=0)&(hist<=.15)&(abs(spike)>=.30)&(abs(reset)<=.10))
    div=np.stack([two.DivAnn,one.DivAnn,q.DivAnn]);bps=np.stack([two.BPS,one.BPS,q.BPS]);earn=np.stack([two.EPS,one.EPS,q.EPS])
    equity=div/bps;payout=div/earn;eqcv=equity.std(0)/equity.mean(0);paycv=payout.std(0)/payout.mean(0);a=np.median(equity,0)*q.BPS;b=np.median(payout,0)*q.NxFEPS
    q['PA02']=((a-b)/q.DivAnn).where(valid&(div>0).all(0)&(earn>0).all(0)&(bps>0).all(0)&(q.NxFEPS>0)&(eqcv<=.1)&(eqcv<paycv/2)&((q.NxFEPS/q.EPS-1).abs()>=.15)&((q.NxFDivAnn/a-1).abs()<=.1)&((q.NxFDivAnn/b-1).abs()>=.2))
    save(OUT/'payout-source-events.json',dict(agency='J-Quants 初回決算短信。株式分割等は期末株数比で近似。',events={k:int(q[k].notna().sum()) for k in RULES}))
    return {k:Events(q[['Code','DiscDate',k]].rename(columns={k:'score'})) for k in RULES}
def signals(x,events):return {k:e.get(x,20) for k,e in events.items()}
