"""Use first-published cumulative statements to isolate comparable standalone quarters."""
import numpy as np
import pandas as pd
from engine import OUT,base,save
from pit import read,Events
RULES={
'CA01':['稼働日数を揃えると増収・減収が逆転する四半期','日本基準の連結短信から単独四半期売上を復元。前年同じ四半期と金額の伸び、東京市場営業日あたりの伸びの符号が逆なら日率方向に売買。営業日は企業の営業日の代理。日率変化の絶対値順、公表の翌市場日を置いて10日。','WF01は週次の主体別売買を営業日数で調整。本案は企業売上の稼働日数錯覚。日数による集計と日率の違いという新規系統をWF01と共通に数える。'],
'CA02':['休日の多い四半期に生じる個人消費業の売上の錯覚','同じ単独四半期の前年と比較し、東京市場の休場日あたりの売上と売上総額の増減が逆。小売・陸運・サービスだけで、休場日あたりの成長率順に10日売買。休日売上明細はなく全売上を休日数で割る季節性代理。','CA01と共通する暦・営業日数による売上解釈。'],
'CA03':['日数差だけでは説明しにくい事業費用の増減','営業利益が両期正。前年の売上を両期の市場営業日比、前年の営業費用（売上−営業利益）を全暦日比で今期相当へ換算。営業利益の額面の前年増減と、今期実績−この二つから作る基準利益の符号が逆なら後者方向、差/今期売上の絶対値順。公表後10日。','CA01と同じ期間差による比較のゆがみ。人件費などの固定費が暦日で発生するとみる近似。'],
'CA04':['四半期をまたいで解消する売上の前倒し・後ずれ','前年対応の確定した2つの隣接四半期で、売上の前年対数変化が逆方向かつ各5%以上。半年合計の前年変化が2%未満なら足元の増減を一時的な売上計上のずれとみて逆方向。最も新しい四半期の変化絶対値順、公表後10日。計上時期の直接確認はない。','F2は予想の上期・下期偏重。実績の隣接四半期で相殺される売上の反動。']}
def prepare(m):
    d=read('financials','Code,DiscDate,DiscTime,DiscNo,DocType,CurFYSt,CurPerSt,CurPerEn,CurPerType,Sales,OP')
    d=d[d.DocType.str.endswith('FinancialStatements_Consolidated_JP',na=False)&d.DiscTime.notna()&(d.CurPerSt==d.CurFYSt)&(d.CurPerEn<=d.DiscDate)].copy()
    d['order']=d.CurPerType.map({'1Q':1,'2Q':2,'3Q':3,'FY':4})
    d=d.dropna(subset=['order']).sort_values(['DiscDate','DiscTime','DiscNo']).drop_duplicates(['Code','CurFYSt','order'])
    d.sort_values(['Code','CurFYSt','order'],inplace=True);prev=d.groupby(['Code','CurFYSt']).shift()
    initial=d.order.eq(1);ok=initial|((prev.order+1==d.order)&(prev.DiscDate<d.DiscDate))
    d['begin']=d.CurFYSt.where(initial,prev.CurPerEn+pd.Timedelta(days=1))
    for col in ['Sales','OP']:
        d[col]=pd.to_numeric(d[col],errors='coerce');old=pd.to_numeric(prev[col],errors='coerce');d[col]=d[col].where(initial,d[col]-old)
    d['n']=(d.CurPerEn-d.begin).dt.days+1
    d=d[ok&d.n.between(70,112)&(d.Sales>0)].sort_values(['Code','CurPerEn','DiscDate']).copy()
    cal=np.load(base.FLAGS,allow_pickle=False)['dates'];d['bd']=cal.searchsorted(d.CurPerEn.dt.strftime('%Y-%m-%d'),side='right')-cal.searchsorted(d.begin.dt.strftime('%Y-%m-%d'))
    d['off']=d.n-d.bd;peer=d.groupby(['Code','order']).shift()
    similar=(d.CurPerEn-peer.CurPerEn).dt.days.between(345,385)&(peer.DiscDate<d.DiscDate)&(peer.bd>0)&(d.bd>0)
    change=np.log(d.Sales/peer.Sales);business=change-np.log(d.bd/peer.bd);closed=change-np.log(d.off/peer.off)
    d['CA01']=business.where(similar&(business*change<0));d['CA02']=closed.where(similar&(closed*change<0)&(d.off>=15)&(peer.off>=15))
    raw=d.OP-peer.OP;ref=peer.Sales*d.bd/peer.bd-(peer.Sales-peer.OP)*d.n/peer.n;delta=(d.OP-ref)/d.Sales
    d['CA03']=delta.where(similar&(raw*delta<0)&(d.OP>0)&(peer.OP>0)&(peer.Sales>peer.OP))
    d['change']=change.where(similar);d['base']=peer.Sales.where(similar);p=d.groupby('Code').shift();half=np.log((d.Sales+p.Sales)/(d.base+p.base))
    adjacent=(d.begin-p.CurPerEn).dt.days.eq(1)&(p.DiscDate<d.DiscDate)
    d['CA04']=(-change).where(adjacent&similar&(abs(half)<.02)&(p.change*change<0)&(abs(change)>=.05)&(abs(p.change)>=.05))
    save(OUT/'calendar-account-events.json',dict(first_usable_quarters=len(d),event_counts={k:int(d[k].notna().sum()) for k in RULES},definition='業種は取引時点の前年アンカー。値は初回日本基準連結公表、隣接・前年の公表が後発でないことを確認。'))
    return {k:Events(d[['Code','DiscDate',k]].rename(columns={k:'score'})) for k in RULES}
def signals(x,events):
    out={k:e.get(x,10) for k,e in events.items()}
    out['CA02']=np.where(np.isin(x.sec,['小売業','陸運業','サービス業']),out['CA02'],0)
    return out
