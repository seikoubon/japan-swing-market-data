"""Point-in-time first-trading proxies. The traded instrument is always a seasoned incumbent."""
import json
import duckdb
import numpy as np
import pandas as pd
from engine import OUT,save,sha
from pit import DATA
SLOTS=(3,3)
RULES={
'IP01':['新規上場銘柄との間で移る同業の売買代金','マスターと初めての有効株価の登場が7暦日以内の国内普通株を新規候補とする。登場後3取引日、同業の新規株が直近日の同業適格既存株の売買代金の5%以上を占める時、既存株で代金が直前20日中央値の7割未満かつ日中で同業に負けた株を買う。一時的な注意の移転の反動。逆に商いが1.5倍超へ増え同業に勝った側を売る。既存株の代金倍率対数×日中相対値の絶対値順。','A2は自社売買代金の集中。初めて取引された同業への参加集中を原因候補に置く。'],
'IP02':['新規銘柄の初値形成が同業の価格比較を更新する','登場初日の寄り引けが10%以上上昇または下落し、同方向が同じ業種の新規候補で揃う。翌日から3寄り、その向きへ動かなかった既存株で流動性が業種中央値より高いものを新規候補の方向に売買。同業中央値からの出遅れ×初日実体で順位。公開価格は使わない。','N1の異業種主力株と異なり、継続価格が初めて公開された類似企業による相対評価。'],
'IP03':['新規銘柄への参加が急減した後の既存銘柄への復帰','初日代金が初日同業既存株合計の5%以上。その後2～8取引日の前日、初日代金の4分の1未満かつ日中変動絶対値が初日より小さい。既存株は新規登場以来の代金減少かつ価格が同業に負けていれば買い、逆なら売り。累積日中の同業差×代金落差。','IP01と同じ注意・商い移転の別段階として集計。'],
'IP04':['上場時の値付けが二営業日で覆った場合の既存株の追随解消','新規候補の有効な初音から初日終値までの騰落が5%以上、次の2市場日でその初日実体を全て打ち消す。初日に新規と同方向であり、以来まだ打ち消していない同業既存株を逆方向へ。初日実体の残存部分が大きい順。同日に同業で逆の発信方向があれば見送り。','IP02と共通する初値情報による類似企業の価格改定。後日の反証による価格訂正を同じ系統に含める。']}
def prepare(m):
    db=duckdb.connect(config={'threads':2})
    manifest=json.loads((DATA/'.remote.json').read_bytes())['files'];digests={}
    for kind in ('master','prices'):
        files=[p for p in sorted((DATA/'clean'/kind).glob('*.parquet')) if p.stem<='2023-12']
        keys={p.relative_to(DATA).as_posix():sha(p) for p in files};assert all(manifest[k]==v for k,v in keys.items())
        digests.update(keys);db.read_parquet(list(map(str,files)),union_by_name=True).create_view(kind)
    df=db.sql("""with m as(select Code,min(Date) as listing,arg_min(S33Nm,Date) as sector,arg_min(ProdCat,Date) as kind
    from master group by Code), p as(select Code,min(Date) as first_trade from prices
    where O>0 and C>0 and Vo>0 and Va>0 group by Code), eligible as(select * from m join p using(Code)
    where listing>='2021-09-01' and first_trade-listing between 0 and 7 and kind='011')
    select e.Code,e.listing,e.first_trade,e.sector,p.Date,p.O,p.C,p.Va,p.AdjFactor
    from eligible e join prices p on p.Code=e.Code and p.Date between e.first_trade and e.first_trade+15
    where O>0 and C>0 and Vo>0 and Va>0 order by e.Code,p.Date""").df()
    db.close();df['first_trade']=df.first_trade.dt.strftime('%Y-%m-%d');df['Date']=df.Date.dt.strftime('%Y-%m-%d')
    duckdb.from_df(df).write_parquet(str(OUT/'new-listing-prices.parquet'))
    save(OUT/'new-listings-inputs.json',dict(hashes=digests,candidates=int(df.Code.nunique()),classification='国内普通株、マスターと有効株価の初出による代理。上場承認リストは未照合で、再編やテクニカル上場を含み得る。'))
    first=df.drop_duplicates('Code');daily=df.set_index(['Code','Date'])
    return {d:g for d,g in first.groupby('first_trade')},daily
def signals(x,info):
    first,daily=info;out={k:np.zeros(len(x.ids)) for k in RULES}
    candidates={}
    for lag in range(8):
        t=-lag-1;date=x.dates[t]
        if date not in first:continue
        for r in first[date].itertuples():
            sect=x.sec==r.sector
            if sect.sum()<8:continue
            if not np.isfinite(r.AdjFactor) or r.AdjFactor!=1:continue
            past=daily.loc[r.Code];past=past.loc[(past.index>=date)&(past.index<=x.day)]
            if len(past)!=lag+1 or not (past.AdjFactor==1).all():continue
            ret=np.log(r.C/r.O);q=r.Va/x.va[t,sect].sum()
            latest=past.iloc[-1];shares=latest.Va/x.va[-1,sect].sum()
            for key,s,gain in [
                ('IP01',1,shares) if lag<=2 and shares>=.05 else ('',0,0),
                ('IP02',np.sign(ret),abs(ret)) if lag<=2 and abs(np.expm1(ret))>=.1 else ('',0,0),
                ('IP03',1,q) if 2<=lag<=7 and q>=.05 and latest.Va<r.Va/4 and abs(np.log(latest.C/latest.O))<abs(ret) else ('',0,0),
                ('IP04',-np.sign(ret),abs(ret)) if lag==2 and abs(np.expm1(ret))>=.05 and (np.log(latest.C/r.O)*ret<=0) else ('',0,0)]:
                if key:candidates.setdefault((key,r.sector),[]).append((s,gain,lag))
    for (k,sec),events in candidates.items():
        if len(set(e[0] for e in events))!=1:continue
        sign,mag,lag=max(events,key=lambda e:e[1]);ids=np.flatnonzero(x.sec==sec)
        returns=np.log1p(x.i[:,ids]);active=x.va[:,ids]
        rel=returns[-1]-np.median(returns[-1]);ratio=active[-1]/np.median(active[-21:-1],axis=0)
        if k=='IP01':z=np.where(((ratio<.7)&(rel<0))|((ratio>1.5)&(rel>0)),-np.sign(rel)*abs(np.log(ratio)*rel)*mag,0)
        elif k=='IP02':z=np.where((rel*sign<0)&(x.liq[ids]>np.median(x.liq[ids])),sign*abs(rel)*mag,0)
        elif k=='IP03':
            v=returns[-lag-1:].sum(0);dev=v-np.median(v)
            ratio=active[-lag-1:].mean(0)/np.median(active[-lag-21:-lag-1],axis=0)
            z=np.where(np.log(ratio)*dev>0,-np.sign(dev)*abs(dev*np.log(ratio))*mag,0)
        else:
            aligned=returns[-3]*(-sign)>0;rem=returns[-3:].sum(0)*(-sign);z=np.where(aligned&(rem>0),sign*rem*mag,0)
        out[k][ids]=z
    return out
