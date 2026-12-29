import json
import numpy as np
import pandas as pd
import duckdb
from pit import read,Events
from engine import R,OUT,base,save,sha
RULES={
'CR01':['制度信用残の積み増しから半年後の返済圧力','適用日から6カ月の暦日応当日（休場なら前営業日）までの5市場日。日々公表資料で制度売残増による将来買戻しと制度買残増による将来売却を相殺し、直近20日売買代金の5%以上の圧力を見込む側へ。公表済みの初回値で、適用日から株式分割・発行体変更を跨ぐ銘柄を除外。','S332は半年前の株価と大商い。実際の制度建玉の公表増を用いる。各建玉の現存や実際の返済日は未確認。'],
'CR02':['貸株注意から貸株制限への切替で生じる買戻し','同じ日々公表銘柄で前回から7暦日以内にJSFの注意フラグのみから制限へ変わり、制度売残が制度買残以上なら買い。逆に制限から注意のみへ戻り制度売残が多ければ売り。公表後1市場日を置いて5日間、制度売買残比の差順。','H054は株式の貸借区分変更。注意から制限への個別の段階変化のみを扱う。'],
'CR03':['同業の複数銘柄への貸株規制後に残る代替の売り先','直近5公表営業日、同業2銘柄以上でJSFの制限フラグが0から1へ、または1から0へ揃って変わった場合。変更銘柄を除いた同業の流動性上位半分に代替売り需要が寄るとみて制限増なら売り、解除増なら買い。代金の業種内順位差順。','S235は値幅制限株の代替。個別売建手段の変化が同業の代替先へ波及する仮説。'],
'CR04':['信用売りと大量空売り報告者が逆方向に動く銘柄','日々公表の制度売残変化（前残比10%以上）と、直近3公表日の別統計の空売り報告比率変化（正味0.1ポイント以上）が逆方向。大口の公開残高の方向を取り、減少なら買い。双方の絶対変化積順。','S249は業種総額と個別報告の一致。個別の制度信用と公開大口売りの逆行を使う。重複主体の有無は不明。']}
def prepare(m):
    f=read('margin_alert','Code,PubDate,AppDate,PubReason,LongStdOut,ShrtStdOut,LongStdOutChg,ShrtStdOutChg')
    f=f[f.AppDate<=f.PubDate].sort_values(['PubDate','AppDate']).drop_duplicates(['Code','PubDate','AppDate'],keep=False)
    for n in ['LongStdOut','ShrtStdOut','LongStdOutChg','ShrtStdOutChg']:f[n]=pd.to_numeric(f[n],errors='coerce')
    f['restrict']=f.PubReason.map(lambda x:str(x.get('RestrictedByJSF','')) if isinstance(x,dict) else '')
    f['warn']=f.PubReason.map(lambda x:str(x.get('PrecautionByJSF','')) if isinstance(x,dict) else '')
    f=f.sort_values(['Code','PubDate','AppDate']);old=f.groupby('Code').shift();stamp=(f.PubDate-old.PubDate).dt.days.between(1,7)
    enter=stamp&f.restrict.eq('1')&old.restrict.eq('0');leave=stamp&f.restrict.eq('0')&old.restrict.eq('1')
    bias=(f.ShrtStdOut-f.LongStdOut)/(f.ShrtStdOut+f.LongStdOut).where(f.ShrtStdOut+f.LongStdOut>0)
    level=np.where(enter&old.warn.eq('1'),1,np.where(leave&f.warn.eq('1'),-1,0))
    second=Events(f.assign(score=(level*(1+bias)).where((level!=0)&(bias>=0))),'PubDate')
    third=Events(f.assign(score=np.where(enter,1,np.where(leave,-1,np.nan))),'PubDate')
    credit=(f.ShrtStdOutChg/(f.ShrtStdOut-f.ShrtStdOutChg).where(f.ShrtStdOut-f.ShrtStdOutChg>0))
    fourth=Events(f.assign(score=credit.where(credit.abs()>=.1)),'PubDate')
    sp=R/'candidate-search-ab-20261119/events.parquet';h=duckdb.read_parquet(str(sp)).filter("valid and publication < '2024-01-01' and calc<=publication").project('Code,publication,calc,holder,current_ratio-previous_ratio AS delt').df()
    h=h.drop_duplicates(['Code','holder','calc','publication'],keep=False).groupby(['Code','publication'],as_index=False).delt.sum().rename(columns={'delt':'score'})
    h['date']=pd.to_datetime(h.publication).dt.strftime('%Y-%m-%d');disclosures={k:g.set_index('Code').score for k,g in h.groupby('date')}
    flags=np.load(base.FLAGS,allow_pickle=False);cal=flags['dates'];codes=flags['codes'];bars=np.memmap(base.CACHE/'bars.bin',mode='r',dtype=base.BAR,shape=(len(cal),len(codes)))
    jumps=np.cumsum((bars['f']!=1)|(bars['ok']==0),axis=0,dtype=np.int32);lookup={c:i for i,c in enumerate(codes)}
    initial=f.sort_values('PubDate').drop_duplicates(['Code','AppDate']);net=initial.ShrtStdOutChg.clip(lower=0)-initial.LongStdOutChg.clip(lower=0)
    book={}
    for row in initial.assign(net=net).dropna(subset=['net']).itertuples():
        if row.net==0 or row.Code not in lookup:continue
        ap=row.AppDate.strftime('%Y-%m-%d');pub=row.PubDate.strftime('%Y-%m-%d')
        ann=(row.AppDate+pd.DateOffset(months=6)).strftime('%Y-%m-%d')
        if not ('2022-01-01'<=ann<='2023-12-31'):continue
        last=cal.searchsorted(ann,side='right')-1;first=cal.searchsorted(ap)
        if first>=len(cal) or cal[first]!=ap:continue
        j=lookup[row.Code]
        for t in range(last-4,last+1):
            if cal[t-1]>pub and bars['ep'][t-1,j]==bars['ep'][first,j] and jumps[t-1,j]==jumps[first,j]:
                d=book.setdefault(str(cal[t]),{});d[row.Code]=d.get(row.Code,0)+row.net
    save(OUT/'margin-calendar-source.json',dict(half_year_rule='https://www.jpx.co.jp/glossary/ha/415.html',positions=sha(sp)))
    return book,second,third,fourth,disclosures
def signals(x,a):
    book,e2,e3,e4,h=a;pressure=np.array([book.get(x.entry,{}).get(c,0) for c in x.codes])*x.c[-1]/x.liq
    z=e3.get(x,5);liq=x.neutral(np.log(x.liq));out=np.zeros(len(z))
    for s in np.unique(x.sec):
        mask=x.sec==s;g=z[mask];r=(g>0).sum();l=(g<0).sum()
        if max(r,l)>=2 and min(r,l)==0:
            j=mask&(z==0)&(liq>0);out[j]=np.sign(l-r)*liq[j]
    changes=[h[k] for k in x.dates[-4:-1] if k in h];obs=pd.concat(changes).groupby(level=0).sum().reindex(x.codes).to_numpy() if changes else np.full(len(z),np.nan);credit=e4.get(x,3)
    return dict(CR01=np.where(abs(pressure)>=.05,pressure,np.nan),CR02=e2.get(x,5),CR03=out,CR04=np.where((credit*obs<0)&(abs(obs)>=.001),-obs*abs(credit),np.nan))
