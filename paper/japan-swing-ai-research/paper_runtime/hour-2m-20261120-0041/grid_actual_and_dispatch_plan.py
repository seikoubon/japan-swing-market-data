"""Archive Tokyo day-level physical discrepancies using public file timestamps."""
from collections import defaultdict
import csv
from datetime import datetime
import json
from zipfile import ZipFile
from pathlib import Path
import re
import numpy as np
import pandas as pd
from engine import OUT,save,sha

RULES={
 'QH001':['東京の最終時点の公表見込みより実際の残余需要が増える',
   '30分の総需要−風力太陽光を残余需要として、17〜21時における実績とその日の最終公表予測の合計差を、実需要で割る。絶対1%以上で、直近3日のうち2日が同符号なら電気ガスを正方向、紙・非鉄・化学を逆方向。前日までの業種超過を逆張り順位に使う。',
   'OQの一日前市場と時間前の取引価格ではなく、同じ物理量の公開予測と達成量の差。予測は初回前日版の版ではない。'],
 'QH002':['発電の自主計画が残余需要不足の方向を解消しない',
   '発電BG最終集計の夕方のネット計画発電（総発電−風力太陽光）と、実績ネット発電の乖離率が絶対1%以上、実際の残余需要−計画発電の差が同符号で、予測の残余需要−計画発電よりさらに悪化。最小変化を供給追随の圧力とし、電気ガス・機械を買い、非鉄・紙を売る。符号反対で反転。BG以外の補給は未分離。',
   'QH001は予測と需要実績。BGが予定した非再エネ供給と実績で、需要が既に見える時に供給スケジュールが追随しない点。'],
 'QH003':['当日の太陽光・風力の見込みが外れ火力等の発電が埋める',
   '8〜16時の最終風力・太陽光予測が実績より総需要の1%以上外れ、非風力・非太陽光の発電差が逆で大きさが実需要の0.8%以上。見込み不足を補う場合はいったん電気ガス・電機・資源を買い、紙・化学・非鉄を売る。余剰置換で反転。電源別の寄与は未識別。',
   'QH002は全体の物理不足、こちらは再エネ発電が外れた時に他の設備の使用が代替する仮説。'],
 'QH004':['同じ日で日中の需要見誤りと深夜の見誤りが反対になる',
   '前回までに公表された東京総需要実績と予測の差を8〜16時と0〜6時の実需要でそれぞれ割る。両時間帯が逆符号で各0.7%以上。昼の不足側では電気ガス・電機・建設を買い、紙・小売・陸運を売る。逆なら反転。',
   'QH001と同じ刻限の予測を使うが、日内で逆向きになり販売量増が一方に集まる場合。'],
}
FAMILIES={'QH001':'公開電力負荷予測と実運用の負荷誤差','QH004':'公開電力負荷予測と実運用の負荷誤差'}
RULES={k:[a,b+' 入力は対象日から2暦日以降。発注前の3ファイルの原日時がZIP内の日時と一致する日を対象とし、後日一括再保存された月は除外。前日まで5日日中の業種超過が逆の銘柄を優先。',c] for k,(a,b,c) in RULES.items()}
SOURCE_KIND=('BGKEI','JISEKI','YOSOKU')
IND={
 'QH001':(('電気・ガス業',),('非鉄金属','パルプ・紙','化学')),
 'QH002':(('電気・ガス業','機械'),('非鉄金属','パルプ・紙')),
 'QH003':(('電気・ガス業','電気機器','石油・石炭製品'),('非鉄金属','パルプ・紙','化学')),
 'QH004':(('電気・ガス業','電気機器','建設業'),('パルプ・紙','小売業','陸運業')),
}

def file_read(chunk,day,kind,central):
    rows=list(csv.reader(chunk.decode('cp932').splitlines()))
    assert len(rows)==51,(day,kind,len(rows))
    date,hh,record=rows[1][:3]
    assert record==day and all(row[0]==day for row in rows[3:])
    assert list(range(1,49))==[int(row[1]) for row in rows[3:]]
    measured=datetime.strptime(day,'%Y%m%d')
    when=datetime.strptime(date+hh,'%Y%m%d%H:%M:%S')
    archived=datetime(*central.date_time)
    assert abs((archived-when).total_seconds())<=600,(day,kind,when,archived)
    if kind=='JISEKI':
        assert measured<=when<=measured+pd.Timedelta(days=1,hours=9),(day,kind,when)
    else:
        assert measured-pd.Timedelta(days=1)<=when<=measured+pd.Timedelta(days=1),(day,kind,when)
    v=np.array([[float(x) for x in row[4:7]] for row in rows[3:]])
    assert v.shape==(48,3) and (v[:,:2]>0).all() and (v[:,2]>=0).all() and np.max(v)<35000000
    assert (v[:,1]>=v[:,2]).all()
    return v,when

def divide(a,b):
    return a.sum()/b.sum()

def effect(parts):
    bg,real,forecast=(parts[k][0] for k in SOURCE_KIND)
    demand,gen,renew=real.T
    bgnet=bg[:,1]-bg[:,2]
    realnet=gen-renew
    bdelta=(gen-renew)-bgnet
    fnet=forecast[:,0]-forecast[:,2]
    may=demand-renew
    mid=np.s_[16:32]
    evening=np.s_[34:42]
    late=np.s_[:12]
    pnl=divide((may-fnet)[evening],demand[evening])
    d=divide(bdelta[evening],demand[evening])
    gap=divide((may-bgnet)[evening],demand[evening])
    prior_gap=divide((fnet-bgnet)[evening],demand[evening])
    b=d if abs(d)>=.01 and d*gap>0 and abs(gap)>abs(prior_gap) else 0.
    deficit=divide((forecast[:,2]-renew)[mid],demand[mid])
    replace=divide((realnet-(forecast[:,1]-forecast[:,2]))[mid],demand[mid])
    q3=np.copysign(min(abs(deficit),abs(replace)),deficit) if deficit*replace>0 and abs(deficit)>=.01 and abs(replace)>=.008 else 0.
    dm=divide((demand-forecast[:,0])[mid],demand[mid])
    lf=divide((demand-forecast[:,0])[late],demand[late])
    q4=np.copysign(min(abs(dm),abs(lf)),dm) if dm*lf<0 and min(abs(dm),abs(lf))>=.007 else 0.
    return pnl,b,q3,q4

def compute(root):
    p=root/'sources.json'
    daily=[]
    missing=[]
    for record in json.loads(p.read_bytes()):
        if not record['file'].endswith('zip'):
            continue
        src=root/record['file']
        assert sha(src)==record['sha256']
        q=defaultdict(dict)
        with ZipFile(src) as inp:
            for f in inp.infolist():
                parts=re.fullmatch(r'AREA_(BGKEI|JISEKI|YOSOKU)_(\d{8})\.csv',Path(f.filename).name)
                if parts is None:
                    continue
                style,day=parts.groups()
                assert style not in q[day]
                try:
                    q[day][style]=file_read(inp.read(f),day,style,f)
                except (AssertionError,ValueError,UnicodeError) as e:
                    missing.append(dict(day=day,kind=style,reason=f'{type(e).__name__}: {e}',zip=src.name))
        for day,parts in sorted(q.items()):
            if set(parts)!=set(SOURCE_KIND):
                continue
            d=pd.to_datetime(day,format='%Y%m%d')
            datetimes={k:v[1].isoformat() for k,v in parts.items()}
            stamp=max([d+pd.Timedelta(days=1)]+[pd.Timestamp(q).normalize() for q in datetimes.values()])
            daily.append(dict(day=d.strftime('%Y-%m-%d'),latest=stamp.strftime('%Y-%m-%d'),updates=datetimes,
                 stats=effect(parts),source=src.name))
    assert len(daily)>=360,(len(daily),len(missing),missing[:12])
    assert all(sum(r['day'].startswith(y) for r in daily)>=150 for y in ('2022','2023'))
    dates=[x['day'] for x in daily]
    assert dates==sorted(set(dates))
    return daily,missing,sha(p)

def prepare(market):
    src=OUT/'grid-load-vintages'
    rows,missing,digest=compute(src)
    days=list(pd.date_range('2022-04-01','2023-12-31').strftime('%Y-%m-%d'))
    lookup={r['day']:r for r in rows}
    stat=np.full((len(days),4),np.nan)
    for j,d in enumerate(days):
        if d not in lookup:
            continue
        stat[j]=lookup[d]['stats']
    close=stat[:,0].copy()
    for j,x in enumerate(close):
        if j<2 or not np.isfinite(x) or abs(x)<.01 or int(np.sum(close[j-2:j+1]*np.sign(x)>=.01))<2:
            stat[j,0]=0. if days[j] in lookup else np.nan
    save(OUT/'grid-actual-and-dispatch-plan-inputs.json',dict(source=digest,used=rows,unavailable=missing,
       flags={k:int((np.abs(stat[:,i])>0).sum()) for i,k in enumerate(RULES)},
       observations='raw daily ZIP archives contain file update day/hour. Published final within-day forecasts/dispatch plans, not frozen day-ahead forecasts. All offsets two calendar days.'))
    return np.array(days),stat

def signals(day,data):
    dates,table=data
    cut=(pd.Timestamp(day.entry)-pd.Timedelta(days=2)).strftime('%Y-%m-%d')
    j=dates.searchsorted(cut)
    values=table[j] if j<len(table) and dates[j]==cut else np.full(len(RULES),np.nan)
    echo=day.neutral(np.log1p(day.i[-5:]).sum(0))
    out={}
    for k,f in zip(RULES,values):
        a,b=IND[k]
        w=f*np.where(np.isin(day.sec,a),1.,np.where(np.isin(day.sec,b),-1.,0.))
        out[k]=np.where(w*echo<0,w*abs(echo),np.nan)
    return out
