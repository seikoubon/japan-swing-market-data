"""Estimate an issuer's conditional next-day response to separately specified public ETF spreads."""
import time,warnings
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
import pandas as pd
import duckdb
from engine import OUT,base,prepare,evaluate,now,CUTOFF,sha,save
from pit import DATA
SPECS={
'MB01':('米長期・中期金利カーブの再評価',['26210'],['14820'],'為替ヘッジありの米20年超債と7～10年債の差。期間プレミアムの変化に翌日日中が反応する株を探す。','J4はREIT。長短のヘッジ債券の相対価格で国際的な期間リスクを測る。'),
'MB02':('新興国の信用リスクと安全国債の価格差',['26220'],['14820'],'米ドル建て新興国債と米国債のヘッジあり商品間の差を信用リスク代理とする。デュレーション差を含む。','J2は金への退避。信用資産と安全国債の相対価格。'),
'MB03':('海外債券の為替ヘッジ有無による価格差',['16560','14860'],['14820','14870'],'各組のヘッジなし対ありの価格差の平均を円換算需要の代理とする。','既存の円相場感応度の拡張。新規系統数から除く。'),
'MB04':('プラチナの産業需要と金の保蔵需要の交代',['15410'],['15400'],'国内現物型の純プラチナと純金の相対圧力を、産業需要と保蔵需要のバランスの代理とする。','J2は金と株式の逆行。貴金属需要を相対化する関連案、保守的に既存系統の拡張。'),
'MB05':('中国株と広域新興国株の景気格差',['13220'],['16580','16810'],'中国A株対新興国広域2商品の差から中国固有の需給を抽出し、日本株の受益・負担を対応づける。','J3は原油。特定国の輸入需要の代理を広域株式で調整する。'),
'MB06':('半導体供給網と国内電機の相対的な受注圧力',['26440'],['16250'],'半導体日本株ETF対電機・精密ETFの差。既知の発注循環を広い設備・部品株が織り込むか。','N1は異業種の主力個別株。この案は特定の供給網のテーマと母体業種の差。'),
'MB07':('小麦・トウモロコシからの食品原価ショック',['16950','16960'],['13060'],'穀物2本の平均から市場ETFを引いた差。食品原価の変化への受益・負担を銘柄ごとに推定。','J3のエネルギーショックに対して、食材原価・農業資材の調達を仮説にする。'),
'MB08':('産業用の銅とニッケルの相対的な調達圧力',['16930'],['16940'],'二つの工業用金属の相対価格から素材間の需要・原価の交代を識別する。','MB07と異なる投入財だが、集計時は産業投入原価の系統にまとめる。')}
COMMON=' 国内上場商品の3日分の日中対数収益差を直前60日分の中央値と標準偏差で標準化し絶対値0.75以上。各個社で過去504日を古い252日と新しい252日に分ける。同じ向きに0.75標準偏差以上動いた群と逆向き群で、今日の市場3日日中・自社3日日中・自社5日高安幅と似た各12日を抽出（最低8日）。各時期で同方向群の翌日対市場日中の中央値と群間中央値差が同符号であり、かつ時期間の符号も一致する場合、効果の小さい方の絶対値順。翌日実績は判定日まで、自社の同一発行体・調整なし日のみ。'
def history():
    codes=sorted({'13060'}|{x for _,aa,bb,_,_ in SPECS.values() for x in aa+bb})
    files=[p for p in sorted((DATA/'clean/prices').glob('*.parquet')) if '2018-01'<=p.stem<='2023-12']
    con=duckdb.connect(config={'threads':2})
    df=con.read_parquet(list(map(str,files))).filter('Code in ('+','.join(repr(k) for k in codes)+')').project('Date,Code,O,C,Vo,AdjFactor').df();con.close()
    df['Date']=pd.to_datetime(df.Date).dt.strftime('%Y-%m-%d')
    flags=np.load(base.FLAGS,allow_pickle=False);cal=flags['dates'];names=flags['codes'];assert cal[-1]=='2023-12-29'
    allbars=np.memmap(base.CACHE/'bars.bin',mode='r',dtype=base.BAR,shape=(len(cal),len(names)))
    allx=np.memmap(base.CACHE/'execution.bin',mode='r',dtype=base.EXTRA,shape=allbars.shape)
    start=cal.searchsorted('2019-01-01');cal=cal[start:];b=allbars[start:];xx=allx[start:]
    good=(b['ok']==1)&(b['r']==0)&(b['f']==1)&(b['v']>0)&(b['o']>0)&(b['c']>0)&(b['ep']>0)
    intra=np.where(good,np.log(b['c']/b['o']),np.nan).astype('f')
    own=pd.DataFrame(intra).rolling(3).sum().to_numpy(dtype='f')
    width=pd.DataFrame(np.where(good,np.log(xx['h']/xx['l']),np.nan)).rolling(5).mean().to_numpy(dtype='f')
    df['ret']=np.log(df.C/df.O).where((df.Vo>0)&(df.AdjFactor==1)&(df.O>0)&(df.C>0))
    panel=df.pivot(index='Date',columns='Code',values='ret').reindex(cal)
    top=panel['13060'].to_numpy();idx=panel.rolling(3).sum();target=intra-top[:,None]
    z={}
    for k,(_,a,bb,_,_) in SPECS.items():
        f=idx[a].mean(1,skipna=False)-idx[bb].mean(1,skipna=False)
        lag=f.shift().rolling(60,min_periods=40);z[k]=((f-lag.median())/lag.std().replace(0,np.nan)).to_numpy()
    checks={p.relative_to(DATA).as_posix():sha(p) for p in files};remote=json.loads((DATA/'.remote.json').read_bytes())['files']
    assert all(remote[x]==h for x,h in checks.items())
    save(OUT/'macro-inputs.json',dict(files=checks,returns_end=str(cal[-1]),codes=codes))
    return cal,b['ep'],z,idx['13060'].to_numpy(),own,width,target
def prediction(x,info,k):
    cal,ep,factors,market,own,width,y=info;d=cal.searchsorted(x.day);ids=x.ids;f=factors[k]
    empty=np.zeros(len(ids));s=f[d]
    if not np.isfinite(s) or abs(s)<.75:return empty
    estimates=[]
    for early,late in ((d-504,d-252),(d-252,d)):
        old=np.arange(early,late);med=[]
        for sign in (1,-1):
            rows=old[f[old]*np.sign(s)*sign>=.75]
            if len(rows)<8:return empty
            a=own[np.ix_(rows,ids)];b=width[np.ix_(rows,ids)]
            dist=((a-own[d,ids])/.035)**2+((b-width[d,ids])/.02)**2+(((market[rows]-market[d])/.025)**2)[:,None]
            values=y[np.ix_(rows+1,ids)];ok=(ep[np.ix_(rows,ids)]==ep[d,ids])&(ep[np.ix_(rows+1,ids)]==ep[d,ids])&np.isfinite(values)&np.isfinite(dist)
            dist=np.where(ok,dist,np.inf);n=min(12,len(rows));ix=np.argpartition(dist,n-1,axis=0)[:n]
            nearest=np.take_along_axis(values,ix,0);near=np.take_along_axis(dist,ix,0)
            nearest=np.where(near<=4,nearest,np.nan)
            med.append(np.where(np.isfinite(nearest).sum(0)>=8,np.nanmedian(nearest,0),np.nan))
        gap=med[0]-med[1];estimates.append(np.where(gap*med[0]>0,gap,np.nan))
    a,b=estimates;return np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),np.nan)
def run(keys):
    warnings.simplefilter('ignore',RuntimeWarning);m=prepare();info=history();times=[]
    for k in keys:
        if now().timestamp()>CUTOFF or (times and CUTOFF-now().timestamp()+30<max(times)*1.2):break
        start=time.monotonic();name,_,_,descr,prior=SPECS[k]
        module=SimpleNamespace(__file__=__file__,RULES={k:[name,descr+COMMON,prior]},signals=lambda x,aux:{k:prediction(x,info,k)})
        evaluate(m,'macro_'+k,module);times.append(time.monotonic()-start)
if __name__=='__main__':
    import sys
    run(sys.argv[1:] or list(SPECS))
