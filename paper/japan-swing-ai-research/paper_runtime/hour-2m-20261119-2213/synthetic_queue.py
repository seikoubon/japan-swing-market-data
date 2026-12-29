"""Point-in-time two-stock synthetic comparators with non-negative hedge weights."""
import json,sys,time,warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd
import duckdb
from annual import group,load
from engine import OUT,prepare,evaluate,now,CUTOFF,save,sha
from pit import DATA
RULES={
'SC01':['信用区分の異なる企業での割高修正の遅れ','貸借区分2の同業から信用区分1の企業の比較バスケットを作る。信用側の日中が3日でバスケットを2%以上上回り、代金も20日中央値以上なら相対過熱の反転を売る。下回り代金が中央値以下なら買う。','H054は貸借への指定変更。この案は同時に異なる信用区分にある事業上の比較対象から持続的な取引制約を測る。'],
'SC02':['プライムとスタンダードで指数連動需要がずれた銘柄','プライムからスタンダードの同業比較バスケットを作る。プライムの日中が3日で実測スタンダードを2%以上先行し、先行側の商い増も受け手より大きければスタンダード株が後追い。逆も同様。2022年4月以降の既分類のみ。','H055は市場区分昇格。継続して別市場にいる同業の価格差と取引参加差を使う。'],
'SC03':['公表済み比較年次の売上規模が同じ企業の運転資金負担','売上規模が0.5～2倍の同業、高い営業CF/売上を持つ銘柄群から低い企業の合成比較を作る。低CF側の3日価格が2%超良く、業種全体の3日日中は負なら弱い資金変換力が追認されると見て売り。同じ手順を高CF側で対称に買う。','QV1は近い時価総額・売上倍率でCF利回り。本案は売上規模を揃え営業CFの売上変換率と業種ショックを組み合わせるため、現金化効率の既存系統の拡張。'],
'SC04':['取引最小価格刻みが異なる同業の価格吸収','直前の規模区分と日付で細かい呼値を使うCore30/Large70（Mid400は2023-06-05以降）から、異なる区分の同業の価格反応を作る。粗い側の終値3000～5000円、3日の日中乖離1%以上を小さい呼値の方向に解消。','H080/H240の呼値系統の拡張。個別の陽陰幅の分布から、呼値の違う同業の合成反応に置換。'],
'SC05':['株価が同じ方向へ動く別の業種の支払能力差','自己資本/資産が同業内で下位1/3、営業CFは正の企業について、異業種・自己資本比率上位1/3・営業CF正企業の価格で複製。借換え懸念の代理として複製先よりも3日で2%以上下落した低資本株が前日に下落停止したら買い、逆属性・上昇停止なら売り。','L1は低資本株から異業種への下落の伝播。本案は資本構成以外の価格応答を合わせた反転で、資本ストレスの既存系統の拡張。'],
'SC06':['発行株数の拡大で変わった流通量を同業が吸収するか','Queriaの連続年次で株式数が2～15%増減した企業。変化1%以内の同業を合成比較に使う。増加企業の3日日中の下振れ後に前日商いが20日中央値以下なら供給一巡として買い、減少企業の上振れなら売る。発行の理由は未確認。','E4は自己株の消却で流通株ほぼ不変。この案は発行株数が変化した企業の相対的な流通量吸収。']}
COMMON=' 発信候補と対象は前日時点。先行56日のうち前30日の対市場日中で相関上位12社を選び、各2社組の非負・合計1の重みをその30日で最小二乗、各社10～90%に制限。次の23日で誤差分散が最小の組（自己株は除外）を選び、適合誤差が対象分散の90%未満に限定。残り3日の複製価格との差で初めて採点し、差の絶対値/検証期RMSE順。取引するのは各対象株のみ。'
def setup(m):
    files=[p for p in sorted((DATA/'clean/master').glob('*.parquet')) if '2021-12'<=p.stem<='2023-12']
    con=duckdb.connect(config={'threads':2})
    frame=con.read_parquet(list(map(str,files))).project('Date,Code,Mkt,Mrgn,ScaleCat').df();con.close()
    frame['Date']=pd.to_datetime(frame.Date).dt.strftime('%Y-%m-%d');frame=frame[frame.Code.isin(m.codes)]
    master={k:g.set_index('Code') for k,g in frame.groupby('Date')}
    f,_=load(['operating_cash_flow','net_sales','equity_to_asset_ratio','total_issued_shares'])
    checks={p.relative_to(DATA).as_posix():sha(p) for p in files};remote=json.loads((DATA/'.remote.json').read_bytes())['files'];assert all(remote[k]==v for k,v in checks.items());save(OUT/'synthetic-master-source.json',checks)
    return master,group(f)
def prediction(x,info,key):
    master,fin=info;mm=master[x.day].reindex(x.codes);f=fin[x.entry].reindex(x.codes)
    n=len(x.codes);sectors=x.sec;cash=f.operating_cash_flow.to_numpy();sales=f.net_sales.where(f.net_sales>0).to_numpy();margin=cash/sales
    eq=f.equity_to_asset_ratio;g=eq.groupby(sectors)
    low=(eq<=g.transform('quantile',q=1/3)).to_numpy();high=(eq>=g.transform('quantile',q=2/3)).to_numpy()
    mid=x.neutral(margin);chg=(f.total_issued_shares/f.previous_total_issued_shares.where(f.previous_total_issued_shares>0)-1).to_numpy()
    b=np.ones(n,dtype=bool);side=np.ones(n)
    if key=='SC01':recipient=mm.Mrgn.astype(str).eq('1').to_numpy();source=mm.Mrgn.astype(str).eq('2').to_numpy()
    elif key=='SC02':recipient=mm.Mkt.astype(str).eq('0112').to_numpy();source=mm.Mkt.astype(str).eq('0111').to_numpy()
    elif key=='SC03':recipient=np.isfinite(mid);source=recipient;side=np.sign(mid)
    elif key=='SC04':
        fine=mm.ScaleCat.isin(['TOPIX Core30','TOPIX Large70'])|((x.day>='2023-06-05')&mm.ScaleCat.eq('TOPIX Mid400'))
        source=fine.to_numpy();recipient=(~source)&mm.ScaleCat.notna().to_numpy()&(x.c[-1]>3000)&(x.c[-1]<=5000)
    elif key=='SC05':recipient=(low|high)&(cash>0);source=recipient;side=np.where(low,-1,1)
    else:recipient=(abs(chg)>=.02)&(abs(chg)<=.15);source=abs(chg)<=.01
    out=np.zeros(n);y=np.log1p(x.i[-56:]);y=y-np.median(y,axis=1)[:,None];train=y[:30];vv=y[30:53];event=y[53:].sum(0)
    centered=train-train.mean(0);unit=centered/np.maximum(np.linalg.norm(centered,axis=0),1e-9)
    volume=x.va[-1]/x.liq;sec_move=np.log1p(x.i[-3:]).sum(0);sec_move=sec_move-x.neutral(sec_move)
    # Work in sector-sized blocks so unqualified donor pairs are never enumerated.
    for sec in np.unique(sectors):
        dest=np.flatnonzero(recipient&(sectors==sec));src=np.flatnonzero(source&((sectors!=sec) if key=='SC05' else (sectors==sec)))
        if len(src)<3 or not len(dest):continue
        links=unit[:,dest].T@unit[:,src]
        for j,row in zip(dest,links):
            valid=src!=j
            if key=='SC03':valid&=(side[src]*side[j]<0)&(sales[src]>=.5*sales[j])&(sales[src]<=2*sales[j])
            if key=='SC05':valid&=side[src]*side[j]<0
            cand=src[valid];rank=row[valid]
            if len(cand)<3:continue
            cand=cand[np.argsort(-rank,kind='stable')[:12]]
            aa,bb=np.triu_indices(len(cand),1);aa=cand[aa];bb=cand[bb]
            delta=train[:,aa]-train[:,bb];weight=np.clip((delta*(train[:,j,None]-train[:,bb])).sum(0)/np.maximum((delta*delta).sum(0),1e-10),.1,.9)
            residual=vv[:,j,None]-weight*vv[:,aa]-(1-weight)*vv[:,bb];err=np.mean(residual**2,axis=0)
            best=np.argmin(err);loss=err[best]
            if loss>=.90*np.mean(vv[:,j]**2):continue
            a=aa[best];bidx=bb[best];w=weight[best];gap=event[j]-w*event[a]-(1-w)*event[bidx]
            if abs(gap)<(.01 if key=='SC04' else .02):continue
            if key=='SC01' and (gap*(volume[j]-1)<=0):continue
            if key=='SC02' and (w*volume[a]+(1-w)*volume[bidx]<=volume[j]):continue
            if key=='SC03' and (side[j]*gap>=0 or side[j]*sec_move[j]<=0):continue
            if key=='SC05' and (side[j]*gap<=0 or gap*x.i[-1,j]>0):continue
            if key=='SC06' and (chg[j]*gap>=0 or volume[j]>1):continue
            out[j]=-gap/max(np.sqrt(loss),1e-6)
    return out
def run(keys):
    warnings.simplefilter('ignore',RuntimeWarning);m=prepare();info=setup(m);times=[]
    for k in keys:
        left=CUTOFF-now().timestamp()
        if left<=0 or (times and left+80<max(times[-2:])*1.3):break
        start=time.monotonic();name,definition,prior=RULES[k]
        mod=SimpleNamespace(__file__=__file__,RULES={k:[name,definition+COMMON,prior]},signals=lambda x,a:{k:prediction(x,info,k)})
        evaluate(m,'synthetic_'+k,mod);times.append(time.monotonic()-start)
if __name__=='__main__':run(sys.argv[1:] or list(RULES))
