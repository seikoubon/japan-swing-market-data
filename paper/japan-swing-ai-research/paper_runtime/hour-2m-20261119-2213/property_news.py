"""Match past daily aggregate REIT releases, frozen before the next equity open."""
import numpy as np
import pandas as pd
import duckdb
from engine import OUT,base,save
from pit import read,DATA
RULES={
'RE01':['J-REITの次期分配見通しを通じた利回り資産の再評価','同じ投資法人の6カ月決算で予想1口分配金と決算実績を比較。発行口数の前期比変化1%以内、予想と実績の計算期間差7日以内。分配成長のニュースが普通株の利回り需要に及ぼす反応を過去の同型公表から推定。','J4はREITの市場価格。ここでは確定分配と新しい見通しの差を公表した日を使う。'],
'RE02':['不動産資産の追加取得と資金調達の組合せ','半期の投資CFがマイナスで財務CFの絶対値が投資支出の半分を超えるとき、財務CFの符号付き額/期末総資産。調達して買う局面と調達を返しながら投資する局面が別企業に伝わる仮説。取得物件の実額は不明。','L2は事業会社の設備投資。REITの投資と財務を同時に観察する点で関連する拡張。'],
'RE03':['J-REITの営業利益と経常利益の差が示す資金調達環境','同等の半期で営業・経常利益の両方の実績と次期予想が正。営業利益と経常利益の差/売上高について実績から予想へ負担が軽くなる向きを正。利払い以外の営業外項目も含む。','MB01は国債価格の長短差。利益見通しに織り込まれた不動産保有者の営業外負担。'],
'RE04':['J-REITの販売規模と運営費率の見通しが逆行する局面','同等の半期で予想売上高増減の符号と営業利益率変化の符号が反対。費用の吸収または上昇を利益率の差で測る。物件内部の賃料を直接測らない。','他業種の運営会社からの波及であり、前回J4のREIT株価格と区別。']}
COMMON=' 公表の翌市場日を丸1日置いてから4日間。直近4日以内の有効発表で同一投資法人は最新だけ、中央値の方向。各株について直近2年間を252日ずつに分割。各窓で同方向/反対方向の過去公表日のうち公表からの経過日が同じか1日差以内、市場3日騰落と自社5日騰落が最も近い同方向8例・逆方向8例（最低4例）。同じ発表を各群で重複使用しない。同一上場区間で双方の群の翌日対市場日中差が2窓とも同符号のとき、弱い窓の絶対値順。'
RULES={k:[v[0],v[1]+COMMON,v[2]] for k,v in RULES.items()}
def prepare(m):
    cols='Code,DiscNo,DiscDate,DiscTime,DocType,CurFYSt,CurFYEn,NxtFYSt,NxtFYEn,ShOutFY,DivUnit,NxFDivUnit,CFI,CFF,TA,OP,OdP,Sales,NxFOP,NxFOdP,NxFSales'
    df=read('financials',cols)
    df=df[df.DocType.str.contains('FinancialStatements') & df.DocType.str.contains('REIT')].copy()
    df=df.drop_duplicates(['Code','DiscDate'],keep=False).sort_values(['Code','DiscDate'])
    for k in cols.split(',')[9:]:df[k]=pd.to_numeric(df[k],errors='coerce')
    span=(df.CurFYEn-df.CurFYSt).dt.days;nspan=(df.NxtFYEn-df.NxtFYSt).dt.days
    valid=span.between(160,200)&(df.DiscDate>=df.CurFYEn)&df.DiscTime.notna()
    adjacent=(df.NxtFYSt-df.CurFYEn).dt.days.eq(1)&((span-nspan).abs()<=7)
    old=df.groupby('Code').shift();stable=(df.ShOutFY/old.ShOutFY-1).abs()<=.01
    adjacent_record=(df.CurFYSt-old.CurFYEn).dt.days.eq(1)
    margin=df.NxFOP/df.NxFSales-df.OP/df.Sales
    df['RE01']=np.log(df.NxFDivUnit/df.DivUnit).where(adjacent&stable&adjacent_record&(df.DivUnit>0)&(df.NxFDivUnit>0))
    df['RE02']=(df.CFF/df.TA).where((df.CFI<0)&(df.CFF.abs()>-.5*df.CFI)&(df.TA>0))
    valid_op=(df[['OP','OdP','NxFOP','NxFOdP','Sales','NxFSales']]>0).all(axis=1)&adjacent
    df['RE03']=((df.OP-df.OdP)/df.Sales-(df.NxFOP-df.NxFOdP)/df.NxFSales).where(valid_op)
    df['RE04']=margin.where(valid_op & ((df.NxFSales-df.Sales)*margin<0))
    df=df[valid];flags=np.load(base.FLAGS,allow_pickle=False);cal=flags['dates'];names=m.codes
    b=np.memmap(base.CACHE/'bars.bin',mode='r',dtype=base.BAR,shape=(len(cal),len(names)))
    good=(b['ok']==1)&(b['r']==0)&(b['f']==1)&(b['o']>0)&(b['c']>0)&(b['v']>0)
    intra=np.where(good,np.log(b['c']/b['o']),np.nan).astype('f')
    files=[str(p) for p in sorted((DATA/'clean/prices').glob('*.parquet')) if '2019-01'<=p.stem<='2023-12']
    etf=duckdb.read_parquet(files).filter("Code='13060' and O>0 and C>0 and Vo>0 and AdjFactor=1").project('Date,ln(C/O) as ret').df()
    market=etf.set_index(etf.Date.dt.strftime('%Y-%m-%d')).ret.reindex(cal).to_numpy()
    assert np.isfinite(market[cal>='2020-01-01']).mean()>.99
    y=intra-market[:,None]
    own=pd.DataFrame(intra).rolling(5).sum().to_numpy(dtype='f');tape=pd.Series(market).rolling(3).sum().to_numpy()
    daily=df.assign(stamp=cal.searchsorted(df.DiscDate.dt.strftime('%Y-%m-%d'),side='right'))
    factors={}
    for k in RULES:
        a=np.full(len(cal),np.nan);t=np.full(len(cal),-1)
        for d in range(cal.searchsorted('2020-01-01'),len(cal)):
            sl=daily[(daily.stamp<=d)&(daily.stamp>d-4)].dropna(subset=[k]).drop_duplicates('Code',keep='last')
            if len(sl):a[d]=sl[k].median();t[d]=sl.stamp.max()
        factors[k]=(a,t)
    save(OUT/'reit-events.json',dict(valid_financial_statements=len(df),events={k:int(df[k].notna().sum()) for k in RULES},source='J-Quants 時刻付の期末決算短信。同日同一コードの複数記録を除外。'))
    return cal,b['ep'],own,tape,y,factors
def signals(x,info):
    cal,ep,own,tape,y,ff=info;d=cal.searchsorted(x.day);ids=x.ids;out={}
    for k,(f,tag) in ff.items():
        out[k]=np.zeros(len(ids))
        if not np.isfinite(f[d]) or f[d]==0:continue
        segments=[]
        for lo,hi in ((d-504,d-252),(d-252,d)):
            old=np.arange(lo,hi);groups=[]
            for side in (1,-1):
                rows=old[(f[old]*np.sign(f[d])*side>0)&(abs((old-tag[old])-(d-tag[d]))<=1)]
                # One observation per last release day, use earliest eligible historical offset.
                rows=rows[np.unique(tag[rows],return_index=True)[1]]
                if len(rows)<4:break
                a=own[np.ix_(rows,ids)];v=y[np.ix_(rows+1,ids)]
                distance=abs(a-own[d,ids])/.05+(abs(tape[rows]-tape[d])/.03)[:,None]
                match=(ep[np.ix_(rows,ids)]==ep[d,ids])&(ep[np.ix_(rows+1,ids)]==ep[d,ids])&np.isfinite(v)&np.isfinite(distance)
                dist=np.where(match,distance,np.inf);n=min(8,len(rows));ix=np.argpartition(dist,n-1,axis=0)[:n]
                obs=np.where(np.take_along_axis(dist,ix,0)<=2,np.take_along_axis(v,ix,0),np.nan)
                groups.append(np.where(np.isfinite(obs).sum(0)>=4,np.nanmedian(obs,0),np.nan))
            if len(groups)<2:break
            diff=groups[0]-groups[1];segments.append(np.where(diff*groups[0]>0,diff,np.nan))
        if len(segments)==2:
            a,b=segments;out[k]=np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0)
    return out
