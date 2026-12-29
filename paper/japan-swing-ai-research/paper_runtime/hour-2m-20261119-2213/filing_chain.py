import numpy as np
import pandas as pd
import duckdb
from annual import load,group,age,SNAP
from pit import read
RULES={
'FC01':['短信から法定年次提出までの照合時間','初回日本基準連結本決算の公表後に行われた年次提出。両者の暦日差が同社過去2年以上（最大4回）の中央値より10日以上早まれば買い、遅ければ売り。開示後10日、差の絶対値順。','H127は決算発表予定と実際の日付。ここでは公表済み速報の後の法定書類提出までの工程の長さ。'],
'FC02':['速報から年次報告への営業キャッシュフロー差','同一会社・同一期末の連結日本基準速報と年次原報告を照合。期末現金・総資産の二項目が各1%以内で、営業CF差が年次総資産比1%以上なら差額方向。年次提出後20日。','AR02は年次比較表の再表示。独立した個社集計の差も含み得るため、同じ営業CF再表示の系統で数える。'],
'FC03':['四半期訂正が集中した後の年次情報への反応','直近の正常な年次提出までの1年以内に、互いに異なる四半期原報告2件以上に訂正報告書が出た会社。新年次の営業CFが正で資産比が同業以上なら訂正後の財務確認を買い、営業CF負で同業未満なら売り。提出後30日。','S282は訂正した実績値の方向。本案は当該期に別々の法定開示が訂正されたという提出履歴と、後発する未訂正の年次原報告を使う。'],
'FC04':['年次の営業CFと株主利益の違いが速報の発表時間で残る','速報が15時以降に公表され、同日ではなく2日以上後に法定原報告が提出された場合。年次営業CFと親会社帰属利益の差が資産の5%以上で、速報から年次提出前までの市場相対騰落が逆向きなら現金裏付け側へ。年次提出後10日。','Y6などの発生高に対応する既存系統の拡張。公表と提出間の価格反応を観測。']}
def prepare(m):
    f,_=load(['operating_cash_flow','cash_and_equivalents','total_assets','profit_attributable_to_owners'])
    q=read('financials','Code,DiscDate,DiscTime,DiscNo,DocType,CurFYEn,CFO,CashEq,TA')
    q=q[q.DocType.eq('FYFinancialStatements_Consolidated_JP')].sort_values(['DiscDate','DiscNo']).drop_duplicates(['Code','CurFYEn'])
    q['period_end']=pd.to_datetime(q.CurFYEn);q['release']=pd.to_datetime(q.DiscDate)
    q=q.rename(columns={'Code':'code'})
    for name in ('CFO','CashEq','TA'):q[name]=pd.to_numeric(q[name],errors='coerce')
    con=duckdb.connect(config={'threads':2});docs=con.read_parquet(str(SNAP/'documents.parquet')).filter("doc_type_code IN ('120','150') AND submit_datetime < '2024-01-01'").project('doc_id,doc_type_code,sec_code,edinet_code,period_end,submit_datetime,parent_doc_id').distinct().df();con.close()
    ann=docs[docs.doc_type_code.eq('120')].drop_duplicates('doc_id').rename(columns={'sec_code':'code','submit_datetime':'submitted'})
    joined=ann.merge(q[['code','period_end','release','DiscTime','CFO','CashEq','TA']],on=['code','period_end'],how='left').sort_values('submitted')
    joined['lag']=(joined.submitted.dt.normalize()-joined.release).dt.days
    joined['lag']=joined.lag.where(joined.lag.between(0,180))
    joined['usual']=joined.groupby(['code','edinet_code']).lag.transform(lambda s:s.shift().rolling(4,min_periods=2).median())
    amend=docs[docs.doc_type_code.eq('150')].dropna(subset=['parent_doc_id']).sort_values('submit_datetime').drop_duplicates(['parent_doc_id'])
    histories={k:g.sort_values('submit_datetime').submit_datetime.to_numpy() for k,g in amend.groupby('edinet_code')}
    counts=[]
    for r in ann.itertuples():
        seq=histories.get(r.edinet_code,[]);before=r.submitted.to_datetime64()
        counts.append(np.searchsorted(seq,before)-np.searchsorted(seq,before-np.timedelta64(365,'D')))
    change=dict(zip(ann.doc_id,counts))
    matched=f.merge(joined[['doc_id','release','DiscTime','CFO','CashEq','TA','lag','usual']],left_on='doc',right_on='doc_id',how='left')
    matched['corrections']=matched.doc.map(change);return group(matched),m.dates
def signals(x,a):
    rows,cal=a;f=rows[x.entry].reindex(x.codes);delay=age(x,f,cal)
    lag=(f.usual-f.lag).to_numpy();size=f.total_assets.where(f.total_assets>0)
    timeok=(f.release<f.submitted.dt.normalize())
    diff=((f.operating_cash_flow-f.CFO)/size).to_numpy()
    near=(abs(f.TA/size-1)<=.01)&(abs(f.CashEq/f.cash_and_equivalents.where(f.cash_and_equivalents>0)-1)<=.01)
    cf=f.operating_cash_flow.to_numpy();strength=x.neutral((f.operating_cash_flow/size).to_numpy())
    cash=(f.operating_cash_flow-f.profit_attributable_to_owners)/size
    # All price endpoints precede submission, midpoint and release dates are historical on the entry day.
    dates=x.dates;left=dates.searchsorted(f.release.dt.strftime('%Y-%m-%d').fillna('9999').to_numpy(),side='right')-1
    right=dates.searchsorted(f.submitted.dt.strftime('%Y-%m-%d').fillna('9999').to_numpy())-1
    j=np.arange(len(x.ids));valid=(left>=0)&(right<60)&(right>left)&(f.lag.to_numpy()>=2)
    i=np.clip(left,0,59);e=np.clip(right,0,59);normalized=np.log(x.c/x.c[0]);market=np.median(normalized,axis=1)
    ret=normalized[e,j]-normalized[i,j]-market[e]+market[i]
    return dict(FC01=np.where((abs(lag)>=10)&(delay<=10),lag,np.nan),
        FC02=np.where(timeok&near&(abs(diff)>=.01)&(delay<=20),diff,np.nan),
        FC03=np.where((f.corrections>=2)&(strength*cf>0)&(delay<=30),strength,np.nan),
        FC04=np.where(valid&f.DiscTime.notna()&f.DiscTime.astype(str).ge('15:00').to_numpy()&(cash*ret<0)&(cash.abs()>=.05)&(delay<=10),cash,np.nan))
