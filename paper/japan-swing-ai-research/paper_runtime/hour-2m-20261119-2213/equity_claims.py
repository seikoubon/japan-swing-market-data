"""Separate parent, potential shareholder and creditor claims using filed comparative rows."""
import numpy as np
import pandas as pd
from engine import OUT,save
from annual import load,group
RULES={
'DS01':['利益を得る潜在株主の持分が発行前に拡大する株','同一原提出内の直近2年度、EPSと潜在株式調整後EPSが正、潜在株式調整後が基本以下、発行済株数の変化1%以内。1−希薄化後/基本EPSが1ポイント以上拡大し前日までの5日日中が同業に勝った株を売り、1ポイント以上縮小し負けた株を買い。潜在請求権の変化幅順。','F1/H162は既発行株の増加。実際の株数が安定した段階の希薄化後EPSから潜在株主との分配を近似。'],
'DS02':['利益留保と一株純資産の累積乖離','同一年次の直近3年、各年発行済株数が2%以内で安定し基本EPS・1株純資産が正で配当が開示済み。2年の一株純資産増減から各年EPS−1株配当の合計を引き、起点の一株純資産で割る。2年とも残差同符号・絶対合計が起点純資産の5%以上。残差を他の株主持分変動とみて方向順。','E1の資本増減と利益の橋渡しの関連案。残差にはその他包括利益等が含まれる。'],
'DS03':['少数株主との損失分担が悪化する局面','原提出の連続2年度の全体純利益と親会社帰属利益を用いる。全体が減益なのに帰属差（全体−親会社帰属）が増加したら親株主の負担増として売り。全体増益で帰属差が減少したら利益取り分増として買い。帰属差の変化/前年度純資産が1%以上。','B1は子会社の収益指標の伝播。親株主と他の株主との増減益負担が逆行することを使う。両系列同時開示の企業のみ。'],
'DS04':['投資CFが流入に転じた縮小企業の資金の使い道','直近年に総資産・売上が共に減少し、投資CFはプラス、前年は0以下。営業CFは正。財務CFの流出が投資CFの半分以上なら縮小に伴う資金還元を買い、財務CFの流入が投資CFの半分以上なら外部資金依存を売り。財務CFの絶対値/前年度総資産順。資産売却や返済の明細は未識別。','QC3は投資支出の営業CFによる調達。資産縮小・投資CF流入の資金が社外へ出るかを扱う。'],
'DS05':['希薄化の可能性が発行済株式へ移行する段階','連続2年で正の基本・希薄化後EPSを公表。旧年度の潜在希薄化が2%以上で最新がその半分未満、発行株数が旧年度の潜在希薄化に相当する幅（0.5～2倍）で増えた場合、潜在持分の顕在化直後の需給を売る。逆方向の株数減少で潜在希薄化が倍増なら買う。株数変化×希薄化幅変化の絶対値順。','DS01と同じ潜在株主の請求権。異なる制度や別の増資も該当し得るため実際の行使とは断定しない。']}
def prepare(m):
    cols=['basic_eps','diluted_eps','total_issued_shares','net_assets_per_share','dividend_per_share','net_income','profit_attributable_to_owners','net_assets','total_assets','net_sales','operating_cash_flow','investing_cash_flow','financing_cash_flow']
    f,docs=load(cols)
    def arr(k):return docs.pivot(index='doc_id',columns='year_offset',values=k).reindex(columns=[-2,-1,0])
    yr=arr('fiscal_year');same=(yr.iloc[:,-1]-yr.iloc[:,-2])==1;same3=same&((yr.iloc[:,-2]-yr.iloc[:,0])==1)
    def a(k):return arr(k).to_numpy()
    eps,deps,shares,bps,div,net,owners,eq,assets,sales,cf,inv,fin=[a(k) for k in cols]
    q=np.where((eps>0)&(deps>0)&(deps<=eps),1-deps/eps,np.nan)
    d=q[:,-1]-q[:,-2];sg=shares[:,-1]/shares[:,-2]-1
    valid=(shares[:,-2:]>0).all(1);ds1=np.where(valid&(abs(sg)<=.01)&(abs(d)>=.01),-d,np.nan)
    growth=np.diff(bps,axis=1)-(eps[:,1:]-div[:,1:]);res=growth.sum(1)/bps[:,0]
    ds2=np.where(same3&(bps>0).all(1)&(eps>0).all(1)&(div>=0).all(1)&(shares>0).all(1)&(abs(np.diff(shares,axis=1)/shares[:,:-1])<=.02).all(1)&(growth[:,0]*growth[:,1]>0)&(abs(res)>=.05),res,np.nan)
    split=(net-owners);delta=split[:,-1]-split[:,-2];total=net[:,-1]-net[:,-2]
    ds3=np.where((eq[:,-2]>0)&(delta*total<0)&(abs(delta/eq[:,-2])>=.01),-delta/eq[:,-2],np.nan)
    ds4=np.where((assets[:,-2]>0)&(assets[:,-1]<assets[:,-2])&(sales[:,-1]<sales[:,-2])&(inv[:,-1]>0)&(inv[:,-2]<=0)&(cf[:,-1]>0)&(abs(fin[:,-1])>=.5*inv[:,-1]),-fin[:,-1]/assets[:,-2],np.nan)
    ds5=np.where(valid&(q[:,-2]>=.02)&(q[:,-1]<q[:,-2]/2)&(sg>=.5*q[:,-2])&(sg<=2*q[:,-2]),-abs(sg*d),np.where(valid&(q[:,-1]>=.02)&(q[:,-2]<q[:,-1]/2)&(-sg>=.5*q[:,-1])&(-sg<=2*q[:,-1]),abs(sg*d),np.nan))
    tab=pd.DataFrame({k:np.where(same,v,np.nan) for k,v in zip(RULES,[ds1,ds2,ds3,ds4,ds5])},index=yr.index)
    b=f[['entry','code','doc']].join(tab,on='doc')
    save(OUT/'equity-claims-coverage.json',dict(usable_issuer_days={k:int(b[k].notna().sum()) for k in RULES},usable_annual_filing_days=len(f),eligibility='過年度と当年度の両方が同一提出書類に記載された比較値。適格年次・訂正後欠測を継承。'))
    return group(b)
def signals(x,book):
    b=book[x.entry].reindex(x.codes);out={k:b[k].to_numpy() for k in RULES}
    relative=x.neutral(np.log1p(x.i[-5:]).sum(0));v=out['DS01'];out['DS01']=np.where(v*relative<0,v,np.nan)
    return out
