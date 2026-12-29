import numpy as np
from annual import load,group,age
RULES={
'AR01':['純利益の外側で膨らむ包括利益','包括利益−親会社帰属純利益を純資産で割る。連続年次で符号が反転し、変化が純資産比5ポイント以上なら新しい側。開示後45市場日。非支配株主の影響を含む代理値。','E1は利益・配当で説明しきれない資本増減。本案はQueriaの包括利益を直接使用。'],
'AR02':['新しい年次比較表に現れる過年度CFの再表示','最新の有価証券報告書の前年度比較行と、当時の年次原報告の営業CFを照合。最新提出前に発行体・年度が一致し、差が前年総資産の1%以上。上方差を買い、下方差を売る。提出後30市場日。','H195/S282は訂正開示の利益。新しい原提出の比較表が以前の原提出と違う場合にのみ比較する。'],
'AR03':['資本金への組み入れ変更と発行株数の分離','連続年度で発行株数の増減が1%以内、資本金は20%以上増減。現金を資本金に拘束する増加を買い、減少を売るとの仮説。開示後40日。資本金の変化率順。','E4は発行済株数と自己株数が同数動く案。法定資本と株数が別方向に変わる状況を使う。'],
'AR04':['利益に対する実効負担の急変','連続年度の税引前利益と親会社帰属利益が正、帰属利益/税引前利益が両年0～1。差が10ポイント以上なら負担が軽くなった側を買い、逆を売る。税以外に非支配持分を含む。開示後45日。','B3は営業外利益の寄与。税引前利益から株主帰属利益までの差を独立に評価。']}
def prepare(m):
    cols=['comprehensive_income','profit_attributable_to_owners','net_assets','operating_cash_flow','total_assets','total_issued_shares','capital_stock','profit_before_tax']
    f,facts=load(cols)
    current=facts[facts.year_offset==0].set_index('doc_id')
    past=facts[facts.year_offset==-1].set_index('doc_id')
    f['comparative_cf']=f.doc.map(past.operating_cash_flow).where(f.doc.map(past.fiscal_year)==f.prev_doc.map(current.fiscal_year))
    return group(f),m.dates
def signals(x,a):
    g,cal=a;f=g[x.entry].reindex(x.codes);delay=age(x,f,cal)
    def ratio(n,d,p=''):
        num=f[p+n].to_numpy();den=f[p+d].to_numpy()
        return num/np.where(den>0,den,np.nan)
    def r(p):
        return ratio('comprehensive_income','net_assets',p)-ratio('profit_attributable_to_owners','net_assets',p)
    past='previous_';cur=r('');old=r(past);diff=cur-old
    assets=f.previous_total_assets.to_numpy();rest=(f.comparative_cf-f.previous_operating_cash_flow).to_numpy()/np.where(assets>0,assets,np.nan)
    shares=f.total_issued_shares/f.previous_total_issued_shares.where(f.previous_total_issued_shares>0)-1
    cap=f.capital_stock/f.previous_capital_stock.where(f.previous_capital_stock>0)-1
    oldtax=ratio('profit_attributable_to_owners','profit_before_tax',past);tax=ratio('profit_attributable_to_owners','profit_before_tax')
    return dict(AR01=np.where((cur*old<0)&(abs(diff)>=.05)&(delay<=45),diff,np.nan),
        AR02=np.where((abs(rest)>=.01)&(delay<=30),rest,np.nan),
        AR03=np.where((abs(shares)<=.01)&(abs(cap)>=.2)&(delay<=40),cap,np.nan),
        AR04=np.where((tax>0)&(tax<=1)&(oldtax>0)&(oldtax<=1)&(abs(tax-oldtax)>=.1)&(delay<=45),tax-oldtax,np.nan))
