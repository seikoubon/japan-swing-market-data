"""Document the precise budget convention relative to the archived simulator; no alternate P&L calculation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from engine import OUT,save
def report():
    totals=[]
    for p in sorted(OUT.glob('*/results.json')):
        f=p.parent;freeze=json.loads((f/'freeze.json').read_bytes());slots=freeze['slots']['pair_per_side']
        for k in freeze['rules']:
            pair=pd.read_csv(f/(k+'-pair')/'daily.csv').set_index('day');cash=pd.read_csv(f/(k+'-cash')/'daily.csv').set_index('day')
            required=pair.start.clip(upper=2_000_000)/2
            archived=np.minimum(required,cash.start/2)
            active=pair.submitted>0;different=required-archived>1e-7
            path=f/(k+'-pair')/'orders.csv.gz'
            try:o=pd.read_csv(path,usecols=['day','max_open_yen','shares'])
            except (pd.errors.EmptyDataError,ValueError):
                if active.any():raise
                o=pd.DataFrame(columns=['day','max_open_yen','shares'])
            number=0
            if len(o):
                q=np.floor(archived.reindex(o.day).to_numpy()/slots/(100*o.max_open_yen))*100
                number=int((q!=o.shares).sum())
            totals.append(dict(id=k,days_cash_could_limit=int(different.sum()),submitted_days_cash_could_limit=int((different&active).sum()),submitted_orders_smaller_at_old_limit=number))
    v=pd.DataFrame(totals);v.to_csv(OUT/'budget-comparison.csv',index=False,encoding='utf-8-sig')
    save(OUT/'budget-comparison.json',dict(pair_cases=len(v),cases_with_affected_submitted_orders=int((v.submitted_orders_smaller_at_old_limit>0).sum()),orders=int(v.submitted_orders_smaller_at_old_limit.sum()),
         note='前回実装は併用の片側上限を200万円・併用残高・現金対照残高の最小値の1/2としていた。今回は指示どおり200万円と併用残高の最小値の1/2。現金対照は発注した買いを複製。比較件数は今回の既決注文に旧上限を機械的に適用して数量が変わる件数。旧方式の別成績は生成しない。'))
if __name__=='__main__':report()
