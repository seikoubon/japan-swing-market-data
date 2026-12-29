"""Project the prospective paper books into the established diary export."""
import json
from pathlib import Path

def _practical(root,records,plans,make_record,trade,holding):
    book=root/'output/paper-practical'
    register=book/'accounts.json'
    if not register.is_file():return []
    cfg=json.loads(register.read_bytes());capital=cfg['capital_each'];members=cfg['accounts']
    held={name:{} for name in members}
    for name in members:
        records.append(make_record(cfg['registered'][:10],name,'登録済み・開始前',0,0,nav=capital,base=capital,realized=0,holdings=0,
                      refreshed=cfg['registered'],notice=f"運用開始 {cfg['first_day']}。初期現金500万円、執行コスト未計測。"))
    for path in sorted(book.glob('20??-??-??')):
        day=path.name;plan_file=path/'plan.json';closed=path/'closing.json'
        if plan_file.is_file():
            p=json.loads(plan_file.read_bytes())
            target=next((g for g in plans if g['date']==day),None)
            if target is None:
                target={'date':day,'as_of':p['decision'],'accounts':[]};plans.append(target)
            for name,g in p['accounts'].items():
                when='大引け（後場引成）' if g['buy_session']=='close' else '寄り付き'
                rows=[dict(code=c,company='',side='buy',timing=when,shares=q,strategy='') for c,q,b,r in g['buy']]
                rows += [dict(code=c,company='',side='sell',timing='寄り付き決済',shares=held[name].get(c,{}).get('q'),strategy='') for c in g['sell_open']]
                target['accounts'].append(dict(account=name,rows=rows,prepared_jst=p['filed'],note='受渡済み余力で事前予約。寄り売り代金は当日の買付に使用しない。'))
        if not closed.is_file():continue
        data=json.loads(closed.read_bytes())
        for name,key in members.items():
            s=data['states'][name];held[name]=s['held'];orders=[r for r in data['logs'].get('orders',[]) if r[0]==key]
            exits=[r for r in data['logs'].get('trades',[]) if r[0]==key]
            confirmed=[r for r in exits if r[-1] not in ('unconfirmed_last_mark','confirmed_amount_payment_unknown')]
            pnl={r[1]:r[7] for r in confirmed}
            realized=sum(r[7] for r in confirmed if r[7] is not None)
            if (len(confirmed)!=len(exits) or any(r[7] is None for r in confirmed)
                    or any(r[4]=='sell' and r[9]>0 and pnl.get(r[3]) is None for r in orders)):
                realized=None
            trades=[trade(r[3],r[4],'日足理論約定' if r[9]>0 else '未成立',shares=r[6],entry=r[9] if r[4]=='buy' and r[9] else None,
                    exit_price=r[9] if r[4]=='sell' and r[9] else None,pnl=pnl.get(r[3]) if r[4]=='sell' else None,reason=r[5]) for r in orders]
            positions=[holding(c,v['q'],v['cost'],v['entry'],bool(v.get('unlisted_review'))) for c,v in held[name].items()]
            claims=[c for c in s['rights'] if not c['paid']]
            note='日足モデルの理論約定。実測執行コストは未計測。'
            if reference := data.get("reconstruction"):
                note = reference["note"] + " " + note
            if claims:note+=f" 現金化前の権利 {len(claims)}件・評価額{sum(c['value'] for c in claims):,.0f}円。買付余力には含めません。"
            if any(p.get('unlisted_review') for p in held[name].values()):note+=' 銘柄マスターから消えた保有株の権利条件を確認中。'
            row=make_record(day,name,data['status'],len(orders),sum(r[9]>0 for r in orders),nav=s['nav'],base=capital,realized=realized,
                            holdings=len(positions),positions=positions,trades=trades,refreshed=data['filed'],notice=note)
            row['daily']=s['nav']-data['previous'][name];records.append(row)
    plans.sort(key=lambda g:g['date'])
    return [dict(id=name,group='実践的売買手法',stopped=None) for name in members]


def extend(root, records, plans, make_record, trade, holding):
    from scripts.paper_earnings.plan_view import apply_journal_plans
    from scripts.paper_rotation_journal import append_rotation
    from scripts.paper_legacy_shared_journal import append_shared

    accounts = _practical(root, records, plans, make_record, trade, holding)
    accounts.extend(append_rotation(root, records, plans, make_record, trade, holding))
    accounts.extend(append_shared(root, records, plans, make_record, trade, holding))
    apply_journal_plans(root, plans)
    from scripts.paper_pbr_journal import append_pbr
    accounts.extend(append_pbr(root, records, plans, make_record, trade, holding))
    from scripts.paper_buyback_journal import append_buyback
    accounts.extend(append_buyback(root, records, make_record, trade))
    from scripts.paper_taiwan_journal import append_taiwan
    accounts.extend(append_taiwan(root, records, plans, make_record, trade, holding))
    from scripts.paper_alpha import append_alpha
    accounts.extend(append_alpha(root, records, plans, make_record, trade, holding))
    from scripts.paper_journal_results import annotate_results
    annotate_results(records)
    return accounts
