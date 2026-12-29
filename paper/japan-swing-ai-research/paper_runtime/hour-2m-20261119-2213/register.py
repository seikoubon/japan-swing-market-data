"""Reconcile completed batches, publish study-local results, and advance the master pointer once."""
import sys,json,html
from pathlib import Path
import numpy as np
import pandas as pd
from engine import R,OUT,START,now,sha,save
from annual import PREVIOUS
def uses_filed_values(key):
    return key[:2] in {'AR','BF','FC','DS','VM'} or key in {'SC03','SC05','SC06','DN02','DN04','DN05','PM03'}
def audit(folder,rows):
    for key in {r['id'] for r in rows}:
        previous_buy=None
        for mode in ('long','pair','cash'):
            r=next(r for r in rows if r['id']==key and r['account']==mode)
            p=folder/(key+'-'+mode);d=pd.read_csv(p/'daily.csv')
            assert len(d)==490 and d.start.iloc[0]==2e6 and d.day.iloc[0]=='2022-01-04' and d.day.iloc[-1]=='2023-12-29'
            assert np.allclose(d.start.iloc[1:],d.nav.iloc[:-1]) and np.allclose(d.start+d.pnl,d.nav)
            curve=np.r_[2e6,d.nav];year=[100*(g.nav.iloc[-1]/g.start.iloc[0]-1) for _,g in d.groupby(d.day.str[:4])]
            fills=d.buy+d.short;np.testing.assert_allclose([r['total'],r['dd'],r['annual22'],r['annual23'],r['mean_names'],r['utilization']],[100*(curve[-1]/2e6-1),100*(curve/np.maximum.accumulate(curve)-1).min(),*year,fills.mean(),100*d.utilization.mean()],atol=1e-8)
            assert r['days']==int((fills>0).sum()) and r['trades']==int(fills.sum()) and r['under_lot']==int(d.under_lot.sum())
            try:o=pd.read_csv(p/'orders.csv.gz',dtype={'code':str})
            except pd.errors.EmptyDataError:o=pd.DataFrame(columns=['day','side','code','shares','filled','pnl'])
            if len(o):
                assert (o.decision<o.day).all() and not o.duplicated(['day','code']).any()
                assert (o.groupby(['day','side']).size()<=5).all() and (o.shares%100==0).all() and (o.shares>0).all()
                if mode=='pair':pair_start=d.set_index('day').start
                start=d.set_index('day').start if mode!='cash' else pair_start
                slots=json.loads((folder/'freeze.json').read_bytes())['slots']['long' if mode=='long' else 'pair_per_side']
                side_budget=np.minimum(2e6,start.reindex(o.day).to_numpy())/(1 if mode=='long' else 2)
                qty=np.floor(side_budget/slots/(100*o.max_open_yen))*100
                assert np.array_equal(qty,o.shares) and np.allclose(o.shares*o.max_open_yen,o.reserved_yen)
                exp=np.where(o.filled>0,o.filled*(o.close_yen-o.open_yen)*np.where(o.side=='buy',1,-1),0)
                np.testing.assert_allclose(o.pnl,exp,atol=1e-4)
                np.testing.assert_allclose(o.groupby('day').pnl.sum().reindex(d.day,fill_value=0),d.pnl)
            elif mode=='pair':pair_start=d.set_index('day').start
            buy=o[o.side=='buy'][['day','code','shares','filled','pnl']].reset_index(drop=True)
            if mode=='pair':previous_buy=buy
            if mode=='cash':pd.testing.assert_frame_equal(previous_buy,buy,check_dtype=False)
    save(folder/'audit.json',dict(status='passed',sha=sha(folder/'results.json')))
def publish(final=False):
    groups=json.loads((OUT/'families.json').read_bytes())
    rows=[];plans={};batches=[]
    for p in sorted(OUT.glob('*/results.json')):
        d=json.loads(p.read_bytes());folder=p.parent;plan=json.loads((folder/'freeze.json').read_bytes());batches.append(folder.name)
        if not (folder/'audit.json').exists() or json.loads((folder/'audit.json').read_bytes())['sha']!=sha(p):audit(folder,d)
        for r in d:
            k=r['id'];rule=plan['rules'][k];plans[k]=rule;s=plan['slots']
            family=groups['related'].get(k,rule[0])
            r.update(batch=folder.name,mechanism=family,prior_family=k in groups['extensions'],rule=rule[1],prior_comparison=rule[2],uses_queria=uses_filed_values(k),
                     buy_slots=s['long' if r['account']=='long' else 'pair_per_side'],short_slots=s['pair_per_side'] if r['account']=='pair' else 0,
                     roundtrip_bp=0,short_borrow='未確認・全銘柄売建可と仮定' if r['account']=='pair' else '該当なし',
                     special_short_fee='未確認・0円を仮定' if r['account']=='pair' else '該当なし',closing_execution='日足引けを使用、個別の引け約定成立は未確認')
            rows.append(r)
    df=pd.DataFrame(rows);df.to_csv(OUT/'results.csv',index=False,encoding='utf-8-sig')
    cases=df[df.account!='cash'];reg=cases[cases.registered].sort_values('total',ascending=False);end=now()
    record=dict(start=START.isoformat(),asof=end.isoformat(),elapsed_seconds=(end-START).total_seconds(),status='終了' if final else '探索中',
      mechanisms=int(cases.mechanism.nunique()),new_mechanisms=int(cases[~cases.prior_family].mechanism.nunique()),rules=len(plans),cases=len(cases),
      controls=int((df.account=='cash').sum()),registered=len(reg),strategy_cases=len(cases),cash_controls=int((df.account=='cash').sum()),
      queria_cases=int(cases.uses_queria.sum()),queria_registered=int(reg.uses_queria.sum()),batches=batches,criteria=json.loads((OUT/'protocol.json').read_bytes())['registration'],
      prior_registry=sha(PREVIOUS/'registry.json'),queria=json.loads((PREVIOUS/'queria-data/provenance.json').read_bytes())['snapshot'],candidates=reg.astype(object).where(reg.notna(),None).to_dict('records'))
    record.update(executed_cases=int((cases.trades>0).sum()),untraded_cases=int((cases.trades==0).sum()),
        new_mechanisms_with_fills=int(cases[(~cases.prior_family)&(cases.trades>0)].mechanism.nunique()),
        registrations_by_account={a:int(n) for a,n in reg.account.value_counts().items()})
    if final:
        proofs={n:json.loads((OUT/n).read_bytes()) for n in ('study-audit.json','execution-review.json','filed-source-review.json')}
        assert all(v['status']=='passed' for v in proofs.values())
        assert set(batches)=={p.parent.name for p in OUT.glob('*/freeze.json')}
        assert proofs['study-audit.json']['batches'].keys()==set(batches)
        assert proofs['execution-review.json']['executions']==int(cases.trades.sum())
        assert proofs['execution-review.json']['capacity_sha']==sha(OUT/'account-capacity.csv')
        assert proofs['filed-source-review.json']['order_crosswalk_sha']==sha(OUT/'queria-order-filings.parquet')
        record['verification']={name:sha(OUT/name) for name in proofs}
    save(OUT/'registry.json',record)
    labels={'id':'ID','name':'仮説','account':'口座','annual22':'2022年 %','annual23':'2023年 %','total':'累積 %','dd':'最大DD %','days':'約定日','distinct':'実銘柄','mean_names':'銘柄/日','utilization':'稼働率 %','under_lot':'単元不足','excess':'対照差 pt','both_days':'両側約定日','locked':'引けロック'}
    def table(t):
        v=t[list(labels)].copy();v.account=v.account.map(dict(long='買い',pair='併用',cash='買い＋現金'))
        return v.rename(columns=labels).to_html(index=False,float_format=lambda n:f'{n:.2f}',na_rep='—',border=0)
    details=''.join('<details><summary>'+html.escape(k+' '+v[0])+'</summary><p>'+html.escape(v[1])+'</p><p>既存案との関係　'+html.escape(v[2])+'</p></details>' for k,v in plans.items())
    page=f"""<!doctype html><html lang="ja"><meta charset="utf-8"><title>200万円口座の寄り引け継続探索</title><style>body{{font:15px/1.7 "Yu Gothic UI",sans-serif;margin:30px;color:#18382f}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:5px;border-bottom:1px solid #ccd8d1;text-align:right}}td:nth-child(2){{text-align:left}}summary{{cursor:pointer}}</style><h1>200万円口座の寄り引け継続探索</h1><p>{START:%H:%M:%S}〜{end:%H:%M:%S} JST。新規{record['new_mechanisms']}系統、合計{record['mechanisms']}系統、{len(plans)}ルール・{len(cases)}案、現金対照{record['controls']}件。仮登録{len(reg)}案。</p><p>2022〜2023年の490営業日、往復0bp、100株単位。発注予算は各戦略の前日引け残高と200万円の小さい方。併用はその半分ずつで、現金対照へ同じ買い注文・株数・約定を複製。空き枠は現金。売建可否・特別料・引け注文成立は未確認。売建可、特別料0円と仮定。</p><h2>仮登録</h2>{table(reg) if len(reg) else '<p>該当なし</p>'}<p>{html.escape(record['criteria'])} 銘柄/日・稼働率は無取引日を含む。単元不足は順位を繰り下げた延べ数。</p><h2>全案と現金対照</h2>{table(df)}<h2>ルールと先行案</h2>{details}<p><a href="results.csv">全数値</a>　<a href="registry.json">仮登録台帳</a>　<a href="protocol.json">共通条件</a>　<a href="families.json">系統の集計</a></p></html>"""
    filed=json.loads((PREVIOUS/'queria-data/provenance.json').read_bytes())
    coverage=pd.read_csv(PREVIOUS/'queria-data/annual_coverage.csv').query("universe=='eligible'")
    rates='、'.join(f"{int(row.year)}年 {int(row.usable):,}/{int(row.target):,}（{row.weighted_pct:.2f}%）" for row in coverage.itertuples())
    extra=f'''<h2>財務データと照合</h2><p>Queria保存版 <code>{html.escape(filed['snapshot'].split('/')[-1])}</code>。適格な取引対象の年次営業CFは月初の延べ銘柄数で{rates}。各ルールでは必要な項目が揃う場合だけ使い、提出日・発行体・訂正書類を照合。訂正後の値を確認できない原報告は次の提出まで欠損。原提出当日の抽出値は独立照合していない。</p><p>今回の探索では、売買のない日も日数・稼働率の分母に含めた。売買日は490日のうち1件以上約定した日。現金対照の買い注文・株数は併用側の前日残高から決めて複製した。結果はすべて探索期間内。技術的に無効だった初回処理は件数から除外した。</p><p><a href="study-audit.json">検算・原本ハッシュ</a>　<a href="queria-order-filings.parquet">財務データ利用約定と書類の対応</a>　<a href="technical-attempts/notes.txt">計算準備時の修正</a></p>'''
    capacity=OUT/'account-capacity.csv'
    if capacity.exists():
        cap=pd.read_csv(capacity);keys=reg[['id','account','batch','buy_slots','short_slots']]
        c=keys.merge(cap,on=['id','account'],validate='one_to_one')
        links=[]
        for row in c.itertuples():
            path=html.escape(f'{row.batch}/{row.id}-{row.account}/',quote=True)
            links.append(f'<a href="{path}daily.csv">日別残高</a>・<a href="{path}orders.csv.gz">注文</a>')
        data=c[['id','account','buy_slots','short_slots','inactive_days','names_per_active_day','full_days','buy_only_days','short_only_days','both_days','under_lot']].copy()
        data.account=data.account.map(dict(long='買い',pair='併用'));data['links']=links
        data.columns=['ID','口座','買い枠','売り枠','無取引日','取引日の平均銘柄','満枠日','買いのみ日','売りのみ日','両側約定日','単元不足','台帳']
        extra+=f'<h2>200万円での組みやすさ</h2><p>全{len(cases)}案中、1件以上約定したのは{record["executed_cases"]}案。新規{record["new_mechanisms"]}系統中{record["new_mechanisms_with_fills"]}系統に約定あり。満枠日は買い単独で全買い枠、併用で買いと売りの全枠が約定した日。</p>'
        extra+=data.to_html(index=False,escape=False,border=0,float_format=lambda n:f'{n:.2f}')
        extra+='<p><a href="account-capacity.csv">全案の注文・約定集計</a>　<a href="execution-review.json">株数・資金枠・繰下げ照合</a>　<a href="filed-source-review.json">財務書類原本との照合</a></p>'
    check=OUT/'budget-comparison.json'
    if check.exists():
        b=json.loads(check.read_bytes())
        extra+=f'<p>前回のコードでは現金対照の残高でも併用枠を制限していた。今回は指定式どおり、併用の片側予算を min(200万円, 併用口座の前日引け残高) ÷ 2 とした。今回の注文に旧上限を当てると、{b["cases_with_affected_submitted_orders"]}案で計{b["orders"]:,}件の注文株数が変わる。<a href="budget-comparison.csv">案別の予算差</a></p>'
    page=page.replace('<h2>全案と現金対照</h2>',extra+'<h2>全案と現金対照</h2>')
    (OUT/'report.html').write_text(page,encoding='utf8')
    if final:
        # The study-local registry remains valid even if another study was advanced concurrently.
        master=R/'research-ledger-index.json';idx=json.loads(master.read_bytes());previous=PREVIOUS.name+'/registry.json';dest=OUT.name+'/registry.json'
        if idx['latest'] not in [previous,dest]:raise RuntimeError('Research index changed concurrently')
        if idx['latest']==previous:idx.setdefault('previous_studies',[]).append(dict(registry=previous,report=idx['latest_report'],counts=idx['latest_counts'],updated_local=idx['updated_local'],caution=idx['caution']))
        idx.update(latest=dest,latest_report=OUT.name+'/report.html',updated_local=record['asof'],latest_counts={k:record[k] for k in ['mechanisms','new_mechanisms','rules','cases','controls','registered','strategy_cases','cash_controls','queria_cases','queria_registered']});save(master,idx)
    print(record['status'],record['new_mechanisms'],len(cases),len(reg),flush=True)
if __name__=='__main__':publish('--final' in sys.argv)
