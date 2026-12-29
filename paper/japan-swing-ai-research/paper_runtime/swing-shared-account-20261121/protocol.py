"""Record shared-account rules and source identities before the comparison."""

from itertools import combinations
from pathlib import Path
import sys

import pandas as pd

OUT = Path(__file__).resolve().parent
REPORTS = OUT.parent
ARCHIVE = REPORTS / 'swing-holdout-20261120'
sys.path.insert(0, str(ARCHIVE))
import run_holdout as original

HOLDS = {'NZ001': 10, 'OF001': 5, 'JE01': 5, 'K06': 5}
FIXED = OUT / 'fixed-protocol.json'
CAPITAL = 2_000_000
SLOTS = 5
YEARS = ('2024', '2025')


def freeze():
    if FIXED.exists():
        raise FileExistsError(FIXED)
    prior_plan = original.load(ARCHIVE / 'fixed-protocol.json')
    roster = ARCHIVE / 'fixed-candidates.csv'
    assert original.sha(roster) == prior_plan['roster_sha256']
    table = pd.read_csv(roster, dtype={'id': str})
    plans = {}
    for key, hold in sorted(HOLDS.items()):
        (record,) = table.loc[table['id'].eq(key) & table['hold_days'].eq(hold)].to_dict('records')
        case = ARCHIVE / 'cases' / key
        payload = case / str(hold) / 'summary.json'
        evidence = case / 'inputs/evidence.json'
        status = original.load(payload)
        assert status['verdict'] == '両年通過' and status['hold_days'] == hold and status['id'] == key
        assert record['buy_slots'] == SLOTS and record['short_slots'] == 0
        source = Path(record['baseline_source'])
        assert original.sha(source) == record['source_sha256']
        records = [payload, evidence, source, case / str(hold) / 'daily.csv',
                   case / str(hold) / 'orders.csv.gz', case / str(hold) / 'trades.csv.gz']
        if key == 'K06':
            audit = ARCHIVE / 'k06-timing-audit/verification.json'
            audit_result = original.load(audit)
            assert audit_result['verdict'] == '混入なし'
            assert audit_result['rank_signature'] == original.load(evidence)['rank_signature']
            records.append(audit)
        plans[key] = {'hold': hold, 'name': record['name'],
                      'sources': {str(path): original.sha(path) for path in records}}
    period = prior_plan['evaluation_period']
    assert period == ['2024-01-04', '2025-12-30']
    configs = [{'id': '+'.join(keys), 'members': keys, 'capital_fraction': 1 / size}
               for size in (1, 2, 3) for keys in combinations(sorted(HOLDS), size)]
    original.save(FIXED, {
        'fixed_jst': original.now(), 'period': period, 'reserved_year': 2026,
        'capital': CAPITAL, 'lot': 100, 'roundtrip_bp': 0, 'global_slots': SLOTS,
        'strategies': plans, 'configurations': configs,
        'archived_protocol_sha256': original.sha(ARCHIVE / 'fixed-protocol.json'),
        'account': '共通現金・同時保有5枠。各案の原順位・保有日数・決済処理を維持。'
                   '発注総予算は前日引け純資産と200万円の小さい方。'
                   '各戦略の取得原価とその朝の予約額を、発注総予算の等分額以内に抑える。'
                   '余った戦略予算の融通なし。1注文の上限は発注総予算の5分の1、共通現金と流動性でも制約。'
                   '100株に届かなければ繰り下げ。当日引けで空く資金・枠は翌営業日寄りから使う。',
        'priority': '各戦略の原順位を保ち、各順位ごとに戦略を1巡する。戦略ID昇順を基本とし、'
                    '検証初日を0とする営業日番号を戦略数で割った余りだけ開始戦略を繰り上げる。'
                    '既保有と当朝予約済みの銘柄を飛ばし、同一銘柄は発注可能だった最初の戦略に帰属。'
                    '寄値が前日終値+3%超などで未約定になっても、同じ朝には補充しない。',
        'benchmark': '取引対応TOPIXは各建玉の取得額と建て日寄り・決済日引けに合わせる。'
                     '持ちっぱなしTOPIXは初日の寄りに200万円を投じ、以降は日々の指数終値で時価評価。配当なしの指数0000。',
        'metrics': '年・月の損益は期首からの引け純資産差、最大DDは期首を高値候補に含む。'
                   '高値回復は高値引けから同額以上へ戻るまでの営業日数。'
                   '最大DDの谷から回復までの日数と、最長の高値未回復期間も出す。'
                   '期末まで未回復は観測下限として扱う。投資比率・銘柄・業種の集中は引け時点の保有額。'
                   '相殺月は共通口座内の戦略別時価損益に黒字と赤字が混在した月。'
                   '相殺額は黒字合計と赤字絶対額の小さい方。約定件数は買い約定行。',
        'selection': '未確定のない組み合わせを対象とし、両年で口座黒字・取引対応TOPIX超過を確認。'
                     '最も利益を残した構成内の単独案と比較し、最大DDと最長高値未回復期間の改善を優先する。'
                     '利益維持率と全4案中の最良単独、およびTOPIX持ちっぱなしとの差も併記する。',
    })
    print(f'Frozen {len(configs)} accounts at {original.now()}')


if __name__ == '__main__':
    freeze()
