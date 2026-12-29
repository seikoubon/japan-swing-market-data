"""Record the final-period cutoff and paper-screen criteria before replay."""

from pathlib import Path
import sys

import duckdb

OUT = Path(__file__).resolve().parent
REPORTS = OUT.parent
ROOT = REPORTS.parent
PREVIOUS = REPORTS / 'swing-shared-account-20261121'
DATA = ROOT.parent / 'japan-swing-trading/data/clean'
sys.path.insert(0, str(PREVIOUS))
import run_shared as shared

original = shared.original
FIXED = OUT / 'fixed-2026.json'


def freeze():
    if FIXED.exists():
        raise FileExistsError(FIXED)
    candidates = PREVIOUS / 'final-candidates.json'
    previous = original.load(candidates)
    source = PREVIOUS / 'fixed-protocol.json'
    assert original.sha(source) == previous['source_protocol_sha256']
    parents = original.load(source)
    configs = previous['candidates']
    assert len(configs) == 3 and configs[0]['account'] == 'JE01+NZ001'
    for item in configs:
        assert item['order_priority'] == parents['priority']
        assert item['cash_and_slots'] == parents['account']
        for key, settings in item['strategies'].items():
            assert settings['hold'] == parents['strategies'][key]['hold']
            assert settings['weight'] == 1 / len(item['strategies'])
    with duckdb.connect(config={'threads': 2}) as db:
        paths = [str(p) for p in sorted((DATA / 'prices').glob('2026-*.parquet'))]
        first, last, sessions = db.execute(
            'SELECT min(Date)::varchar, max(Date)::varchar, count(DISTINCT Date) FROM read_parquet(?)',
            [paths]).fetchone()
        indices = [str(p) for p in sorted((DATA / 'indices').glob('2026-*.parquet'))]
        index_last = db.execute("SELECT max(Date)::varchar FROM read_parquet(?) WHERE Code='0000'", [indices]).fetchone()[0]
    assert first.startswith('2026-') and last == index_last
    original.save(FIXED, {
        'fixed_jst': original.now(), 'period': [first, last], 'sessions': sessions,
        'source_candidate_sha256': original.sha(candidates), 'source_protocol_sha256': original.sha(source),
        'focus': 'JE01+NZ001', 'comparison_single': 'NZ001', 'accounts': configs,
        'capital': parents['capital'], 'lot': parents['lot'], 'slots': parents['global_slots'],
        'roundtrip_bp': parents['roundtrip_bp'], 'order_priority': parents['priority'], 'account_rules': parents['account'],
        'paper_screen': ['評価日時点の口座損益 > 0', '実際の建玉額・取引日に対応したTOPIX超過 > 0',
                         '同期間の最大DDがNZ001単独より浅い'],
        'adjudication': '3点とも満たせばペーパートレードに進む候補。資料欠損または期末時価が確定できない場合は、'
                        '該当する結果に注記し、判定への影響を確認する。',
        'evaluation_cutoff': '取得済み株価・TOPIXの最終営業日引け。運用を続けた場合と同じ発注のため、'
                             '予定決済日が評価日より後でも買う。評価日までの通常決済だけ実現損益、'
                             '残りは評価日引けの時価と取得額の差を含み損益。期末の強制決済なし。',
        'benchmark': '取引対応TOPIXは決済済みを各建て日寄りから決済日引け、期末保有を建て日寄りから評価日引け。'
                     '持ちっぱなしは初日の指数寄りに200万円相当。価格指数0000。',
        'metrics': parents['metrics'],
    })
    print(f'Frozen {first} through {last}, {sessions} sessions, prior portfolio rules preserved.')


if __name__ == '__main__':
    freeze()
