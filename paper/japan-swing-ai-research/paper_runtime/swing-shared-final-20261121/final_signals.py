"""Restore the four frozen rankings with their contemporaneous 2026 publications."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from boj_sources import CACHE as PUBLIC, INDEX_URL, locate, released
from freeze import OUT, REPORTS, original


def verified_boj(end, labels, dest):
    index = released(end)
    facts, proven, revisions, audit = {}, {}, [], []
    for day, info in sorted(index.items()):
        path = locate(day)
        piece = {'observation': day, **info}
        if not path.exists():
            audit.append({**piece, 'excluded': '確報ファイル欠損'})
            continue
        book = load_workbook(path, read_only=True, data_only=True)
        sheet = book.active
        sheet.reset_dimensions()
        rows = list(sheet.values)
        book.close()
        stamp = f'{int(day[5:7])}月{int(day[8:10])}日'
        is_final = any('確' in str(row[7] or '') and '報' in str(row[7] or '') for row in rows[:12] if len(row) > 7)
        is_match = any(stamp in str(val) for val in rows[3])
        if not is_final or not is_match:
            audit.append({**piece, 'excluded': '確報か対象日を照合できない'})
            continue
        result = {}
        for row in rows:
            for label, name in labels.items():
                if label in row and len(row) > 7 and isinstance(row[7], (int, float)) and np.isfinite(row[7]):
                    assert name not in result
                    result[name] = float(row[7])
        if info['revision_notice_in_row'] or any('訂正' in str(v) or '修正' in str(v) for row in rows for v in row):
            revisions.append(day)
            audit.append({**piece, 'excluded': '訂正記録あり'})
            continue
        if len(result) != len(labels):
            audit.append({**piece, 'excluded': '残高の欄を確認できない'})
            continue
        facts[day] = result
        proven[day] = info['published_date']
        audit.append({**piece, **result, 'sha256': original.sha(path), 'excluded': None})
    original.save(dest / 'boj-2026-publication.json', {'index': INDEX_URL, 'expected': len(index),
                  'accepted': len(facts), 'records': audit})
    return pd.DataFrame.from_dict(facts, orient='index'), proven, revisions


def bank(market, prior, dest, adapt):
    import holdout_financial as original_financial
    end = str(market.dates[-1])
    field_panel = adapt(original_financial.queria_panel, (
        ("where submit_datetime < '2026-01-01'", f"where submit_datetime < '{end}'"),
        ("where filing_submitted_at < '2026-01-01'", f"where filing_submitted_at < '{end}'"),
    ), OUT=dest)
    financial, proof = field_panel(market, 'NZ001')
    manifest = original.load(original_financial.SNAP / 'manifest.json')
    roster = original.OUT / 'fixed-candidates.csv'
    table = pd.read_csv(roster)
    spec = table.loc[table['id'].eq('NZ001') & table['hold_days'].eq(10)].iloc[0]
    path = Path(spec['baseline_source'])
    assert original.sha(path) == spec['source_sha256']
    mod = prior.read_module('final_reserve_compliance', path, dest)
    new, dates, revisions = verified_boj(end, mod.LABELS, dest)
    state = adapt(original_financial.boj, (
        ('    data=pd.concat([original,new]).sort_index()',
         '    publication.update(final_dates)\n    has_revision.extend(final_revisions)\n'
         '    data=pd.concat([original,new,final_observations]).sort_index()'),
    ), OUT=dest, final_dates=dates, final_revisions=revisions, final_observations=new)
    (all_dates, matrix), evidence = state(market, mod)
    missing_rows = pd.read_csv(dest / 'input-evidence/NZ001-boj-days.csv').loc[lambda f: f['score'].isna(), 'entry']
    return lambda day: mod.signals(day, (all_dates, matrix, financial))['NZ001'], {
        'source_sha256': original.sha(path), 'registered_roster_sha256': original.sha(roster),
        'queria': proof, 'queria_latest_filing_date': manifest['last_filing'], 'boj': evidence,
        'market_days_without_usable_boj_score': missing_rows.tolist(),
    }


def disclosures(market, prior, dest, adapt):
    import material_adapter as existing
    end = str(market.dates[-1])
    plan, spec = prior.protocol_for('JE01')
    path = REPORTS / spec['archive'] / (spec['module'] + '.py')
    assert original.sha(path) == spec['source_sha256']
    with prior.context(path.parent, dest, True):
        mod = prior.read_module('final_disclosure_windows', path, dest)
        financial = adapt(existing.financial_frame, (
            ('"2025-12"', f'"{end[:7]}"'), ('"2025-12-30"', f'"{end}"'),
            ('"2024-01-01"', '"2026-01-01"'),
        ))
        with patch.object(existing, 'financial_frame', financial):
            scorer, source = existing.earnings(mod, market, dest)
    return scorer, {'disclosures': source['provenance'], 'source_sha256': original.sha(path),
                    'registered_spec_sha256': original.sha(plan)}


def power(market, dest, adapt):
    import market_materials as existing
    end = str(market.dates[-1])
    list_2026 = PUBLIC / 'spot-2026.csv'
    source = adapt(existing.power_model, (
        ('for y in (2023,2024,2025)])',
         'for y in (2023,2024,2025)] + [pd.read_csv(final_power, usecols=fields, encoding="cp932")])'),
        ('"2025/12/31"', f'"{end.replace("-", "/")}"'), ('"2025-12-31"', f'"{end}"'),
        ('r["release_id"] >= "2024-01-01"', 'r["release_id"] >= "2026-01-01"'),
    ), final_power=list_2026)
    scorer, evidence = source(market, dest)
    return scorer, {'power': evidence['provenance'], 'file_sha256': original.sha(list_2026)}


def restore(market):
    sys.path.insert(0, str(original.PRIOR))
    prior = original.module('runner', original.PRIOR / 'runner.py')
    prior.engine.panels = lambda data: data.sectors
    adapt = original.module('final_source_adapter', REPORTS / 'swing-practical-holdout-20261121/run.py').adapt
    days = {t: prior.engine.Day(market, t, market.sectors) for t in market.sessions}
    books = {}
    for key in ('NZ001', 'JE01', 'K06', 'OF001'):
        dest = OUT / 'inputs' / key
        (dest / 'input-evidence').mkdir(parents=True, exist_ok=True)
        if key == 'NZ001':
            scorer, evidence = bank(market, prior, dest, adapt)
        elif key == 'JE01':
            scorer, evidence = disclosures(market, prior, dest, adapt)
        elif key == 'OF001':
            scorer, evidence = power(market, dest, adapt)
        else:
            scorer, evidence = original.restore_scores(key, market, prior, dest)
            archive = original.load(original.OUT / 'k06-timing-audit/verification.json')
            assert archive['verdict'] == '混入なし'
        book = original.RankBook(market)
        files = []
        for t, day in days.items():
            rank = original.rank_day(day, scorer(day), False)
            if rank.size:
                book.days[t] = rank
                files.extend((day.entry, n, market.codes[j-1]) for n, j in enumerate(rank, 1))
        pd.DataFrame(files, columns=['execution_date', 'rank', 'code']).to_csv(dest / 'ranks.csv.gz', index=False)
        original.save(dest / 'signal-evidence.json', {
            **evidence, 'rank_signature': original.account.signature(book, (5, 0), 1., None),
            'signal_mornings': len(book.days), 'ranked_candidates': len(files),
            'last_signal_date': str(market.dates[max(book.days)]) if book.days else None,
        })
        books[key] = book
        print(f'{key}: {len(book.days)} ranked mornings and {len(files)} candidates', flush=True)
    return books
