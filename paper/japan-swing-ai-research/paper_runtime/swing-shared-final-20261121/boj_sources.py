"""Collect only the daily BOJ final-release workbooks referenced by the saved official index."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import unescape
from pathlib import Path
import re
from time import sleep
from urllib.request import Request, urlopen

from freeze import FIXED, OUT, ROOT, original

BOJ = 'https://www.boj.or.jp'
INDEX_URL = BOJ + '/statistics/boj/fm/juq/d_release/jd/2026/index.htm'
CACHE = ROOT / 'paper_runtime/paper-holdout-20261120/source-cache'
DOWNLOADS = OUT / 'sources/boj-2026'


def released(end):
    text = (CACHE / 'boj-jd-2026.html').read_text(encoding='utf8')
    entries = {}
    for row in re.findall(r'<tr\b.*?</tr>', text, flags=re.I | re.S):
        match = re.search(r'href="(/statistics/boj/fm/juq/d_release/jd/2026/jd(2026\d{4})\.xlsx)"', row)
        if not match:
            continue
        header = unescape(re.sub('<[^>]*>', '', row.split('</td>', 1)[0]))
        stamp = re.search(r'(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日', header)
        assert stamp, row
        day = date.fromisoformat(match[2]).isoformat()
        published = date(*map(int, stamp.groups())).isoformat()
        assert day < published
        if published < end:
            assert day not in entries
            entries[day] = {'published_date': published, 'url': BOJ + match[1],
                            'revision_notice_in_row': bool(re.search('訂正|修正', header))}
    assert entries
    return entries


def locate(day):
    local = CACHE / 'boj' / f'{day}.xlsx'
    return local if local.exists() else DOWNLOADS / f'{day}.xlsx'


def fetch(item):
    day, row = item
    path = locate(day)
    if path.is_file():
        return day, '保存済み'
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(Request(row['url'], headers={'User-Agent': 'Historical market research'}), timeout=20) as reply:
                payload = reply.read(300_000)
                if reply.geturl() != row['url'] or not payload.startswith(b'PK') or len(payload) >= 300_000:
                    raise ValueError('Unexpected workbook response')
            tmp = path.with_suffix('.tmp')
            tmp.write_bytes(payload)
            tmp.replace(path)
            return day, '取得'
        except (OSError, ValueError) as error:
            if attempt == 2:
                return day, f'{type(error).__name__}: {error}'
            sleep(attempt + 1)


if __name__ == '__main__':
    entries = released(original.load(FIXED)['period'][-1])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(fetch, sorted(entries.items())))
    original.save(OUT / 'boj-downloads.json', {'index_url': INDEX_URL, 'attempted': len(results), 'status': results})
    missing = [day for day in entries if not locate(day).is_file()]
    print(f'{len(entries)-len(missing)}/{len(entries)} BOJ workbooks available. Missing {missing}.', flush=True)
