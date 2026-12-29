"""Only reads local input or GETs immutable blobs from a pinned R2 manifest."""
import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb

from ..catalog import MARKETS
from ..lake import atomic, canonical, digest
from ..research import quoted_path
from ..storage import Storage


def fingerprint(root):
    files = sorted(p for name in ('prices', 'master', 'calendar', 'indices')
                   for p in (Path(root) / 'clean' / name).glob('*.parquet'))
    if not files:
        raise ValueError('No local Parquet inputs')
    manifest = {}
    for p in files:
        with p.open('rb') as stream:
            manifest[p.relative_to(root).as_posix()] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return digest(canonical(manifest))


def pull_subset(root, start, end, source_manifest=None):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use a new empty input directory to pin a snapshot')
    s = Storage(root)
    t = perf_counter()
    if source_manifest:
        raw = Path(source_manifest).read_bytes()
        pinned = json.loads(raw)
        manifest = {'files': pinned['selected_files']}
    else:
        raw = s.s3.get_object(Bucket=s.bucket, Key=s.key('latest.json'))['Body'].read()
        manifest = json.loads(raw)
    selected = {}
    for path, sha in manifest['files'].items():
        match = re.fullmatch(r'clean/(prices|master|calendar|indices)/(\d{4}-\d{2})\.parquet', path)
        if match and start[:7] <= match[2] <= end[:7]:
            if not re.fullmatch('[a-f0-9]{64}', sha):
                raise ValueError('Invalid blob hash')
            selected[path] = sha
    if not selected:
        raise ValueError('No matching snapshot files')
    def restore(item):
        path, sha = item
        # Four concurrent transfers; keep a free-space margin and verify every blob.
        response = s.s3.get_object(Bucket=s.bucket, Key=s.key('blobs/' + sha))
        if response['ContentLength'] + 512 * 1024**2 > shutil.disk_usage(root).free:
            raise ValueError('Insufficient disk space for selected snapshot')
        body = response['Body'].read()
        if digest(body) != sha:
            raise ValueError('Snapshot checksum mismatch')
        atomic(root / path, body)
        return len(body)
    total = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, size in enumerate(pool.map(restore, selected.items()), 1):
            total += size
            if i % 50 == 0:
                print(json.dumps({'downloaded_files': i, 'total_files': len(selected),
                                  'bytes': total}), flush=True)
    metadata = {'manifest_hash': pinned['manifest_hash'] if source_manifest else digest(raw),
                'selection_manifest_hash': digest(raw) if source_manifest else None, 'selected_files': selected,
                'download_bytes': total, 'download_seconds': perf_counter() - t}
    atomic(root / 'backtest-source.json', canonical(metadata))
    return metadata


class Source:
    def __init__(self, root, start, end, codes=None, include_high=False, include_execution=False):
        self._resources = ExitStack()
        try:
            scratch = Path(self._resources.enter_context(TemporaryDirectory(prefix='swing-backtest-')))
            self.con = self._resources.enter_context(duckdb.connect(config={
                'threads': 2, 'memory_limit': '2GB', 'temp_directory': str(scratch / 'spill'),
            }))
            self._load(root, start, end, codes, include_high, include_execution)
        except BaseException:
            self.close()
            raise

    def _load(self, root, start, end, codes, include_high, include_execution):
        self.read_seconds = 0
        self.root = Path(root)
        for name in ('prices', 'master', 'calendar'):
            pattern = Path(root) / 'clean' / name / '*.parquet'
            if not list(pattern.parent.glob('*.parquet')):
                raise ValueError(f'Missing {name} input')
            self.con.execute(f'CREATE VIEW {name} AS SELECT * FROM read_parquet({quoted_path(pattern)}, '
                             'union_by_name=true)')
        for name, keys in [('prices', 'Date,Code'), ('master', 'Date,Code'), ('calendar', 'Date')]:
            if self.con.execute(f'SELECT 1 FROM {name} GROUP BY {keys} HAVING count(*)>1 LIMIT 1').fetchone():
                raise ValueError(f'Duplicate {name} primary key')
        self.con.execute("""CREATE TEMP TABLE sessions AS SELECT Date, row_number() OVER(ORDER BY Date) n
          FROM calendar WHERE HolDiv IN ('1','2')""")
        missing = self.con.execute('''SELECT s.Date FROM sessions s LEFT JOIN master m USING(Date)
          WHERE s.Date BETWEEN ? AND ? GROUP BY s.Date HAVING count(m.Code)=0''', [start, end]).fetchall()
        if missing:
            raise ValueError('Missing daily master snapshots')
        self.con.execute('''CREATE TEMP TABLE membership AS WITH seq AS (
          SELECT m.Date,m.Code,m.Mkt,m.ProdCat, s.n, lag(s.n) OVER(PARTITION BY Code ORDER BY Date) prev
          FROM master m JOIN sessions s USING(Date))
          SELECT *, sum(CASE WHEN prev IS NULL OR n>prev+1 THEN 1 ELSE 0 END)
          OVER(PARTITION BY Code ORDER BY Date) episode FROM seq''')
        columns = {r[0] for r in self.con.execute('DESCRIBE prices').fetchall()}
        rights = 'p.ExRT' if 'ExRT' in columns else 'NULL'
        markets = ','.join("'" + m + "'" for m in MARKETS)
        code_clause, args = '', [start, end]
        if codes:
            code_clause = ' AND m.Code IN (' + ','.join('?' for _ in codes) + ')'
            args += codes
        self.sql = f'''SELECT m.Date,m.n,m.Code,cast(m.episode AS VARCHAR),p.O,p.C,p.Vo,p.AdjFactor,
          {rights}, (m.Mkt IN ({markets}) AND m.ProdCat='011' AND right(m.Code,1)='0') eligible
          FROM membership m LEFT JOIN prices p USING(Date,Code)
          WHERE m.Date BETWEEN ? AND ? {code_clause} ORDER BY m.Date,m.Code'''
        if include_high or include_execution:
            if 'H' not in columns:
                raise ValueError('High prices required for S5')
            self.sql = self.sql.replace(' eligible\n', ' eligible,p.H\n')
        if include_execution:
            extra = [f'p.{c}' if c in columns else 'NULL' for c in ('L', 'Va')]
            self.sql = self.sql.replace(' eligible,p.H\n',
                ' eligible,p.H,' + ','.join(extra) + ',m.Mkt,m.ProdCat\n')
        self.args = args

    def rows(self):
        t = perf_counter()
        cursor = self.con.execute(self.sql, self.args)
        self.read_seconds += perf_counter() - t
        while True:
            t = perf_counter()
            rows = cursor.fetchmany(8192)
            self.read_seconds += perf_counter() - t
            if not rows:
                return
            yield from rows

    def benchmark_return(self, first, last):
        pattern = self.root / 'clean' / 'indices' / '*.parquet'
        if not list(pattern.parent.glob('*.parquet')):
            return None
        values = self.con.execute(f"""SELECT Date,C FROM read_parquet({quoted_path(pattern)},
          union_by_name=true) WHERE Code='0000' AND Date IN (?,?) ORDER BY Date""", [first, last]).fetchall()
        if len(values) != 2 or any(v[1] is None or v[1] <= 0 for v in values):
            return None
        return values[-1][1] / values[0][1] - 1

    def close(self):
        self._resources.close()
