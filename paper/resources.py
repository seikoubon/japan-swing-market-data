"""Verified private *data* for the operational checkout. No source or credentials in storage."""
from contextlib import closing
import gzip,hashlib,io,json,os,re,tempfile
from pathlib import Path,PurePosixPath
from concurrent.futures import ThreadPoolExecutor

PREFIX='paper-overnight/v1/resources/'
ALLOWED={'.json','.md','.csv','.parquet','.bin'}
TOP={'japan-swing-ai-research','japan-swing-trading','journal'}

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def member(root,name):
    path=PurePosixPath(name)
    if (not path.parts or path.parts[0] not in TOP
        or path.as_posix()!=name or path.is_absolute() or any(k in name for k in ('\\',':','\0'))
        or any(part.startswith('.') for part in path.parts)):
        raise ValueError("Invalid input name")
    p=root/path
    if p.resolve()!=p or not p.is_relative_to(root) or p.is_symlink():
        raise ValueError("Linked input")
    return p

def _obtain(row,s3,bucket):
    key=row['object_sha']
    if not re.fullmatch('[0-9a-f]{64}',key) or not 0<row['bytes']<=200_000_000 or not 0<row['wire']<=200_000_000:
        raise ValueError("Invalid private input version")
    try:
        obj=s3.get_object(Bucket=bucket,Key=PREFIX+key)
        with closing(obj['Body']) as stream:data=stream.read(row['wire']+1)
    except Exception:
        raise RuntimeError("Private input unavailable") from None
    if len(data)!=row['wire'] or digest(data)!=key:
        raise ValueError("Private data transport mismatch")
    if row['encoding']=='gzip':
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:data=f.read(row['bytes']+1)
    elif row['encoding']!='raw':
        raise ValueError('Unexpected private input codec')
    if len(data)!=row['bytes'] or digest(data)!=row['sha256']:
        raise ValueError("Invalid private data checksum")
    return data

def hydrate(root, s3, bucket):
    """Fetch a sealed data inventory. No input names or data digests in the code tree."""
    root=Path(root).resolve()
    for entry in root.rglob("*"):
        if entry.is_symlink() or (entry.is_file() and entry.suffix not in (".py",".cs",".ps1")):
            raise ValueError("Expected a clean source checkout")
    pin=os.environ.pop("PAPER_DATA_PIN_V1")
    if not re.fullmatch("[0-9a-f]{64}",pin):
        raise ValueError("Invalid input revision")
    with closing(s3.get_object(Bucket=bucket,Key=PREFIX+pin)["Body"]) as stream:
        raw=stream.read(1_000_001)
    if len(raw)>1_000_000 or digest(raw)!=pin:
        raise ValueError("Unverified input list")
    spec=json.loads(raw)
    if spec.get('format')!=1 or not spec['files']:raise ValueError('Empty private input list')
    rows=spec['files']
    names=sorted(rows)
    if len({n.casefold() for n in names})!=len(rows):raise ValueError('Ambiguous path')
    for name in names:
        p=member(root,name)
        if p.parts[len(root.parts)] not in TOP or p.suffix not in ALLOWED or p.exists():
            raise ValueError('Invalid input destination')
    with tempfile.TemporaryDirectory(prefix='private-inputs-',dir=root) as tmp:
        def stage(name):
            dest=Path(tmp)/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open('xb') as f:
                f.write(_obtain(rows[name],s3,bucket))
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(stage,names))
        for name in names:
            p=member(root,name)
            p.parent.mkdir(exist_ok=True,parents=True)
            if p.exists():raise ValueError('Unexpected input collision')
            (Path(tmp)/name).replace(p)
    for script,values in spec['validation'].items():
        src=member(root,script)
        if (src.suffix!='.py' or not src.is_file() or not values or
                not all(re.fullmatch('[0-9a-f]{64}|[0-9]{1,6}',s) for s in values)):
            raise ValueError('Invalid verification data')
        with src.with_suffix('.pins').open('xb') as f:
            f.write(chr(10).join(values).encode('ascii'))
    return dict(files=len(rows),bytes=len(raw)+sum(v['wire'] for v in rows.values()),
                unpacked=sum(v['bytes'] for v in rows.values()),version=pin)
