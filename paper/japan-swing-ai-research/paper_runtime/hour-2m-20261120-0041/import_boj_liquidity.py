"""Retrieve dated BOJ money-market reports, retaining their published three vintages."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import re
import time
from urllib.error import URLError,HTTPError
from urllib.parse import urljoin
from urllib.request import Request,urlopen
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
BASE='https://www3.boj.or.jp/market/jp/'
HEADERS={
    '銀行券要因':'banknote','財政等要因':'treasury','資金過不足':'exogenous',
    '合計':'operations','当座預金増減':'reserve_change','当座預金残高':'reserve_balance',
}
def fetch(url):
    for attempt in range(2):
        try:
            time.sleep(.25*(attempt+1))
            with urlopen(Request(url,headers={'User-Agent':'JapanSwingResearch/1.0'}),timeout=12) as r:
                payload=r.read(400001)
            if not 1000<len(payload)<=400000:
                raise ValueError('Unexpected HTTP body length')
            return payload
        except (HTTPError,URLError,TimeoutError,OSError):
            if attempt:
                raise

def plain(text):
    return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',text))).strip()

def integer(text):
    s=text.replace(',','').replace('−','-').replace('＋','+')
    if not re.fullmatch(r'[+-]?\d+',s):
        raise ValueError('Unexpected number')
    return int(s)

def parse(date,raw):
    text=raw.decode('cp932')
    content=plain(text)
    day=datetime.strptime(date,'%y%m%d')
    if not re.search(fr'{day.month}月\s*{day.day}日',content):
        raise ValueError('Report date not confirmed')
    timing=all(x in content for x in ('即日オペ実施前','速報','確報','億円'))
    if not timing:
        raise ValueError('Missing columns or values not in hundred million yen')
    out={}
    for row in re.findall(r'<tr(?:\s[^>]*)?>(.*?)</tr>',text,flags=re.I|re.S):
        cells=[plain(v) for v in re.findall(r'<t[dh](?:\s[^>]*)?>(.*?)</t[dh]>',row,flags=re.I|re.S)]
        if len(cells)!=4:
            continue
        title=cells[0].split(' ')[0]
        if title not in HEADERS:
            continue
        target=HEADERS[title]
        if target in out:
            raise ValueError('Ambiguous label')
        vals=list(map(integer,cells[1:]))
        out[target]=dict(zip(('forecast','early','final'),vals))
    if set(out)!=set(HEADERS.values()):
        raise ValueError('Missing series: '+str(sorted(set(HEADERS.values())-set(out))))
    for vintage in ('forecast','early','final'):
        z={k:v[vintage] for k,v in out.items()}
        if abs(z['banknote']+z['treasury']-z['exogenous'])>200:
            raise ValueError('Exogenous accounting mismatch')
        if abs(z['exogenous']+z['operations']-z['reserve_change'])>200:
            raise ValueError('Total accounting mismatch')
    return dict(date=day.strftime('%Y-%m-%d'),sha256=hashlib.sha256(raw).hexdigest(),**out)

def obtain(tag,url):
    raw=fetch(url)
    return tag,raw,dict(parse(tag,raw),url=url)

def main():
    indexes={}
    jobs={}
    for year in (2021,2022,2023):
        name=f'menuold_{year}.htm'
        url=urljoin(BASE,name)
        raw=fetch(url)
        indexes[name]=dict(url=url,raw=raw)
        text=raw.decode('cp932')
        assert '午前10時' in plain(text)
        paths=set(re.findall(r'''href\s*=\s*["']?([^"'\s>]*jd(\d{6})\.htm)''',text,flags=re.I))
        assert 230<=len(paths)<=260,(year,len(paths))
        for rel,tag in paths:
            assert tag[:2]==str(year)[-2:]
            target=urljoin(url,rel)
            assert target.startswith(BASE+'stat/jd') and target.endswith(tag+'.htm')
            jobs[tag]=target
    good=[]
    errors=[]
    target=ROOT/'boj-liquidity-source.zip'
    partial=target.with_suffix('.zip.tmp')
    with ZipFile(partial,'w',compression=ZIP_DEFLATED) as z:
        for name,row in indexes.items():
            z.writestr(name,row['raw'])
        with ThreadPoolExecutor(max_workers=3) as pool:
            todo={pool.submit(obtain,tag,url):tag for tag,url in jobs.items()}
            for j,task in enumerate(as_completed(todo),1):
                try:
                    tag,body,row=task.result()
                    z.writestr('stat/jd'+tag+'.htm',body)
                    good.append(row)
                except Exception as e:
                    errors.append(dict(tag=todo[task],error=type(e).__name__,detail=str(e)[:140]))
                if not j%100 or j==len(todo):
                    print(j,len(todo),len(good),len(errors),flush=True)
    partial.replace(target)
    records=sorted(good,key=lambda x:x['date'])
    assert len({v['date'] for v in records})==len(records)
    sources={k:dict(url=v['url'],sha256=hashlib.sha256(v['raw']).hexdigest()) for k,v in indexes.items()}
    result=dict(count=len(records),expected=len(jobs),source_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        archives=sources,observations=records,errors=errors,
        timing='Archived Japanese daily reports state preliminary value on the day and final the next business day. Archive posting around 10:00 the next business day. Calculation waits two exchange sessions from the observation before use.')
    path=ROOT/'boj-liquidity-2021-2023.json'
    pending=path.with_suffix('.json.tmp')
    pending.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    pending.replace(path)
    print('archive complete',len(records),len(jobs),flush=True)

if __name__=='__main__':
    main()
