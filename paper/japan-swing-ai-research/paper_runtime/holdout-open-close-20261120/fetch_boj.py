"""Retain public Bank of Japan dated archive publications."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen
from zipfile import ZipFile,ZIP_DEFLATED
import json,re

OUT=Path(__file__).resolve().parent/'market-sources'
OLD='https://www3.boj.or.jp/market/jp/'
NEW='https://www.boj.or.jp/statistics/boj/fm/juq/d_release/jd/2025/index.htm'

def read(url):
    for error in (False,True):
        try:
            with urlopen(url,timeout=12) as f:return f.read()
        except OSError:
            if error:raise

def fetch(pair):
    key,url=pair
    try:return key,read(url),None
    except Exception as e:return key,None,str(e)

if __name__=='__main__':
    archives={}
    jobs={}
    for year in (2024,2025):
        key=f'menuold_{year}.htm'
        url=OLD+key
        data=read(url)
        text=data.decode('cp932')
        assert '当座預金増減要因' in text
        archives[key]=data
        for path,name in re.findall(r'''href\s*=\s*["']?([^"'\s>]*jd(\d{6})\.htm)''',text,flags=re.I):
            assert name[:2]==str(year)[-2:]
            target=urljoin(url,path)
            assert target.startswith(OLD+'stat/jd')
            jobs['stat/jd'+name+'.htm']=target
    data=(OUT/'boj-2025-new.html').read_bytes()
    archives['boj-2025-new.html']=data
    for path,name in re.findall(r'href="([^"]*/(jd2025\d{4})\.xlsx)"',data.decode('utf8')):
        target=urljoin(NEW,path)
        assert target.startswith(NEW.rsplit('/',1)[0]+'/jd')
        jobs['xlsx/'+name+'.xlsx']=target
    print('planned',len(jobs),flush=True)
    with ZipFile(OUT/'boj-2024-2025.zip','w',compression=ZIP_DEFLATED) as z:
        for name,body in archives.items():z.writestr(name,body)
        errors={}
        with ThreadPoolExecutor(max_workers=6) as pool:
            for key,body,error in pool.map(fetch,jobs.items()):
                if error:errors[key]=error
                else:z.writestr(key,body)
    (OUT/'boj-fetch-index.json').write_text(json.dumps({'urls':jobs,'errors':errors},ensure_ascii=False,indent=2),encoding='utf8')
    print('finished',len(jobs),len(errors),flush=True)
