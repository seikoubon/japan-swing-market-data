"""Analyze how reported reserve distributions change within the monthly reserve period."""
import json
import numpy as np
import pandas as pd
from zipfile import ZipFile
import re
from annual import load,group
from engine import OUT,save,sha
from import_boj_liquidity import integer,plain

RULES={
    'NZ001':['所要準備を積み終わった先の残高割合が同じ時期でも異なる',
             '日銀原本の準備預金確報。毎月16日から翌月15日までの積み期間で、期初から同じ暦日数の過去12例（最低4例）の残高中央値比を比較。積み終了先残高/全準備残高が以前の同じ日位置より小さい場合、銀行業内で現金/資産と純資産/資産の双方が高い株を買い低い株を売る。大きい場合は反転。実際に不足した銀行は未識別。',
             'NX001は財政と金融調節が全体の当座資金を増減させる場合。こちらは準備の保有者が制度上の要件を充足した割合で、総残高が同じ時にも異なる。'],
    'NZ002':['積み期の終盤に明示された残り日当たり準備負担',
             '準備期間の最終暦6日間。残り要積立額の1日平均を、その期の所要準備額の1日平均で割り、過去の同じ期内日位置の12例（最低4例）と比較。増加ならNZ001の資金余力側を買い、低下なら反転。0と欠損は区別。少数の金融機関がどこまで負担するか不明。',
             'NZ001と同じ準備の期限・充足の過程。比率の単なる閾値変更でなく、実際に残る期日当たりの不足を使う同系統。'],
    'NZ003':['準備の適用先と非適用先の日銀預金が同日に別方向へ動く',
             '準備預金残高と非準預先残高が前の3観測で逆方向に変化。双方の絶対変化の小さい方がその過去60観測の中央値を超える場合、準備側の流入時は銀行を買い証券仲介を売る。逆側の流入時は反転。各業種で直近5日日中の相対が指定方向に逆の銘柄を優先。非適用先の内訳を証券会社と断定しない。',
             'NX004は当座預金の供給元を財政と調節で分ける。NZ003は同じ当座資金の受け手が法定準備制度の区分内外で逆方向に動いた時。'],
}
FAMILIES={'NZ001':'法定準備を貯め終わるまでの期間内の資金拘束',
          'NZ002':'法定準備を貯め終わるまでの期間内の資金拘束'}
USES_QUERIA=frozenset({'NZ001','NZ002'})
COMMON=' 資料の日付は取引日から2市場日前まで。確報は翌市場日午前の公表。'
RULES={k:[a,b+COMMON,c] for k,(a,b,c) in RULES.items()}
LABELS={'準備預金残高':'eligible','積み終了先':'completed','非準預先残高':'other'}

def extract(source):
    rows=[]
    with ZipFile(source) as archive:
        for name in archive.namelist():
            tag=re.fullmatch(r'stat/jd(\d{6})\.htm',name)
            if tag is None:
                continue
            raw=archive.read(name).decode('cp932')
            record={}
            current=pd.to_datetime(tag[1],format='%y%m%d')
            for row in re.findall(r'<tr(?:\s[^>]*)?>(.*?)</tr>',raw,flags=re.I|re.S):
                cells=[plain(c) for c in re.findall(r'<t[dh](?:\s[^>]*)?>(.*?)</t[dh]>',row,flags=re.I|re.S)]
                for label,out in LABELS.items():
                    if label in cells and re.fullmatch(r'[+-]?[\d,]+',cells[-1]):
                        assert out not in record
                        record[out]=integer(cells[-1])
                first=cells[0] if cells else ''
                if '所要準備額（１日平均）' in first:
                    record['required']=integer(cells[-1])
                if first.endswith('日以降の残り要積立額（１日平均）'):
                    record['remaining']=integer(cells[-1])
            rows.append(dict(date=current.strftime('%Y-%m-%d'),**record))
    return pd.DataFrame(rows).set_index('date').sort_index()

def prepare(market):
    archive=OUT/'boj-liquidity-source.zip'
    snapshot=json.loads((OUT/'boj-liquidity-2021-2023.json').read_bytes())
    assert sha(archive)==snapshot['source_sha256']
    data=extract(archive)
    assert data.index.is_unique
    assert data[['eligible','completed','other','required']].notna().all().all()
    d=pd.DatetimeIndex(data.index)
    current=d.to_period('M')
    prev=current-1
    period=current.where(d.day>=16,prev)
    start=period.start_time+pd.to_timedelta(15,unit='d')
    end=(period+1).start_time+pd.to_timedelta(14,unit='d')
    elapsed=(d-start).days
    left=(end-d).days
    def instance_median(x):
        return x.groupby(elapsed).transform(lambda s:s.shift().rolling(12,min_periods=4).median())
    fraction=data.completed/data.eligible.where(data.eligible>0)
    one=instance_median(fraction)-fraction
    shortage=data.remaining/data.required.where(data.required>0)
    two=(shortage-instance_median(shortage)).where(left<=5)
    p=data.eligible.pct_change(3,fill_method=None)
    b=data.other.pct_change(3,fill_method=None)
    magnitude=np.minimum(p.abs(),b.abs())
    q=magnitude.shift().rolling(60,min_periods=45).median()
    three=(np.sign(p)*magnitude).where((p*b<0)&(magnitude>q))
    f=pd.DataFrame(dict(zip(RULES,[one,two,three]))).reindex(market.dates)
    a,_=load(['cash_and_equivalents','total_assets','net_assets'])
    book=group(a[['entry','code','cash_and_equivalents','total_assets','net_assets']])
    save(OUT/'reserve-compliance-inputs.json',dict(bojsource=sha(archive),days=len(data),
      requirement_method='https://www.boj.or.jp/research/wps_rev/wps_2000/kwp0003b.htm',
      available_rows={k:int(f[k].notna().sum()) for k in RULES},remaining_daily=int(shortage.notna().sum())))
    return market.dates,f.to_numpy(),book

def signals(day,data):
    dates,state,book=data
    i=dates.searchsorted(day.dates[-2])
    a,b,c=state[i]
    f=book[day.entry].reindex(day.codes)
    assets=f.total_assets.where(f.total_assets>0)
    def rank(s):
        g=s.groupby(day.sec)
        return (g.rank(pct=True)-.5).where(g.transform('count')>=8).to_numpy()
    cash=rank(f.cash_and_equivalents/assets)
    net=rank(f.net_assets/assets)
    stocks=(day.sec=='銀行業')
    prudence=np.where(stocks&(cash*net>0),np.sign(cash)*np.minimum(abs(cash),abs(net)),np.nan)
    securities=(day.sec=='証券、商品先物取引業')
    direct=np.where(stocks,c,np.where(securities,-c,0))
    rel=day.neutral(np.log1p(day.i[-5:]).sum(0))
    third=np.where(direct*rel<0,direct*abs(rel),np.nan)
    return dict(NZ001=a*prudence,NZ002=b*prudence,NZ003=third)
