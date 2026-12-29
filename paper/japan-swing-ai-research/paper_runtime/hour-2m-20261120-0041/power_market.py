"""Independent equity hypotheses using the public day-ahead power auction."""
import json
import numpy as np
import pandas as pd
from annual import load,group
from engine import OUT,save,sha

RULES={
    'NY001':['卸電力の地域間価格差が拡大した時の地域電力株',
             'JEPX各地域の一日前市場48枠の日平均を、同日の9地域中央値で割る。5日平均とその前60日の中央値の差が広がる局面で、相対的に調達価格が低下した地域電力株を買い、上昇を売り。最新5日の地域間最大差が先行60日中央値を超える時。主要地域と旧一般電気事業者の普通株を対応。発電余力・実際の取引地域は未識別。',
             'NN004は株価指数間の相対評価。実際の電力の地域別約定単価から、連系線・市場分断等に起因しうる地域の調達差を利用。'],
    'NY002':['同じ電力平均でも昼間の上乗せが拡大した企業負担',
             'JEPXシステムの08:00〜16:00平均価格と00:00〜06:00平均の比。5日平均を先行60日中央値と比較し、全日平均価格の同様な差と逆符号の場合。昼の上乗せが強い時は電力多消費業種で営業CF/資産と現金/資産がともに高い会社を買い低い側を売る。上乗せ低下時に反転。個社契約料金は不明。',
             'NP001は米総合物価とコアの異なる変化。日平均の金額が示さない日中の限界電力調達費用を国内実値で比較する。'],
    'NY003':['ブロック電力買い注文の成立難が費用側に表れる企業',
             'JEPXの各日の売りブロック約定量/入札量と買い側の同率。5日平均が各先行60日中央値に対し逆方向に離れ、全体の実際の売買量が先行60日中央値以上。買い側の成立難なら資産比の営業CFと現金の高い電力多消費企業を買い、低い側を売る。買いが通りやすく売り成立率が低下する場合は反転。',
             'NY002は成立価格の時間差。本案は一部だけの約定を受けられないブロック注文の受入制約を測る。社別発注は不明。'],
    'NY004':['同じ約定量が出た日でも売り入札側のブロックだけ通らない需給',
             'JEPXの売りブロック約定率は先行60日中央値未満、買いブロックは中央値超、全体の約定量は中央値以上。直近5日内に該当日があれば、地域電力株について最新の地域単価の5日変化が全国9地域の中央値を下回れば買い、上回れば売り。地域電力株の金額比の差順。',
             'NY003と同じブロック注文市場の片側成立難。民生需要の予測でなく供給ブロックの受入と調達地区の条件へ適用。'],
}
FAMILIES={'NY003':'電力ブロック注文の買い・売り成立制約','NY004':'電力ブロック注文の買い・売り成立制約'}
USES_QUERIA=frozenset({'NY002','NY003'})
POWER=('95090','95060','95010','95020','95050','95030','95040','95070','95080')
INPUTS=['パルプ・紙','鉄鋼','非鉄金属','化学','ガラス・土石製品']
COMMON=' 取引日2暦日前以前の受渡日までの一日前市場。各日の48枠が揃う日だけ使用。'
RULES={k:[a,b+COMMON,c] for k,(a,b,c) in RULES.items()}

def prepare(market):
    path=OUT/'jepx-spot-2021-2023.json'
    raw=json.loads(path.read_bytes())
    assert raw['source_zip_sha256']==sha(OUT/'jepx-spot-source.zip')
    j=pd.json_normalize(raw['observations']).set_index('date')
    assert j.index.is_unique and j.index.is_monotonic_increasing
    areas=j[['area_avg.'+k[:4] for k in POWER]].copy()
    areas.columns=POWER
    assert (areas>0).all().all()
    def typical(g):
        return g.shift(5).rolling(60,min_periods=45).median()
    geom=np.log(areas).sub(np.log(areas).median(axis=1),axis=0)
    delta=geom.rolling(5,min_periods=5).mean()-typical(geom)
    width=np.log(areas.max(axis=1)/areas.min(axis=1))
    geography=(-delta).where(width.rolling(5).mean()>typical(width),axis=0)
    peak=np.log(j.day_peak/j.overnight)
    overall=np.log(j.system_avg)
    peak_shift=peak.rolling(5).mean()-typical(peak)
    area_change=(np.log(areas).rolling(5).mean()-np.log(areas).shift(5).rolling(5).mean())
    area_relative=area_change.sub(area_change.median(axis=1),axis=0)
    avg=overall.rolling(5).mean()-typical(overall)
    peak_only=peak_shift.where(peak_shift*avg<0)
    s=j.sell_block_acceptance
    b=j.buy_block_acceptance
    sell=s.rolling(5).mean()-typical(s)
    buy=b.rolling(5).mean()-typical(b)
    high_vol=j.day_volume_kwh.rolling(5).mean()>=typical(j.day_volume_kwh)
    block=(-np.sign(buy)*np.minimum(abs(sell),abs(buy))).where((sell*buy<0)&high_vol)
    daily_s=s-s.shift().rolling(60,min_periods=45).median()
    daily_b=b-b.shift().rolling(60,min_periods=45).median()
    daily_high=j.day_volume_kwh>=j.day_volume_kwh.shift().rolling(60,min_periods=45).median()
    dry=(daily_s<0)&(daily_b>0)&daily_high
    lingering=dry.rolling(5).max().eq(1)
    by_block=(-area_relative).where(lingering,axis=0)
    fields=['cash_and_equivalents','total_assets','operating_cash_flow']
    f,_=load(fields)
    book=group(f[['entry','code']+fields])
    dateidx=pd.DatetimeIndex(j.index)
    save(OUT/'power-market-inputs.json',dict(source_sha=sha(path),archive_sha=raw['source_zip_sha256'],delivery_days=raw['days'],
      states={'NY001':int(geography.notna().any(axis=1).sum()),'NY002':int(peak_only.notna().sum()),
              'NY003':int(block.notna().sum()),'NY004':int(by_block.notna().any(axis=1).sum())}))
    return dateidx,geography,peak_only.to_numpy(),block.to_numpy(),by_block,book

def signals(day,data):
    dates,regional,peak,block,cancelled,book=data
    cutoff=pd.Timestamp(day.entry)-pd.Timedelta(days=2)
    j=dates.searchsorted(cutoff,side='right')-1
    assert j>=0 and dates[j]<=cutoff
    locality=regional.iloc[j].reindex(day.codes).to_numpy()
    electricity=cancelled.iloc[j].reindex(day.codes).to_numpy()
    finance=book[day.entry].reindex(day.codes)
    assets=finance.total_assets.where(finance.total_assets>0)
    def rank(s):
        g=s.groupby(day.sec)
        return (g.rank(pct=True)-.5).where(g.transform('count')>=8).to_numpy()
    cash=rank(finance.cash_and_equivalents/assets)
    cf=rank(finance.operating_cash_flow/assets)
    v=np.where(np.isin(day.sec,INPUTS)&(cash*cf>0),np.sign(cash)*np.minimum(abs(cash),abs(cf)),np.nan)
    return dict(NY001=locality,NY002=peak[j]*v,NY003=block[j]*v,NY004=electricity)
