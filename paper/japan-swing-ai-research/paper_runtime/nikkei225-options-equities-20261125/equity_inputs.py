"""Share the point-in-time Japanese equity universe, quotes and order candidates."""

from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRADING = ROOT.parent / 'japan-swing-trading'
READ = TRADING / 'data/clean'
ARCHIVE = ROOT / 'paper_runtime'
sys.path[:0] = [str(ROOT), str(TRADING / 'src')]
from market import MARKETS

SECTORS = (50,1050,2050,3050,3100,3150,3200,3250,3300,3350,3400,3450,3500,3550,3600,
           3650,3700,3750,3800,4050,5050,5100,5150,5200,5250,6050,6100,7050,7100,
           7150,7200,8050,9050)
SECTOR_IDS = {number: f'{0x40 + row:04X}' for row, number in enumerate(SECTORS)}
LABELS = ARCHIVE / 'autonomous-sector-20261118/round2/sectors.csv'
LOT = TRADING / 'research/backtest/lot_changes.json'
START, END = '2016-11-14', '2026-11-25'

BAR = np.dtype([('o','<f8'),('c','<f8'),('v','<f8'),('f','<f8'),('ep','<i4'),('r','u1'),('ok','u1')])
EXEC = np.dtype([('h','<f8'),('l','<f8'),('va','<f8'),('av','<f8',(2,)),('ids','<i4',(2,))])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wilder = module('options_basic_inputs', ARCHIVE / 'basic-strategy-backtest-20261123/inputs.py').wilder


def create_views(db):
    inputs = {}
    for name in ('prices', 'master', 'indices', 'calendar', 'options_225'):
        paths = sorted(p for p in (READ / name).glob('*.parquet') if '2016-11' <= p.stem <= END[:7])
        inputs[name] = paths
        assert len(paths) == 121, (name, len(paths))
        db.read_parquet([str(p) for p in paths], union_by_name=True).create_view(name)
    return inputs


def calendars(db):
    dates = pd.DatetimeIndex(db.execute("""
        SELECT Date FROM calendar WHERE HolDiv IN ('1','2') AND Date <= ?
        ORDER BY Date
        """, [END]).fetchnumpy()['Date'])
    # The cash exchange did not open on 2020-10-01. Regular derivatives sessions are kept
    # separately for the listed expiry distance.
    cash = dates.drop(pd.Timestamp('2020-10-01'))
    # At the right boundary, the next five weekday sessions have no JPX holiday.
    # Contracts further away need only be classified as >= five sessions.
    expiry = dates.append(pd.bdate_range('2026-11-26', '2026-12-02'))
    return cash, expiry


def roll(values, length, op):
    return getattr(pd.DataFrame(values).rolling(length), op)().to_numpy(copy=True)


def lag(values):
    return np.vstack((np.full((1, values.shape[1]), np.nan), values[:-1]))


def load_market(db, cash_days, option_frame):
    dates = cash_days[cash_days >= START]
    session = pd.DataFrame({'Date': dates.date, 's': np.arange(len(dates), dtype=np.int32)})
    db.register('study_calendar', session)
    index = db.execute("""
        SELECT i.Date, i.Code, i.O, i.C FROM indices i JOIN study_calendar d USING(Date)
        WHERE i.Code IN (SELECT unnest(?))
        """, [['0000', *SECTOR_IDS.values()]]).df()
    prices = index.pivot(index='Date', columns='Code', values='C').reindex(dates)
    assert prices.gt(0).all().all() and prices.shape[1] == 34
    sector_returns = prices.rename(columns={v:k for k,v in SECTOR_IDS.items()}).pct_change(fill_method=None)
    topix = prices['0000'].to_numpy()
    nk = option_frame.spot.reindex(dates).to_numpy()
    nk_ret = pd.Series(nk).pct_change(fill_method=None)
    nk_window = nk_ret.rolling(60)
    nk_mean, nk_var = nk_window.mean().to_numpy()[:,None], nk_window.var(ddof=0).to_numpy()[:,None]
    db.execute("""
        CREATE TEMP TABLE names AS
        SELECT Code, (row_number() OVER(ORDER BY Code)-1)::INTEGER j
        FROM (SELECT DISTINCT Code FROM master JOIN study_calendar USING(Date)
              WHERE Mkt IN (SELECT unnest(?)) AND ProdCat='011' AND right(Code,1)='0')
        """, [list(MARKETS)])
    codes = db.execute('SELECT Code FROM names ORDER BY j').fetchnumpy()['Code'].astype(str)
    db.execute("""
        CREATE TEMP TABLE panel AS
        WITH membership AS (
          SELECT m.Date,m.Code,d.s,n.j,try_cast(m.S33 AS SMALLINT) sector,
              m.Mkt,m.ProdCat,d.s-lag(d.s) OVER(PARTITION BY n.j ORDER BY d.s) AS gap
          FROM master m JOIN study_calendar d USING(Date) JOIN names n USING(Code)
        ), episodes AS (
          SELECT *,sum(CASE WHEN gap=1 THEN 0 ELSE 1 END)
            OVER(PARTITION BY j ORDER BY s)::INTEGER episode
          FROM membership
        )
        SELECT e.s,e.j,e.episode,e.sector,try_cast(e.Mkt AS INTEGER) market,
            try_cast(e.ProdCat AS INTEGER) product,
            coalesce(e.Mkt IN (SELECT unnest(?)) AND e.ProdCat='011',false) AS ordinary,
            p.O,p.C,p.H,p.L,p.Vo,p.Va,p.AdjFactor,coalesce(p.ExRT='3',false) rights,
            coalesce(cast(p.UL AS VARCHAR)='1',false) ul,coalesce(cast(p.LL AS VARCHAR)='1',false) ll
        FROM episodes e LEFT JOIN prices p USING(Date,Code)
        ORDER BY j,s
        """, [list(MARKETS)])
    assert db.execute("SELECT 1 FROM panel GROUP BY j,s HAVING count(*)>1 LIMIT 1").fetchone() is None
    shape = (len(dates), len(codes))
    b, x = np.zeros(shape, dtype=BAR), np.zeros(shape, dtype=EXEC)
    ul, ll = np.zeros(shape, bool), np.zeros(shape, bool)
    sectors = np.full(shape, -1, dtype=np.int16)
    arr = {key: np.full(shape, np.nan, dtype=np.float64) for key in ['o','c','h','l','liq']}
    scores = {key: np.full(shape, np.nan, dtype=np.float32)
              for key in ['return1','beta','rv','relative','stock_sector','industry','deviation']}
    masks = {key: np.zeros(shape,dtype=bool) for key in ['OC','S2','IBS','IBS_sell','NR7']}
    archive = pd.read_csv(LABELS, dtype={'code':str}, keep_default_na=False)
    years = {y:np.flatnonzero(dates.year == y) for y in dates.year.unique()}
    anchor = {y:dates.searchsorted(f'{y-1}-12-01')-1 for y in years}
    sector_relative = sector_returns[list(SECTORS)].to_numpy() - sector_returns['0000'].to_numpy()[:,None]
    for start in range(0, len(codes), 192):
        stop = min(start+192, len(codes))
        block = slice(start, stop)
        q = db.execute('SELECT * FROM panel WHERE j>=? AND j<?', [start,stop]).fetchnumpy()
        loc = q['s'], q['j'] - start
        core = len(dates), stop-start

        def dense(key, dtype=float, absent=np.nan, null=np.nan):
            result = np.full(core, absent, dtype=dtype)
            values = q[key]
            result[loc] = values.filled(null) if np.ma.isMaskedArray(values) else values
            return result

        ep = dense('episode', np.int32, 0, 0)
        s33 = dense('sector', np.int16, -1, -1)
        op, cl, high, low, vo, va = [dense(key, absent=0) for key in ('O','C','H','L','Vo','Va')]
        fac = dense('AdjFactor', absent=0)
        rights, ordinary = [dense(key, bool, False, False) for key in ('rights','ordinary')]
        valid_factor = np.isfinite(fac) & (fac>0)
        valid = ordinary & ~rights & valid_factor & (vo>0) & (op>0) & (cl>0) & (low>0) & (high>=low)
        mult = np.cumprod(np.where(valid_factor, fac, 1.),axis=0)
        o,c,h,l = [np.where(valid,z/mult,np.nan) for z in (op,cl,high,low)]
        for key,value in zip(('o','c','h','l'),(o,c,h,l),strict=True):
            arr[key][:,block] = value
        switches = np.cumsum(np.vstack((np.zeros((1, core[1]),dtype=np.int32), ep[1:]!=ep[:-1])),axis=0)
        streak = np.zeros(core, dtype=np.int16)
        streak[0] = valid[0]
        for t in range(1, len(dates)):
            streak[t] = np.where(valid[t],1+streak[t-1]*(ep[t]==ep[t-1]),0)
        liq_raw = roll(np.where(valid_factor & (va>=0),va,np.nan),20,'median')
        liq_raw[:19] = np.nan
        liq_raw[19:] = np.where(switches[19:]==switches[:-19],liq_raw[19:],np.nan)
        arr['liq'][:,block] = np.where(valid,liq_raw,np.nan)
        lq_valid = roll(np.where(valid & (va>0), va, np.nan),20,'median')

        raw_open, raw_close = op.copy(), cl.copy()
        b['o'][:,block], b['c'][:,block], b['v'][:,block], b['f'][:,block] = raw_open,raw_close,vo,fac
        b['ep'][:,block], b['r'][:,block], b['ok'][:,block] = ep,rights,ordinary
        x['h'][:,block],x['l'][:,block],x['va'][:,block] = high,low,va
        x['ids'][:,block,0] = dense('market',np.int32,0,0)
        x['ids'][:,block,1] = dense('product',np.int32,0,0)
        v_ok = (ep>0) & (vo>0) & (va>0) & valid_factor
        v_mult = np.cumprod(np.where(valid_factor & ~rights, fac, 1.),axis=0)
        for k, values in enumerate((vo*v_mult,va)):
            avg = roll(np.where(v_ok,values,np.nan),20,'mean')
            avg[19:] = np.where(switches[19:]==switches[:-19],avg[19:],np.nan)
            x['av'][:,block,k] = np.where(ep==0,0.,avg/v_mult if k==0 else avg)
        ul[:,block], ll[:,block] = [dense(key,bool,False,False) for key in ('ul','ll')]
        sectors[:,block] = s33

        with np.errstate(divide='ignore', invalid='ignore'):
            ret = np.where(streak>=2,c/lag(c)-1,np.nan)
            width = h-l
            ibs = np.divide(c-l,width,out=np.full_like(c,np.nan),where=width>0)
            amplitude = np.where(streak>=2,width/lag(c),np.nan)
            avg5, avg20 = [roll(amplitude,n,'mean') for n in (5,20)]
            oc = np.zeros(core, dtype=bool)
            oc[24:] = (avg5[24:] <= .6*avg20[19:-5]) & (avg20[19:-5]>0) & (streak[24:]>=26)
            rsi = wilder(c,streak)
            diff = c/roll(c,25,'mean')-1
            s2 = (lag(rsi)<=30) & (rsi>30) & (streak>=25)
            beta = (roll(ret*nk_ret.to_numpy()[:,None],60,'mean') -
                    roll(ret,60,'mean')*nk_mean)/nk_var
            beta = np.where(streak>=61,beta,np.nan)
            rv = roll(np.log1p(ret),20,'std') * np.sqrt(252)
            relative = np.full(core,np.nan)
            relative[20:] = np.where(streak[20:]>=21,c[20:]/c[:-20]-topix[20:,None]/topix[:-20,None],np.nan)
        rel_sector, ind = np.full(core,np.nan),np.full(core,np.nan)
        for i, sec in enumerate(SECTORS):
            select = s33==sec
            y,j = np.where(select)
            rel_sector[y,j] = ret[y,j] - sector_returns[sec].to_numpy()[y]
            ind[y,j] = sector_relative[y,i]
        for key, vals in zip(scores,(ret,beta,rv,relative,rel_sector,ind,diff),strict=True):
            scores[key][:,block] = vals
        for key,vals in [('NR7',(width<=roll(width,7,'min')+1e-10)&(streak>=7)), ('IBS',ibs<.1)]:
            masks[key][:,block] = vals & (liq_raw>=1e8)
        masks['IBS_sell'][:,block] = ibs>.9
        for year, ix in years.items():
            a = anchor[year]
            if a<0:
                continue
            known = archive.loc[(archive.use_year==year)&archive.sector.ne(''), 'code']
            named = np.isin(codes[block],known) if not known.empty else np.isin(s33[a],SECTORS)
            member = named & (ep[a]>0) & (ep[ix]==ep[a])
            masks['OC'][ix,block] = oc[ix] & member & (liq_raw[ix]>=1e8) & (cl[ix]*100*1.0005<=500_000)
            masks['S2'][ix,block] = s2[ix] & member & (streak[ix]>=60) & (lq_valid[ix]>=1e8) & (cl[ix]*100<=500_000)
        print(f'equity symbols {stop}/{len(codes)}',flush=True)
    db.execute('DROP TABLE panel')
    arr['ep'] = b['ep']
    buy = np.zeros_like(sectors,dtype=np.uint16)
    sell = np.zeros_like(buy)
    for key,bit in [('NR7',4),('IBS',5)]:
        buy[masks[key]] |= 1 << bit
    sell[masks['IBS_sell']] = 1 << 5
    arr.update(buy=buy,sell=sell)
    ranks = {key:[] for key in ('OC','S2','IBS','NR7')}
    for key, day_list in ranks.items():
        for t in range(len(dates)):
            js = np.flatnonzero(masks[key][t])
            score = scores['deviation'][t,js] if key=='S2' else -arr['liq'][t,js]
            day_list.append(js[np.argsort(score,kind='stable')])
    return SimpleNamespace(dates=dates.strftime('%Y-%m-%d').to_numpy(dtype='U10'), index=dates,
                           codes=codes, code_index={code:j for j,code in enumerate(codes)},
                           ranks=ranks, scores=scores, sectors=sectors, arr=arr,b=b,x=x,raw=b,extra=x,
                           ep=b['ep'],ul=ul,ll=ll,topix=topix,
                           sessions=list(range(1,len(dates))))
