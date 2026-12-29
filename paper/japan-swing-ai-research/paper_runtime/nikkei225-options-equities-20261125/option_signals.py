"""Compute rolling option signals once from the existing clean J-Quants feed."""

from collections import Counter

import numpy as np
import pandas as pd


WINDOW = 60
LOW, HIGH = .20, .80


def atm(chain, spot):
    if chain is None or not np.isfinite(spot):
        return np.nan
    strikes = np.unique(chain.Strike)
    strike = strikes[np.abs(strikes - spot).argmin()]
    pair = chain.loc[chain.Strike.eq(strike), ['PCDiv', 'IV']].set_index('PCDiv')
    if pair.index.has_duplicates:
        raise ValueError('Duplicate strikes within option side and expiry')
    values = pair.IV.reindex(['1', '2'])
    return values.mean() if values.gt(0).all() else np.nan


def wing(chain, spot, side):
    rows = chain[chain.PCDiv.eq(side) &
                 (chain.Strike.lt(spot) if side == '1' else chain.Strike.gt(spot))]
    if rows.empty:
        return None
    target = spot * (.98 if side == '1' else 1.02)
    return rows.loc[(rows.Strike - target).abs().idxmin()]


def ratio(chain):
    put, call = (chain.loc[chain.PCDiv.eq(side), 'Vo'] for side in ('1', '2'))
    if put.empty or call.empty or put.isna().any() or call.isna().any() or call.sum() <= 0:
        return np.nan
    return put.sum() / call.sum()


def band(chain, spot, side=None):
    lo, hi = (.97, 1.0) if side == '1' else (1.0, 1.03) if side == '2' else (.97, 1.03)
    rows = chain[chain.Strike.between(spot * lo, spot * hi)]
    if side is not None:
        rows = rows[rows.PCDiv.eq(side) & rows.Strike.ne(spot)]
    return rows


def wall(chain, spot, side=None):
    rows = band(chain, spot, side)
    if rows.empty or rows.OI.isna().any():
        return np.nan
    if side is None:
        # Require both sides of each quoted strike for a combined wall.
        paired = rows.groupby('Strike').PCDiv.nunique()
        if not paired.eq(2).all():
            return np.nan
    total = rows.groupby('Strike').OI.sum()
    return float(total.idxmax()) if total.max() > 0 else np.nan


def contract(frame, expiry):
    if frame is None:
        return None
    return frame.get(expiry)


def no_previous():
    return {'chains': {}, 'spot': np.nan, 'put_wall': np.nan, 'call_wall': np.nan}


def session_rows(db, paths):
    for path in paths:
        frame = db.execute("""
            SELECT Date, Code, CM, PCDiv, Strike, LTD, SQD, IV, Vo, OI, UnderPx, EmMrgnTrgDiv
            FROM read_parquet(?) ORDER BY Date, SQD, Strike, Code
            """, [str(path)]).df()
        for day, rows in frame.groupby('Date', sort=False):
            yield pd.Timestamp(day), rows


def indicators(db, paths, cash_days, expiry_calendar):
    source, quality = {}, Counter()
    prior, earlier = no_previous(), no_previous()
    previous_day = None
    decision_days = set(cash_days)
    for day, rows in session_rows(db, paths):
        assert previous_day is None or day > previous_day
        previous_day = day
        quality['exception_rows'] += int(rows.EmMrgnTrgDiv.ne('002').sum())
        normal = rows.loc[rows.EmMrgnTrgDiv.eq('002')]
        if normal.empty:
            continue
        assert not normal.Code.duplicated().any(), day
        quality['rows'] += len(normal)
        quality['source_days'] += 1
        valid = dict(IV=normal.IV.gt(0), Vo=normal.Vo.ge(0), OI=normal.OI.ge(0),
                     CM=normal.CM.notna(), Strike=normal.Strike.gt(0),
                     SQD=normal.SQD.notna(), LTD=normal.LTD.notna())
        for key, is_valid in valid.items():
            quality[f'{key}_days'] += int(is_valid.any())
            quality[f'{key}_complete_days'] += int(is_valid.all())
        if day not in decision_days:
            continue
        common_fields = {key: bool(value.any()) for key, value in valid.items()}
        usable = normal.loc[normal.Strike.gt(0) & normal.LTD.notna() & normal.SQD.notna()
                            & normal.CM.notna() & normal.PCDiv.isin(['1', '2'])].copy()
        for field in ('IV', 'Vo', 'OI'):
            usable.loc[~valid[field].reindex(usable.index), field] = np.nan
        spot_values = normal.loc[normal.UnderPx.gt(0), 'UnderPx'].unique()
        assert len(spot_values) <= 1, day
        spot = float(spot_values[0]) if spot_values.size else np.nan
        chains = {pd.Timestamp(sq): group for sq, group in usable.groupby('SQD', sort=True)}
        if previous_day is not None and source:
            gap = cash_days.get_loc(day) - cash_days.get_loc(next(reversed(source)))
            if gap != 1:
                prior, earlier = no_previous(), no_previous()
        item = dict(spot=spot, put_wall=np.nan, call_wall=np.nan, prior_spot=prior['spot'],
                    prior_call_wall=prior['call_wall'], prior_put_wall=prior['put_wall'],
                    quality=common_fields)
        front = []
        for sq, chain in chains.items():
            dates = chain.LTD.unique()
            assert len(dates) == 1 and chain.CM.nunique() == 1 and sq > day, (day, sq)
            ltd = pd.Timestamp(dates[0])
            distance = expiry_calendar.searchsorted(ltd, 'right') - expiry_calendar.searchsorted(day, 'right')
            if distance >= 5:
                front.append(sq)
                if len(front) == 2:
                    break
        if chains and np.isfinite(spot):
            sq = next(iter(chains))
            item.update(sq=sq, sq_wall=wall(chains[sq], spot))
        if front and np.isfinite(spot):
            sq = front[0]
            chain = chains[sq]
            last_chain = contract(prior['chains'], sq)
            older_chain = contract(earlier['chains'], sq)
            current = atm(chain, spot)
            previous = atm(last_chain, prior['spot'])
            older = atm(older_chain, earlier['spot'])
            p, c = (wing(chain, spot, side) for side in ('1', '2'))
            item.update(expiry=sq, atm=current, atm_change=current - previous,
                        atm_fall_twice=float(current < previous < older)
                        if np.isfinite([current, previous, older]).all() else np.nan,
                        pcr=ratio(chain), put_wall=wall(chain, spot, '1'), call_wall=wall(chain, spot, '2'))
            if len(front) == 2:
                item['term'] = current - atm(chains[front[1]], spot)
            if p is not None and c is not None and np.isfinite([p.IV, c.IV]).all():
                item.update(skew=p.IV-c.IV, put_strike=p.Strike, call_strike=c.Strike,
                            put_iv=p.IV, call_iv=c.IV)
            if last_chain is not None:
                matched = chain.merge(last_chain[['Code', 'PCDiv', 'Strike', 'OI', 'IV']],
                                      on=['Code', 'PCDiv', 'Strike'], suffixes=('', '_prior'),
                                      validate='one_to_one')
                puts = band(matched.dropna(subset=['OI', 'OI_prior']), spot, '1')
                if not puts.empty and puts.OI_prior.sum() > 0:
                    item['oi_change'] = puts.OI.sum() / puts.OI_prior.sum() - 1
                if p is not None and c is not None:
                    iv_pairs = matched.set_index('Code').reindex([p.Code, c.Code])
                    changes = iv_pairs.IV - iv_pairs.IV_prior
                    if changes.notna().all():
                        item['call_iv_edge'] = changes.iloc[1] - changes.iloc[0]
        source[day] = item
        earlier, prior = prior, dict(item, chains=dict(list(chains.items())[:5]))
    frame = pd.DataFrame.from_dict(source, orient='index').reindex(cash_days)
    for key in valid:
        frame[key + '_available'] = [
            isinstance(q, dict) and q[key] for q in frame['quality']]
    frame = frame.drop(columns='quality')
    frame['nk_ret'] = frame.spot.pct_change(fill_method=None)
    frame['rv20'] = np.log(frame.spot).diff().rolling(20).std() * np.sqrt(252) * 100
    frame['iv_rv'] = frame.atm - frame.rv20
    return frame, quality


def compare(series, boundary, op):
    return op(series, boundary).astype('boolean').where(series.notna() & pd.notna(boundary))


def tail(series, q):
    # Require 48 valid observations within the previous 60 elapsed sessions.
    history = series.shift()
    boundary = history.rolling(WINDOW, min_periods=48).quantile(q)
    boundary.iloc[:WINDOW] = np.nan
    return compare(series, boundary, pd.Series.ge if q == HIGH else pd.Series.le), boundary


def signal_flags(f, cash_days, expiry_calendar):
    flags = pd.DataFrame(index=f.index)
    for source, key, q in [('skew', 'skew_high', HIGH), ('atm', 'iv_high', HIGH),
                           ('atm', 'iv_low', LOW), ('atm_change', 'iv_jump', HIGH),
                           ('iv_rv', 'gap_high', HIGH), ('pcr', 'pcr_high', HIGH),
                           ('oi_change', 'oi_high', HIGH)]:
        flags[key], f[key + '_cut'] = tail(f[source], q)
    # Two sequential decreases in the contract selected on the decision day.
    # Require at least one high observation of that expiry, at lags 2 through 5.
    same = np.column_stack([f.expiry.eq(f.expiry.shift(n)).to_numpy() for n in range(2, 6)])
    recent = pd.concat({n:flags.iv_high.shift(n) for n in range(2, 6)}, axis=1)
    known = (recent.notna().to_numpy() & same).any(axis=1)
    previous_high = recent.fillna(False).to_numpy(dtype=bool) & same
    settled = pd.Series(previous_high.any(axis=1), index=f.index, dtype='boolean').where(known)
    flags['calm'] = (f.atm_fall_twice.eq(1).astype('boolean').where(f.atm_fall_twice.notna()) & settled)
    flags.loc[~known | f.atm_fall_twice.isna(), 'calm'] = pd.NA
    negative = compare(f.nk_ret, 0, pd.Series.lt)
    positive = compare(f.nk_ret, 0, pd.Series.gt)
    flags['fall_jump'] = (negative & flags.iv_jump & compare(f.atm_change, 0, pd.Series.gt)).where(
        f.nk_ret.notna() & flags.iv_jump.notna())
    flags['term'] = compare(f.term, 0, pd.Series.gt)
    flags['call_lead'] = (positive & compare(f.call_iv_edge, 0, pd.Series.gt)).where(
        f.nk_ret.notna() & f.call_iv_edge.notna())
    flags['call_break'] = compare(f.spot, f.prior_call_wall, pd.Series.gt)
    flags['put_break'] = compare(f.spot, f.prior_put_wall, pd.Series.lt)
    above = (np.floor(f.prior_spot / 500) + 1) * 500
    below = (np.ceil(f.prior_spot / 500) - 1) * 500
    flags['round_up'] = compare(f.spot, above, pd.Series.gt) & compare(above, f.prior_spot*1.03, pd.Series.le)
    flags['round_down'] = compare(f.spot, below, pd.Series.lt) & compare(below, f.prior_spot*.97, pd.Series.ge)
    entry = pd.Series(cash_days, index=cash_days).shift(-1)
    sq_days = expiry_calendar.searchsorted(f.sq) - expiry_calendar.searchsorted(entry)
    sq_known = f.sq.notna() & entry.notna()
    flags['sq_only'] = pd.Series((0 <= sq_days) & (sq_days <= 2), index=f.index, dtype='boolean').where(sq_known)
    flags['sq_pin'] = (flags['sq_only'] & compare((f.sq_wall / f.spot - 1).abs(), .005, pd.Series.le)).where(
        sq_known & (~flags.sq_only.fillna(False) | (f.sq_wall.notna() & f.spot.notna())))
    flags['skew_turn'] = (flags.skew_high & ~flags.skew_high.shift()).where(
        flags.skew_high.notna() & flags.skew_high.shift().notna())
    return flags.shift(1)
