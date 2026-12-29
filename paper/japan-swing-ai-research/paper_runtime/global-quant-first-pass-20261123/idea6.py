"""Weekday-matched intra-month windows for the 52-week-high cross-section."""
import sys

from common import (Market, daily_arms, daily_summary, mean, np, pd, results, save,
                    tails, week_ci, write_rows)


def windows(m, lo, hi):
    weekdays = pd.to_datetime(m.dates).day_of_week.to_numpy()
    months = np.unique(np.array([s[:7] for s in m.dates[lo:hi+1]]))
    for month in months:
        sessions = np.flatnonzero(np.char.startswith(m.dates, month))
        a, b = sessions[-1] - 9, sessions[-1] - 4
        seq = weekdays[a:b+1].tolist()
        other = [k for k in sessions[:-5] if (k + 5 < a or k > b) and weekdays[k:k+6].tolist() == seq]
        yield month, sessions[-1], a, b, min(other, key=lambda k: (abs(a-k), k)) if other else None


def within_industry_score(m, entry):
    t = entry - 1
    high = m.high[t-251:t+1] / m.scale[t-251:t+1]
    h = np.max(high, axis=0)
    c = m.close[t] / m.scale[t]
    sector, cap = m.sector[t], m.cap[t]
    mom = m.close_return(t, 126, np.arange(len(m.codes)))
    good = (m.run[t] >= 252) & (cap > 0) & (sector > 0) & (sector != 9999) & np.isfinite(h) & (h > 0)
    good &= np.isfinite(mom) & (high > 0).all(axis=0)
    ids = np.flatnonzero(good)
    ratio = np.divide(c, h, out=np.full(len(m.codes), np.nan), where=h>0)
    val = np.full(len(m.codes), np.nan)
    for group in np.unique(sector[ids]):
        idx = ids[sector[ids] == group]
        if len(idx) < 8:
            continue
        x = np.column_stack([np.ones(len(idx)), np.log(cap[idx]), mom[idx]])
        y = ratio[idx]
        a, *_ = np.linalg.lstsq(x, y, rcond=None)
        val[idx] = y - x @ a
    ids = ids[np.isfinite(val[ids])]
    return ids, val, cap, mom, sector, ratio


def paired_tail(ids, val, cap, mom, sector):
    p = tails(-val, ids)
    low, high = p[-1], p[1]
    alive = np.ones(len(low), dtype=bool)
    matched_high, matched_low = [], []
    for j in high:
        cap_distance = np.abs(np.log(cap[low]/cap[j]))
        mom_distance = np.abs(mom[low]-mom[j])
        eligible = (sector[low] == sector[j]) & (cap_distance <= np.log(2)) & (mom_distance <= .10) & alive
        choices = np.flatnonzero(eligible)
        if len(choices) == 0:
            continue
        distance = (cap_distance[choices]/np.log(2))**2 + (mom_distance[choices]/.10)**2
        pick = choices[np.lexsort((low[choices], distance))[0]]
        alive[pick] = False
        matched_high.append(j)
        matched_low.append(low[pick])
    return np.array(matched_high, dtype=int), np.array(matched_low, dtype=int)


def matched_months(d):
    sub = d.droplevel(0)
    out = []
    for side in ["long", "short", "pair"]:
        a = sub.loc["month_end", side]
        b = sub.loc["weekday", side]
        # Signal dates differ by design. The month is the common observation.
        a.index = a.index.str.slice(0, 7)
        b.index = b.index.str.slice(0, 7)
        diff = (a-b).dropna()
        end = a.loc[diff.index]
        control = b.loc[diff.index]
        dated = diff.copy()
        dated.index = dated.index + "-01"
        out.append(dict(side=side, months=len(diff), month_end_bp=mean(end), weekday_bp=mean(control),
                        delta_bp=mean(diff), month_resampling_ci95_bp=week_ci(dated)))
    return out


def run(stages):
    m = Market()
    for stage, first, last in m.stages(stages):
        print(f"idea 6 {stage}", flush=True)
        rows, audit = [], []
        for month, month_end, entry, exit_day, other in windows(m, first, last):
            row = dict(month=month, month_end=m.dates[month_end], main_entry=m.dates[entry], main_exit=m.dates[exit_day],
                       weekday_window=m.dates[other] if other is not None else None)
            audit.append(row)
            for arm, start, end in [("month_end", entry, exit_day), ("weekday", other, None if other is None else other+5)]:
                if start is None or start < first or start > last:
                    continue
                t = start-1
                ids, val, cap, mom, sector, ratio = within_industry_score(m, start)
                high, low = paired_tail(ids, val, cap, mom, sector)
                assert (sector[high] == sector[low]).all() and (np.abs(mom[high]-mom[low]) <= .10).all()
                row[arm + "_universe"] = len(ids)
                row[arm + "_pairs"] = len(high)
                for side, chosen, against in [(1, high, low), (-1, low, high)]:
                    rows.append(m.fills(stage, arm, t, start, end, chosen, side, last,
                                        month=month, code_other=m.codes[against], match=np.arange(len(chosen)),
                                        score=val[chosen], to_high=ratio[chosen], cap=cap[chosen],
                                        momentum=mom[chosen], sector=sector[chosen], n_eligible=len(ids)))
        trade = pd.concat(rows, ignore_index=True)
        both_legs = (trade[trade.status.eq("ok")].groupby(["arm", "month", "match"]).side
                     .transform("size").eq(2))
        trade["both_legs"] = both_legs.reindex(trade.index, fill_value=False)
        d = daily_arms(trade[trade.both_legs])
        write_rows(f"idea6-{stage}.parquet", trade)
        save(f"idea6-{stage}.json", dict(months=audit, sides=results(trade), complete_pair_sides=results(trade[trade.both_legs]),
             pairs=daily_summary(d), same_month=matched_months(d)))
        print(f"idea 6 {stage}: {len(trade)} orders", flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
