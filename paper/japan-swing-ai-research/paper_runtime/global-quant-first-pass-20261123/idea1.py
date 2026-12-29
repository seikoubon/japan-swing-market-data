"""Buying and selling before the date announced on the point-in-time schedule."""
from collections import Counter
from datetime import date
import sys

from common import (Earnings, Market, cash_close, comparisons, daily_arms, daily_summary,
                    np, pd, results, save, tails, write_rows)

ARMS = ("earnings_max", "other_max", "momentum")


def prior_year(m, earnings, year):
    returns = np.full(len(m.codes), np.nan)
    end = np.full(len(m.codes), -1, dtype=int)
    mask = np.zeros_like(m.close, dtype=bool)
    docs = earnings.first_reports[earnings.first_reports.day.str.startswith(str(year))]
    for code, g in docs.groupby("Code", sort=False):
        if code not in m.ids:
            continue
        j = m.ids[code]
        shifts = []
        for day, clock in zip(g.day, g.clock):
            k = m.dates.searchsorted(day)
            if m.dates[k] == day and (clock is None or clock >= cash_close(day)):
                k += 1
            # Include both possible reaction dates in the exclusion if time is absent.
            mask[k - (2 if clock is None else 1):k+4, j] = True
            shifts.append(k)
        if len(g) != 4 or set(g.fq) != {"1Q", "2Q", "3Q", "FY"} or g.clock.isna().any() or g.ambiguous.any():
            continue
        windows = np.array(shifts, dtype=int) + 1
        if windows.min() < 3 or windows.max() > m.data_end:
            continue
        rr = np.array([m.close_return(t, 3, j) - (m.topix_c[t] / m.topix_c[t-3] - 1) for t in windows])
        if np.isfinite(rr).all():
            returns[j] = rr.max()
            end[j] = windows.max()
    rows = np.flatnonzero(np.char.startswith(m.dates, str(year)))
    rows = rows[3:]
    ids = np.arange(len(m.codes))
    other = np.array([m.close_return(t, 3, ids) - (m.topix_c[t] / m.topix_c[t-3] - 1) for t in rows])
    other[mask[rows]] = np.nan
    # Carry forward the daily maximum so late in-year windows cannot leak into January orders.
    return returns, end, rows, np.maximum.accumulate(np.where(np.isfinite(other), other, -np.inf), axis=0), np.cumsum(np.isfinite(other), axis=0, dtype=np.int16)


def known_before_open(day, clock, entry):
    return day < entry or (day == entry and clock is not None and clock <= "08:30:00")


def matching_actual(m, earnings, key, e, known_at=None):
    plan = date.fromisoformat(m.dates[e])
    options = []
    for actual in earnings.actual_by_key[key]:
        if known_at is not None and not known_before_open(actual[0], actual[1], known_at):
            continue
        shift = (date.fromisoformat(actual[0]) - plan).days
        if -120 <= shift <= 90:
            options.append((abs(shift), actual))
    return min(options, key=lambda x: x[0])[1] if options else None


def replays(m, e, a, last, t, stake, j, key, pub, actual):
    scheduled = t + 10
    planned = m.dates[scheduled]
    close, amendment, change_at, changed = scheduled - 1, False, None, None
    for usable, change_pub, new in e.changed[key]:
        if t < usable <= close and new != planned:
            close, amendment, change_at, changed = usable, True, change_pub, new
            break
    start = m.dates[t]
    end = m.dates[close]
    finish_clock = "09:00:00" if amendment else cash_close(end)
    if actual:
        actual_day, clock, per, doc, ambiguous = actual
        # This audit cannot change an already-simulated order.
        preopen_window = actual_day == start and (clock is None or "08:30:00" < clock <= "09:00:00")
        open_window = start < actual_day < end or (
            actual_day == start and clock is not None and clock > "09:00:00" and (start < end or clock < finish_clock)
        ) or (start < actual_day == end and clock is not None and clock < finish_clock)
        unknown = (clock is None or ambiguous) and start <= actual_day <= end
        # A cutoff before the scheduled exit still permits factual observations through the data end.
        if unknown:
            span = "unknown_time"
        elif preopen_window:
            span = "after_cutoff_before_open"
        elif open_window:
            span = "crossed"
        elif actual_day == end and clock == finish_clock:
            span = "exit_time_tie"
        else:
            span = "outside"
    else:
        actual_day = clock = doc = per = None
        span = "no_matched_actual"
    return m.fills(stake[0], a, t, t, close, [j], stake[1], last, exit_at_open=amendment,
                   planned=planned, pub=pub, fq=key[1], fye=key[2], amended=amendment,
                   changed_pub=change_at, changed_plan=changed, actual_day=actual_day, actual_clock=clock,
                   actual_doc=doc, actual_period=per, audit=span)


def decide(m, earnings, t, scores, used, record):
    day = m.dates[t]
    lower_pub = (date.fromisoformat(day) - pd.Timedelta(days=180)).isoformat()
    candidates = {}
    for k in range(t+1, t+11):
        for key in sorted(earnings.by_plan[m.dates[k]]):
            j = key[0]
            pub, _ = earnings.state[key]
            if j in candidates or m.sector[t-1, j] == 0 or pub < lower_pub:
                continue
            if matching_actual(m, earnings, key, k, known_at=day) is not None:
                record["already_reported_excluded"] += int(k == t+10)
                continue
            candidates[j] = k, key, pub
    record["at_entry_from_live_plan"] += sum(k == t+10 for k, *_ in candidates.values())
    ids = np.fromiter((j for j in candidates if all(np.isfinite(x[j]) for x in scores)), dtype=int)
    record["at_entry_common_inputs"] += sum(candidates[j][0] == t+10 for j in ids)
    record["ranked_issuer_days"] += len(ids)
    record["days_with_rank"] += int(len(ids) >= 10)
    for a, val in zip(ARMS, scores):
        # Rank each day before filtering to companies whose entry is today.
        for side, chosen in tails(-val, ids).items():
            for j in chosen:
                planned, key, pub = candidates[j]
                if planned != t+10:
                    continue
                if t - used.get((a, key), -1000) <= 90:
                    record["repeat_order_suppressed"] += 1
                    continue
                used[a, key] = t
                yield a, side, j, key, pub, matching_actual(m, earnings, key, planned), val[j], len(ids)


def run(stages):
    m = Market()
    equity = np.arange(len(m.codes))
    earnings = Earnings(m)
    for stage, first, last in m.stages(stages):
        print(f"idea 1 {stage}", flush=True)
        rows = []
        record = Counter()
        record["conflicting_same_date_versions_all_years"] = earnings.schedule_conflicts
        prev_year = 0
        earnings.reset()
        used = {}
        for t in range(first, last+1):
            year = int(m.dates[t][:4]) - 1
            if year != prev_year:
                prev_year = year
                past, complete, controls_by_t, max_other, other_n = prior_year(m, earnings, year)
                record[f"score_issuers_{year}"] = int(np.isfinite(past).sum())
            earnings.through(t)
            known = np.where(complete < t, past, np.nan)
            k = controls_by_t.searchsorted(t) - 1
            other = np.where(other_n[k] >= 120, max_other[k], np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                momentum = m.close_return(t-21, 231, equity)
            for a, side, j, key, pub, actual, score, rank_n in decide(m, earnings, t, (known, other, momentum), used, record):
                f = replays(m, earnings, a, last, t, (stage, side), j, key, pub, actual)
                f["score"] = score
                f["rank_pool_n"] = rank_n
                rows.append(f)
        trade = pd.concat(rows, ignore_index=True)
        assert (trade.pub < trade.entry).all()
        assert (trade.exit >= trade.entry).all()
        assert (trade.loc[trade.amended, "changed_pub"] < trade.loc[trade.amended, "exit"]).all()
        assert (trade.loc[trade.status.eq("ok"), "gross_bp"] == trade.loc[trade.status.eq("ok"), "net_bp"]).all()
        d = daily_arms(trade)
        avoid = trade.audit.isin(["crossed","after_cutoff_before_open","exit_time_tie"])
        controls = [("earnings_max", "other_max"), ("earnings_max", "momentum")]
        audit = (trade.groupby(["arm", "side", "audit", "amended"], dropna=False).size()
                 .reset_index(name="n").to_dict("records"))
        examples = trade[trade.audit.eq("crossed") & trade.arm.eq("earnings_max")][
            ["signal", "code", "side", "pub", "planned", "exit", "exit_type", "actual_day", "actual_clock", "actual_doc"]
        ].head(12).to_dict("records")
        write_rows(f"idea1-{stage}.parquet", trade)
        save(f"idea1-{stage}.json", dict(funnel=dict(record), sides=results(trade), pairs=daily_summary(d),
             matched=comparisons(d, controls, True),
             matched_without_disclosure_overlap=comparisons(daily_arms(trade[~avoid]), controls),
             audit=audit, crosses=examples))
        print(f"idea 1 {stage}: {len(trade)} orders", flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
