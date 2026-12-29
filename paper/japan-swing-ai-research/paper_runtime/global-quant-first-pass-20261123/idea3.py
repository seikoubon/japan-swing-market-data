"""Compare stock selection and timing in the same reversal universe."""
import sys

from common import (Earnings, Market, comparisons, daily_arms, daily_summary, mean, np,
                    pd, results, save, tails, week_ci, write_rows)

TIMING = {"same": {1: (1, 5), -1: (1, 5)}, "asym": {1: (1, 3), -1: (2, 10)}}
COMPARISONS = [("resid_same", "raw_same"), ("resid_asym", "raw_asym"),
               ("raw_asym", "raw_same"), ("resid_asym", "resid_same"), ("resid_asym", "raw_same")]


def score_day(m, e, t):
    cap, cash, trend, beta, sector = m.lag_features(t)
    daily = m.ret[t]
    available = (np.isfinite(daily) & (cap > 0) & (cash > 0) & np.isfinite(trend) & np.isfinite(beta)
                 & (sector > 0) & (sector != 9999))
    before = int(available.sum())
    available[e.blocked(t)] = False
    ids = np.flatnonzero(available)
    assert len(ids) >= 100
    _, g = np.unique(sector[ids], return_inverse=True)
    pop = np.bincount(g)
    regressors = np.column_stack([daily[ids], np.log(cap[ids]), np.log(cash[ids]), trend[ids], beta[ids]])
    # Demeaning within industry is equivalent to including the industry intercepts.
    for a in regressors.T:
        a -= (np.bincount(g, weights=a) / pop)[g]
    y = regressors[:, 0]
    x = regressors[:, 1:]
    coeff, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ coeff
    assert rank == 4 and np.abs(np.bincount(g, weights=res)).max() < 1e-7
    full_res = np.full(len(m.codes), np.nan)
    full_res[ids] = res
    return ids, daily, full_res, before


def interaction(d):
    sub = d.droplevel(0)
    out = []
    for side in ["long", "short", "pair"]:
        a = sub.loc["resid_asym", side] - sub.loc["resid_same", side]
        b = sub.loc["raw_asym", side] - sub.loc["raw_same", side]
        same = (a - b).dropna()
        out.append(dict(side=side, days=len(same), bp=mean(same), week_ci95_bp=week_ci(same)))
    return out


def run(stages):
    m = Market()
    e = Earnings(m)
    for stage, first, last in m.stages(stages):
        print(f"idea 3 {stage}", flush=True)
        rows, universes = [], []
        e.reset()
        for t in range(first, last+1):
            ids, raw, resid, before = score_day(m, e, t)
            picked = {"raw": tails(raw, ids, signed=True), "resid": tails(resid, ids, signed=True)}
            universes.append({"signal": m.dates[t], "possible": before, "after_earnings_exclusion": len(ids),
                              "long_overlap": len(np.intersect1d(picked["raw"][1], picked["resid"][1])),
                              "short_overlap": len(np.intersect1d(picked["raw"][-1], picked["resid"][-1])),
                              "raw_long": len(picked["raw"][1]), "resid_long": len(picked["resid"][1]),
                              "raw_short": len(picked["raw"][-1]), "resid_short": len(picked["resid"][-1])})
            for source, chosen in picked.items():
                val = raw if source == "raw" else resid
                for kind, offsets in TIMING.items():
                    for side, selected in chosen.items():
                        ent, ex = offsets[side]
                        rows.append(m.fills(stage, f"{source}_{kind}", t, t+ent, t+ex, selected, side,
                                            last, score=val[selected], size=len(ids), hold=ex-ent+1))
        trade = pd.concat(rows, ignore_index=True)
        trade["market_excess_bp"] = trade.gross_bp - trade.topix_bp
        assert (trade.entry > trade.signal).all()
        d = daily_arms(trade)
        u = pd.DataFrame(universes)
        write_rows(f"idea3-{stage}.parquet", trade)
        write_rows(f"idea3-universe-{stage}.parquet", u)
        save(f"idea3-{stage}.json", dict(universe={k: float(v) for k, v in u.drop(columns="signal").median().items()},
             sides=results(trade), pairs=daily_summary(d), matched=comparisons(d, COMPARISONS, True),
             matched_excess=comparisons(daily_arms(trade, "market_excess_bp"), COMPARISONS),
             interaction=interaction(d)))
        print(f"idea 3 {stage}: {len(trade)} orders", flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
