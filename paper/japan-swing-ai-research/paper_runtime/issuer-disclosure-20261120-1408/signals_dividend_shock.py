"""Evaluate a later open only after the full public response to a dividend cut."""
import numpy as np

from signals_core import dividends

REQUIRES_MARKET = True


def select(frame, actions, market):
    f = frame.loc[frame.on_last_stamp & frame.window_unverified.eq(0) & ~frame.contaminated].copy()
    good = (f.kind.eq("dividend") & f.window_earn_count.eq(0) & f.stamp.dt.normalize().le(f.fiscal_end)
            & f.old_dps.gt(0) & f.FDivAnn.gt(0) & f.FDivAnn.le(.8 * f.old_dps)
            & f.old_op.gt(0) & dividends(f, actions))
    fields = ["entry", "code", "DiscNo", "stamp", "old_dps", "old_dps_doc", "FDivAnn", "old_op", "old_op_doc"]
    selected = f.loc[good, fields].copy()
    positions = dict(zip(market.codes, range(len(market.codes))))
    selected["t"] = market.dates.searchsorted(selected.entry)
    selected["column"] = selected.code.map(positions)
    selected = selected.loc[selected.column.notna() & selected.t.lt(len(market.dates) - 1)].copy()
    t = selected.t.to_numpy(dtype=int)
    col = selected.column.to_numpy(dtype=int)
    reaction = market.b[t, col]
    before = market.b[t - 1, col]
    price_loss = before["c"] - reaction["c"]
    dividend_loss = (selected.old_dps - selected.FDivAnn).to_numpy()
    turn = market.x["va"][t, col] / market.liq[t - 1, col]
    price_move = price_loss / before["c"]
    selected["measured_response_day"] = selected.entry
    selected["entry"] = market.dates[t + 1]
    selected["response_close_loss"] = price_move
    selected["response_turnover_ratio"] = turn
    selected["score"] = (price_loss - dividend_loss) / before["c"]
    followup = frame.loc[frame.window_earn_count.gt(0), ["entry", "code"]].drop_duplicates()
    stopped = set(zip(followup.entry, followup.code))
    no_update = np.asarray([(d, c) not in stopped for d, c in zip(selected.entry, selected.code)], dtype=bool)
    valid = (no_update & (price_move >= .03) & (price_loss >= 3 * dividend_loss) & (turn >= 1.25)
             & (before["c"] > 0) & (reaction["c"] > 0) & (reaction["f"] == 1)
             & (reaction["r"] == 0) & (reaction["ep"] == before["ep"]) & (reaction["ep"] > 0)
             & (reaction["ok"] == 1) & (before["ok"] == 1))
    return {"IDR29": selected.loc[valid].drop(columns=["t", "column"])}
