"""Earnings reaction, coordinated payouts, and complementary forecast revisions."""
import numpy as np
import pandas as pd

from signals_core import dividends

REQUIRES_MARKET = True

TIMING_FIELDS = ["entry", "code", "DiscNo", "stamp", "DocType", "CurFYSt", "CurFYEn", "CurPerType"]


def oversold(frame, market):
    up = frame.OP / frame.old_op.where(frame.old_op.gt(0)) - 1
    condition = (frame.kind.eq("report") & frame.CurPerType.eq("FY") & frame.initial & frame.adjacent_next
                 & up.ge(.10) & frame.NxFOP.ge(frame.OP))
    event = frame.loc[condition, TIMING_FIELDS + ["old_op", "old_op_doc", "OP", "NxFOP"]].assign(score=up[condition])
    index = dict(zip(market.codes, range(len(market.codes))))
    event["t"] = market.dates.searchsorted(event.entry)
    event["column"] = event.code.map(index)
    event = event.loc[event.column.notna() & event.t.lt(len(market.dates) - 1)].copy()
    t = event.t.to_numpy(dtype=int)
    code = event.column.to_numpy(dtype=int)
    today = market.b[t, code]
    prior = market.b[t - 1, code]
    previous_vol = market.liq[t - 1, code]
    reflected_volume = market.x["va"][t, code] / previous_vol
    price_reaction = today["c"] / prior["c"] - 1
    good = ((price_reaction <= -.01) & (reflected_volume >= 1.25) & (today["f"] == 1)
            & (prior["ep"] == today["ep"]) & (today["ep"] > 0) & (today["ok"] == 1)
            & (prior["ok"] == 1) & (today["r"] == 0) & (today["c"] > 0) & (prior["c"] > 0))
    event["measured_response_day"] = event.entry
    event["response_close_return"] = price_reaction
    event["response_turnover_ratio"] = reflected_volume
    event["entry"] = market.dates[t + 1]
    return event.loc[good].drop(columns=["t", "column"])


def coordinated(frame, actions):
    earnings = frame.loc[frame.kind.eq("earn") & frame.window_earn_count.eq(1)].copy()
    div_updates = frame.loc[frame.kind.eq("dividend"), ["code", "stamp", "CurFYSt", "CurFYEn", "FDivAnn", "FDivUnit", "DiscNo"]]
    key = ["code", "stamp", "CurFYSt", "CurFYEn"]
    div_updates = div_updates.drop_duplicates(key, keep=False)
    joined = earnings.merge(div_updates, on=key, how="left", suffixes=("", "_div"), validate="one_to_one")
    clash = joined.FDivAnn.notna() & joined.FDivAnn_div.notna() & joined.FDivAnn.ne(joined.FDivAnn_div)
    implied = joined.copy()
    implied["FDivAnn"] = joined.FDivAnn.combine_first(joined.FDivAnn_div)
    implied["FDivUnit"] = joined.FDivUnit.combine_first(joined.FDivUnit_div)
    higher_div = implied.FDivAnn / implied.old_dps.where(implied.old_dps.gt(0)) - 1
    higher_op = implied.FOP / implied.old_op.where(implied.old_op.gt(0)) - 1
    scope = (~clash & implied.stamp.dt.normalize().lt(implied.fiscal_end) & dividends(implied, actions)
             & higher_div.ge(.10) & higher_op.ge(.10))
    columns = TIMING_FIELDS + ["DiscNo_div", "old_op_doc", "old_dps_doc", "old_dps", "FDivAnn", "old_op", "FOP"]
    return implied.loc[scope, columns].assign(score=np.minimum(higher_div[scope], higher_op[scope]))


def select(frame, actions, market):
    f = frame.loc[frame.on_last_stamp & frame.window_unverified.eq(0) & ~frame.contaminated].copy()
    earn = f.kind.eq("earn") & f.window_earn_count.eq(1) & f.stamp.dt.normalize().lt(f.fiscal_end)
    old_sales = f.old_sale.where(f.old_sale.gt(0))
    old_op = f.old_op.where(f.old_op.gt(0))
    sales_drop = f.FSales / old_sales - 1
    profit_move = f.FOP / old_op - 1
    positive_change = (f.FOP - old_op) / old_sales
    reduction = positive_change.where(earn & f.FSales.gt(0) & sales_drop.le(-.03) & profit_move.ge(.10))

    old_half = f.old_half_op.where(f.old_half_op.gt(0))
    second_prior = (f.old_op - old_half).where((f.old_op - old_half).gt(0))
    second_current = f.FOP - f.FOP2Q
    half_growth = f.FOP2Q / old_half - 1
    year_growth = f.FOP / old_op - 1
    second_growth = second_current / second_prior - 1
    quarter = f.kind.eq("report") & f.initial & f.CurPerType.eq("1Q")
    expanded = second_growth.where(quarter & half_growth.abs().le(.01) & year_growth.ge(.10) & second_growth.ge(.20))

    columns = TIMING_FIELDS + ["old_op_doc", "old_op", "FOP", "old_sale", "FSales", "old_half_op_doc", "old_half_op", "FOP2Q"]
    return {
        "IDR19": oversold(f, market),
        "IDR20": coordinated(f, actions),
        "IDR21": f.loc[reduction.gt(0), columns].assign(score=reduction[reduction.gt(0)]),
        "IDR22": f.loc[expanded.gt(0), columns].assign(score=expanded[expanded.gt(0)]),
    }
