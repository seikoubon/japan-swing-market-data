"""First batch: direct signals from earnings reports and forecast revisions."""
import numpy as np
import pandas as pd


def dividends(f, actions):
    changed = {
        str(code): np.sort(g.Date.to_numpy(dtype="datetime64[D]"))
        for code, g in actions.groupby("Code")
    }
    valid = []
    for r in f.itertuples(index=False):
        events = changed.get(r.code)
        if pd.isna(r.old_dps_stamp):
            valid.append(False)
        elif events is None:
            valid.append(True)
        else:
            prior = np.datetime64(r.old_dps_stamp.date())
            # A published dividend plan issued after the action uses the new basis.
            release_day = np.datetime64(r.stamp.date())
            valid.append(events.searchsorted(prior, side="right") == events.searchsorted(release_day, side="right"))
    same_unit = f.FDivUnit.fillna(0).eq(f.old_dps_unit.fillna(0))
    # For actual between-session steps, drop anything requiring historical split conversion.
    return pd.Series(valid, index=f.index) & same_unit


def select(frame, actions):
    f = frame.loc[frame.on_last_stamp & frame.window_unverified.eq(0) & ~frame.contaminated].copy()
    curr = f.stamp.dt.normalize()
    earn = f.kind.eq("earn") & curr.lt(f.fiscal_end) & f.window_earn_count.eq(1)
    div = f.kind.eq("dividend") & curr.le(f.fiscal_end) & f.window_earn_count.eq(0) & dividends(f, actions)
    report = f.kind.eq("report") & f.initial
    year = report & f.CurPerType.eq("FY")
    annual = year & f.adjacent_next
    scores = {}

    profit_growth = f.FOP / f.old_op.where(f.old_op.gt(0)) - 1
    earlier_growth = f.old_op / f.op_older.where(f.op_older.gt(0)) - 1
    scores["IDR01"] = profit_growth.where(earn & profit_growth.ge(.10) & earlier_growth.ge(.10))

    old_sales = f.old_sale.where(f.old_sale.gt(0))
    new_sales = f.FSales.where(f.FSales.gt(0))
    margin_gain = f.FOP / new_sales - f.old_op / old_sales
    scores["IDR02"] = margin_gain.where(earn & f.old_op.gt(0) & f.FOP.gt(0)
                                       & (new_sales / old_sales - 1).ge(.03) & margin_gain.ge(.01))

    profit_change = (f.FOP - f.old_op) / old_sales
    scores["IDR03"] = profit_change.where(earn & f.old_op.lt(0) & f.FOP.gt(0) & profit_change.ge(.02))
    scores["IDR04"] = profit_change.where(earn & f.old_op.gt(0) & f.FOP.gt(0) & new_sales.notna()
                                          & f.FNP.le(f.old_np) & profit_change.ge(.01))

    dps_gain = f.FDivAnn / f.old_dps.where(f.old_dps.gt(0)) - 1
    scores["IDR05"] = dps_gain.where(div & dps_gain.ge(.10))
    scores["IDR06"] = f.FDivAnn.where(div & f.FDivAnn.gt(0) & f.old_dps.eq(0) & f.old_op.gt(0))

    higher_dividend = f.NxFDivAnn / f.DivAnn.where(f.DivAnn.gt(0)) - 1
    eps_growth = f.NxFEPS / f.EPS.where(f.EPS.gt(0)) - 1
    payout = f.NxFDivAnn / f.NxFEPS.where(f.NxFEPS.gt(0))
    same_unit = f.NxFDivUnit.fillna(0).eq(f.DivUnit.fillna(0))
    scores["IDR07"] = higher_dividend.where(annual & same_unit & eps_growth.le(-.05)
                                            & payout.le(.80) & higher_dividend.ge(.10))

    half_beat = f.OP / f.old_half_op.where(f.old_half_op.gt(0)) - 1
    full_revised = (f.FOP / f.old_op.where(f.old_op.gt(0)) - 1).abs()
    surprise = (f.OP - f.old_half_op) / f.old_op.where(f.old_op.gt(0))
    scores["IDR08"] = surprise.where(report & f.CurPerType.eq("2Q") & half_beat.ge(.15) & full_revised.le(.01))

    op_gain = f.OP - f.prev_OP
    cfo_gain = f.CFO - f.prev_CFO
    score = op_gain / f.prev_Sales.where(f.prev_Sales.gt(0))
    scores["IDR09"] = score.where(year & f.prev_OP.gt(0) & f.prev_CFO.gt(0)
                                   & op_gain.ge(.15 * f.prev_OP) & cfo_gain.ge(op_gain) & f.CFO.ge(f.OP))

    best = f[["OP", "prev_OP", "prev2_OP"]].max(axis=1, skipna=False)
    shift = f.NxFOP / best.where(best.gt(0)) - 1
    sales_growth = f.NxFSales / f.Sales.where(f.Sales.gt(0)) - 1
    scores["IDR10"] = shift.where(annual & f[["OP", "prev_OP", "prev2_OP"]].min(axis=1, skipna=False).gt(0)
                                  & f.OP.ge(.90 * best) & shift.ge(.15) & sales_growth.ge(.03))

    keys = ["entry", "code", "DiscNo", "stamp", "DocType", "CurFYSt", "CurFYEn", "CurPerType",
            "old_op_doc", "old_dps_doc", "old_half_op_doc", "op_older_doc", "prev_doc", "prev2_doc",
            "old_op", "op_older", "FOP", "old_dps", "FDivAnn", "DivAnn", "NxFDivAnn",
            "EPS", "NxFEPS", "old_half_op", "OP", "old_sale", "FSales", "old_np", "FNP",
            "Sales", "NxFSales", "NxFOP", "CFO", "prev_OP", "prev_CFO"]
    return {key: f.loc[score.gt(0), keys].assign(score=score[score.gt(0)]) for key, score in scores.items()}
