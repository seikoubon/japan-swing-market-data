"""Second batch: recovery milestones and cash returns directly disclosed by issuers."""
import pandas as pd

from signals_core import dividends


def select(frame, actions):
    f = frame.loc[frame.on_last_stamp & frame.window_unverified.eq(0) & ~frame.contaminated].copy()
    day = f.stamp.dt.normalize()
    earn = f.kind.eq("earn") & day.lt(f.fiscal_end) & f.window_earn_count.eq(1)
    new_annual = f.kind.eq("report") & f.initial & f.CurPerType.eq("FY") & f.adjacent_next
    scores = {}

    initial = f.first_target_OP.where(f.first_target_OP.gt(0))
    recovery = (f.FOP - f.old_op) / initial
    scores["IDR11"] = recovery.where(earn & f.old_op.le(.90 * initial) & f.FOP.ge(initial))

    elapsed = (day - f.CurFYSt).dt.days
    last_actual = f.first_target_actual_OP.where(f.first_target_actual_OP.gt(0))
    first_better = f.FOP / last_actual - 1
    scores["IDR12"] = first_better.where(earn & elapsed.between(0, 180) & f.first_target_doc.ne("")
                                         & f.first_target_OP.isna() & f.first_target_sales.isna()
                                         & ~f.had_explicit_op & f.FSales.gt(0) & first_better.ge(.10))

    realized = f.OP / f.Sales.where(f.Sales.gt(0))
    quarter = f.kind.eq("report") & f.initial & f.CurPerType.isin(["2Q", "3Q"])
    exceeds = f.quarter_ytd_this_previous_OP.lt(0) & f.quarter_ytd_prev_OP.le(0) & f.quarter_ytd_prev_previous_OP.le(0)
    scores["IDR13"] = realized.where(quarter & exceeds & realized.gt(0))

    prior_dps = f.prev_DivAnn.where(f.prev_DivAnn.gt(0))
    older = f.assign(old_dps_stamp=f.prev_stamp, old_dps_unit=f.prev_DivUnit)
    payout_restored = f.FDivAnn.div(prior_dps).between(1, 1.05)
    isolated = f.kind.eq("dividend") & day.le(f.fiscal_end) & f.window_earn_count.eq(0)
    scores["IDR14"] = (f.FDivAnn - f.old_dps).where(isolated & dividends(f, actions) & dividends(older, actions)
                                                   & f.old_dps.ge(0) & f.old_dps.le(.90 * prior_dps) & payout_restored)

    fcf = f.CFO + f.CFI
    prev_fcf = f.prev_CFO + f.prev_CFI
    shares = f.ShOutFY - f.TrShFY
    cash_payout = f.NxFDivAnn * shares.where(shares.gt(0))
    dps_growth = f.NxFDivAnn / f.DivAnn.where(f.DivAnn.gt(0)) - 1
    same_units = f.NxFDivUnit.fillna(0).eq(f.DivUnit.fillna(0))
    cash_recovery = (f.CFO.gt(0) & f.prev_CFO.gt(0) & f.CFI.le(0) & f.prev_CFI.le(0)
                     & prev_fcf.lt(0) & fcf.gt(0) & (f.CFO - f.prev_CFO).ge(.5 * (fcf - prev_fcf)))
    scores["IDR15"] = dps_growth.where(new_annual & cash_recovery & same_units & cash_payout.le(fcf) & dps_growth.ge(.10))

    sales_prior = f.old_sale.where(f.old_sale.gt(0))
    reduced_loss = f.FOP - f.old_op
    improvement = reduced_loss / sales_prior
    scores["IDR16"] = improvement.where(earn & f.prev_Sales.gt(0) & f.FSales.ge(.99 * sales_prior)
                                         & f.old_op.lt(0) & f.FOP.lt(0) & reduced_loss.ge(-.5 * f.old_op) & improvement.ge(.01))

    keys = ["entry", "code", "DiscNo", "stamp", "DocType", "CurFYSt", "CurFYEn", "CurPerType",
            "first_target_doc", "first_target_OP", "first_target_actual_OP", "FOP", "old_op_doc",
            "old_op", "prev_doc", "prev_DivAnn", "old_dps", "FDivAnn", "DivAnn", "NxFDivAnn", "ShOutFY", "TrShFY",
            "quarter_ytd_prev_OP", "quarter_ytd_prev_previous_OP", "quarter_ytd_this_previous_OP", "OP",
            "old_sale", "FSales", "prev_Sales", "Sales", "prev_CFO", "prev_CFI", "CFO", "CFI"]
    return {key: f.loc[score.gt(0), keys].assign(score=score[score.gt(0)]) for key, score in scores.items()}
