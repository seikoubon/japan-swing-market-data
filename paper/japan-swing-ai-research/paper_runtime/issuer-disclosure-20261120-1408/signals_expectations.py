"""Compare announcement changes at a fixed reference price and at a fiscal-year boundary."""
import numpy as np
import pandas as pd

from signals_core import dividends

REQUIRES_MARKET = True
KEYS = ["entry", "code", "DiscNo", "stamp", "DocType", "CurFYSt", "CurFYEn", "CurPerType"]


def yield_crossings(frame, market, actions):
    annual = frame.kind.eq("report") & frame.CurPerType.eq("FY") & frame.initial & frame.adjacent_next
    fy = frame.loc[annual & frame.NxFDivUnit.fillna(0).eq(frame.DivUnit.fillna(0))].assign(
        old_announced_dps=lambda f: f.DivAnn, new_announced_dps=lambda f: f.NxFDivAnn,
        reference_dps_doc=lambda f: f.DiscNo)
    same_year = frame.loc[
        ~annual & ~frame.CurPerType.eq("FY") & frame.stamp.dt.normalize().le(frame.fiscal_end)
        & frame.kind.isin(["report", "dividend", "earn"]) & dividends(frame, actions)
    ].assign(old_announced_dps=lambda f: f.old_dps, new_announced_dps=lambda f: f.FDivAnn,
             reference_dps_doc=lambda f: f.old_dps_doc)
    fields = KEYS + ["old_announced_dps", "new_announced_dps", "reference_dps_doc"]
    d = pd.concat([fy[fields], same_year[fields]], ignore_index=True)
    d = d.loc[d.old_announced_dps.gt(0) & d.new_announced_dps.gt(d.old_announced_dps)].copy()
    fields_by_case = ["entry", "code"]
    # An official table explicitly supplying the same DPS as a separate revision is one material.
    quote_groups = d.groupby(fields_by_case)[["old_announced_dps", "new_announced_dps"]].transform("nunique")
    d = d.loc[quote_groups.eq(1).all(axis=1)].sort_values("DiscNo").drop_duplicates(fields_by_case).copy()
    cols = pd.Series(np.arange(len(market.codes)), index=market.codes)
    d["market_column"] = d.code.map(cols)
    d = d.loc[d.market_column.notna()].copy()
    pos = market.dates.searchsorted(d.entry)
    previous_close = market.b["c"][pos - 1, d.market_column.to_numpy(dtype=int)]
    d["previous_close_at_decision"] = previous_close
    d["old_yield"] = d.old_announced_dps / previous_close
    d["new_yield"] = d.new_announced_dps / previous_close
    d["score"] = d.new_yield - d.old_yield
    keep = d.previous_close_at_decision.gt(0) & d.old_yield.lt(.03) & d.new_yield.ge(.03)
    return d.loc[keep].drop(columns="market_column")


def select(frame, actions, market):
    f = frame.loc[frame.on_last_stamp & frame.window_unverified.eq(0) & ~frame.contaminated].copy()
    annual = f.kind.eq("report") & f.initial & f.CurPerType.eq("FY") & f.adjacent_next
    forecast = f.old_op.where(f.old_op.gt(0))
    recovery = (f.NxFOP - f.OP) / forecast
    sales_growth = f.NxFSales / f.Sales.where(f.Sales.gt(0)) - 1
    ok = annual & f.OP.gt(0) & f.OP.le(.90 * forecast) & f.NxFOP.ge(forecast) & sales_growth.ge(.03)
    evidence = KEYS + ["old_op", "old_op_doc", "OP", "NxFOP", "Sales", "NxFSales"]
    return {
        "IDR26": yield_crossings(f, market, actions),
        "IDR27": f.loc[ok, evidence].assign(score=recovery[ok]),
    }
