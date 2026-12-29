"""Shared point-in-time inputs and daily theoretical fills."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT))
from probe import DATA, MARKETS, calendar, db, panel

FIRST = "2020-12-01"
LAST = "2026-11-20"
STAGES = {"setup": ("2022-01-01", "2023-12-31"),
          "2024-25": ("2024-01-01", "2025-12-31"),
          "2026": ("2026-01-01", LAST)}
ASSETS = ["opening", "close", "high", "value", "volume", "factor", "rights", "cap", "sector"]
SIDES = {1: "long", -1: "short"}
ROUND_TRIP_BP = 0.


def save(name, value):
    temp = OUT / (name + ".new")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUT / name)


def write_rows(name, frame):
    temp = OUT / (name + ".new")
    db.from_df(frame).write_parquet(str(temp), compression="zstd")
    temp.replace(OUT / name)


def cash_close(day):
    return "15:00:00" if day < "2024-11-05" else "15:30:00"


class Market:
    def __init__(self):
        self.dates, self.codes, self.topix_o, self.topix_c, arrays = self.prepare()
        self.days = {d: i for i, d in enumerate(self.dates)}
        self.ids = {c: j for j, c in enumerate(self.codes)}
        self.data_end = self.days[LAST]
        for name, values in arrays.items():
            values.flags.writeable = False
            setattr(self, name, values)
        ok = (self.close > 0) & (self.volume > 0) & (self.factor > 0) & (self.rights != 3)
        self.run = np.zeros(self.close.shape, dtype=np.int16)
        self.run[0] = ok[0]
        for t in range(1, len(self.close)):
            self.run[t] = np.where(ok[t], self.run[t - 1] + 1, 0)
        # Same adjustment direction as Market.outcome in simple-daily-hypotheses.
        self.scale = np.cumprod(np.where((self.factor > 0) & (self.rights != 3), self.factor, 1.), axis=0, dtype=np.float64)
        self.ret = np.full(self.close.shape, np.nan, dtype=np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.ret[1:] = np.where(self.run[1:] >= 2, self.close[1:] / self.close[:-1] / self.factor[1:] - 1, np.nan)
        self.topix_ret = np.r_[np.nan, self.topix_c[1:] / self.topix_c[:-1] - 1]

    @staticmethod
    def prepare():
        arrays = {}
        history = calendar(FIRST, LAST)
        # Published JPX cash calendar extends labels only, through 2026-12-30.
        extension = pd.bdate_range("2026-11-23", "2026-12-30").strftime("%Y-%m-%d")
        days = np.array(history + [d for d in extension if d != "2026-11-23"])
        months = pd.date_range(FIRST, LAST, freq="MS").date
        db.register("new_px", panel("prices", months).filter(f"Date BETWEEN '{FIRST}' AND '{LAST}'")
                    .project("Code,Date,O,C,H,Va,Vo,AdjFactor,ExRT"))
        db.register("new_master", panel("master", months).filter(f"Date BETWEEN '{FIRST}' AND '{LAST}'")
                    .project("Code,Date,Mkt,ProdCat,S33"))
        db.register("new_value", panel("valuation", months).filter(f"Date BETWEEN '{FIRST}' AND '{LAST}'")
                    .project("Code,Date,MktCap"))
        prices = db.sql("""
            SELECT Code, Date::VARCHAR AS day, O, C, H, Va, Vo, AdjFactor,
              coalesce(try_cast(ExRT AS UTINYINT),0) AS ExRT FROM new_px
        """).df()
        assert not prices.duplicated(["Code", "day"]).any()
        codes = np.sort(prices.Code.unique()).astype(str)
        shape = (len(history), len(codes))
        indices = {c: j for j, c in enumerate(codes)}
        i = days.searchsorted(prices.day.to_numpy())
        j = prices.Code.map(indices).to_numpy()
        assert (days[i] == prices.day.to_numpy()).all()
        fields = dict(zip(ASSETS[:7], ("O", "C", "H", "Va", "Vo", "AdjFactor", "ExRT")))
        for name, col in fields.items():
            dtype = np.uint8 if col == "ExRT" else np.float32
            a = np.full(shape, 0 if col == "ExRT" else np.nan, dtype=dtype)
            a[i, j] = prices[col].to_numpy()
            arrays[name] = a
        del prices
        members = db.sql(f"""
            SELECT m.Date::VARCHAR AS day, m.Code, coalesce(try_cast(S33 AS SMALLINT), 9999) AS sector, MktCap
            FROM new_master m LEFT JOIN new_value v USING(Code,Date)
            WHERE Mkt IN {MARKETS} AND ProdCat='011'
        """).df()
        members = members[members.Code.isin(indices)]
        assert not members.duplicated(["Code", "day"]).any()
        i = days.searchsorted(members.day.to_numpy())
        j = members.Code.map(indices).to_numpy()
        assert (days[i] == members.day.to_numpy()).all()
        for col, dtype, fill in [("cap", np.float32, np.nan), ("sector", np.int16, 0)]:
            a = np.full(shape, fill, dtype=dtype)
            a[i, j] = members["MktCap" if col == "cap" else col].to_numpy()
            arrays[col] = a
        ix = panel("indices", months).filter(f"Code='0000' AND Date BETWEEN '{FIRST}' AND '{LAST}'").order("Date").df()
        assert ix.Date.dt.strftime("%Y-%m-%d").tolist() == history
        save("input-audit.json", {"raw_price_days": len(history), "codes": len(codes), "first": FIRST, "last": LAST,
                                  "exchange_calendar_only": days[len(history):].tolist()})
        return days, codes, ix.O.to_numpy(), ix.C.to_numpy(), arrays

    def stages(self, args):
        for name in args or STAGES:
            first, last = STAGES[name]
            yield name, int(self.dates.searchsorted(first)), int(self.dates.searchsorted(last, side="right")) - 1

    def close_return(self, t, lag, ids):
        if t < lag:
            return np.full(np.shape(ids), np.nan)
        a = t - lag
        with np.errstate(invalid="ignore", divide="ignore"):
            r = self.close[t, ids] / self.close[a, ids] * (self.scale[a, ids] / self.scale[t, ids]) - 1
        return np.where(self.run[t, ids] >= lag + 1, r, np.nan)

    def lag_features(self, t):
        """Return features known on the previous day's close."""
        a = t - 1
        returns = self.ret[t-60:t]
        market = self.topix_ret[t-60:t]
        centered = market - market.mean()
        with np.errstate(invalid="ignore", divide="ignore"):
            beta = centered @ returns / (centered @ centered)
            cash = np.sum(self.value[t-20:t], axis=0, dtype=np.float64)
            trend = np.log1p(self.close_return(a, 60, np.arange(len(self.codes))))
        return self.cap[a], cash, trend, beta, self.sector[a]

    def fills(self, stage, arm, t, entry, exit_day, ids, side, last, exit_at_open=False, **detail):
        ids = np.asarray(ids, dtype=int)
        n = len(ids)
        gross = np.full(n, np.nan)
        o = np.full(n, np.nan)
        x = np.full(n, np.nan)
        raw_missing = np.zeros(n, dtype=np.uint8)
        if entry <= self.data_end:
            raw_o = self.opening[entry, ids]
            o = np.where((raw_o > 0) & (self.volume[entry, ids] > 0), raw_o, np.nan)
            raw_missing[~np.isfinite(o)] |= 1
        if exit_day <= self.data_end and exit_day <= last:
            price = self.opening if exit_at_open else self.close
            raw_x = price[exit_day, ids]
            x = np.where((raw_x > 0) & (self.volume[exit_day, ids] > 0), raw_x, np.nan)
            raw_missing[~np.isfinite(x)] |= 2
        if exit_day > last or entry > self.data_end or exit_day > self.data_end:
            status = np.repeat("cutoff", n)
        else:
            continuity = (self.run[exit_day, ids] >= exit_day - entry + 1)
            adjustment = self.scale[entry, ids] / self.scale[exit_day, ids]
            status = np.select([raw_missing == 3, raw_missing == 1, raw_missing == 2, ~continuity],
                               ["both_prices", "entry_price", "exit_price", "path"], default="ok")
            with np.errstate(invalid="ignore", divide="ignore"):
                gross = np.where(status == "ok", side * (x / o * adjustment - 1) * 10000, np.nan)
        tx = np.nan
        if exit_day <= last and exit_day <= self.data_end:
            tx = (self.topix_o if exit_at_open else self.topix_c)[exit_day]
            tx = side * (tx / self.topix_o[entry] - 1) * 10000
        return pd.DataFrame({"period": stage, "arm": arm, "signal": self.dates[t], "entry": self.dates[entry],
                             "exit": self.dates[exit_day], "exit_type": "open" if exit_at_open else "close",
                             "code": self.codes[ids], "side": SIDES[side], "o": o, "x": x,
                             "status": status, "missing_entry": (raw_missing & 1) > 0,
                             "missing_exit": (raw_missing & 2) > 0,
                             "gross_bp": gross, "topix_bp": tx,
                             "net_bp": gross - ROUND_TRIP_BP, **detail}, index=np.arange(n))


def results(frame):
    detail = []
    for (stage, arm, side), all_rows in frame.groupby(["period", "arm", "side"], sort=False):
        trade = all_rows[all_rows.status == "ok"]
        daily = trade.groupby("signal").gross_bp.mean()
        detail.append(dict(period=stage, arm=arm, side=side, orders=len(all_rows),
                           signal_days=int(all_rows.signal.nunique()), trades=len(trade), priced_days=len(daily),
                           issuers=int(trade.code.nunique()), missing_entry=int(all_rows.missing_entry.sum()),
                           missing_exit=int(all_rows.missing_exit.sum()), excluded_path=int((all_rows.status == "path").sum()),
                           cutoff=int((all_rows.status == "cutoff").sum()), mean_bp=mean(daily),
                           trade_bp=mean(trade.gross_bp), trade_median_bp=median(trade.gross_bp)))
    return detail


def mean(values):
    if isinstance(values, pd.Series):
        values = values.dropna()
    return round(float(np.mean(values)), 6) if len(values) else None


def median(values):
    return round(float(np.median(values)), 6) if len(values) else None


def daily_arms(frame, value="gross_bp"):
    d = (frame[frame.status == "ok"].groupby(["period", "arm", "signal", "side"])[value]
         .mean().unstack("side").reindex(columns=["long", "short"]))
    d["pair"] = (d.long + d.short) / 2
    return d


def week_ci(daily):
    if len(daily) < 2:
        return None
    weekly = daily.groupby(pd.to_datetime(daily.index).to_period("W")).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(1123)
    resamples = weekly[rng.integers(len(weekly), size=(1999, len(weekly)))].sum(axis=1)
    return [round(float(q), 6) for q in np.quantile(resamples[:, 0] / resamples[:, 1], [.025, .975])]


def comparisons(daily, pairings, confidence=False):
    output = []
    for stage in daily.index.unique(0):
        sub = daily.loc[stage]
        for left, right in pairings:
            if left not in sub.index or right not in sub.index:
                continue
            for side in ["long", "short", "pair"]:
                d = (sub.loc[left, side] - sub.loc[right, side]).dropna()
                item = dict(period=stage, left=left, right=right, side=side, days=len(d), delta_bp=mean(d))
                if confidence:
                    item["week_ci95_bp"] = week_ci(d)
                output.append(item)
    return output


def daily_summary(d):
    return [dict(period=p, arm=a, pair_days=int(g.pair.count()), pair_bp=mean(g.pair))
            for (p, a), g in d.groupby(level=[0, 1], sort=False)]


class Earnings:
    def __init__(self, m):
        self.m = m
        self.state = {}
        self.changed = defaultdict(list)
        self.by_plan = defaultdict(set)
        self.docs_by_day = defaultdict(list)
        self.docs_public_date = defaultdict(set)
        self.docs_pre0830 = defaultdict(set)
        self.actual_by_key = defaultdict(list)
        self.load()

    def load(self):
        months = pd.date_range(FIRST, LAST, freq="MS").date
        db.register("new_sch", panel("earnings_dates", months).project("Code,FQName,FYE,PubDate,SchDate"))
        schedule = db.sql("""
            SELECT Code,FQName,FYE,PubDate::VARCHAR AS pub,
                  CASE WHEN COUNT(DISTINCT coalesce(SchDate::VARCHAR, ''))=1 THEN min(SchDate)::VARCHAR END AS sch,
                  COUNT(DISTINCT coalesce(SchDate::VARCHAR, ''))>1 AS ambiguous
            FROM new_sch WHERE FQName IN ('1Q','2Q','3Q','FY') AND PubDate IS NOT NULL
            GROUP BY Code,FQName,FYE,PubDate ORDER BY PubDate
        """).df()
        self.schedule_conflicts = int(schedule.ambiguous.sum())
        self.schedule = defaultdict(list)
        for code, fq, fye, pub, plan, _ in schedule.itertuples(index=False, name=None):
            if code in self.m.ids:
                key = (self.m.ids[code], fq, fye)
                available = int(self.m.dates.searchsorted(pub, side="right"))
                self.schedule[available].append((key, pub, plan))
                self.changed[key].append((available, pub, plan))
        db.register("new_docs", panel("financials", months).project("Code,DiscDate,DiscTime,DiscNo,DocType,CurFYSt,CurFYEn,CurPerType,CurPerEn"))
        self.all_reports = db.sql("""
            SELECT DISTINCT Code,DiscDate::VARCHAR AS day,DiscTime::VARCHAR AS clock
            FROM new_docs WHERE DocType LIKE '%FinancialStatements%' AND DiscDate IS NOT NULL
        """).df()
        for code, day, clock in self.all_reports.itertuples(index=False, name=None):
            if code not in self.m.ids:
                continue
            j = self.m.ids[code]
            self.docs_public_date[day].add(j)
            if clock and clock <= "08:30:00":
                self.docs_pre0830[day].add(j)
            t = self.m.days.get(day)
            if t is not None and clock and clock <= cash_close(day):
                self.docs_by_day[t].append(j)
            else:
                self.docs_by_day[int(self.m.dates.searchsorted(day, side="right"))].append(j)
        self.first_reports = db.sql("""
            SELECT Code,DiscDate::VARCHAR AS day,DiscTime::VARCHAR AS clock,CurPerType AS fq,
              strftime(CurFYEn,'%m%d') AS fye, CurPerEn::VARCHAR AS period_end, DiscNo AS doc,
              COUNT(*) OVER(PARTITION BY Code,CurFYSt,CurFYEn,CurPerType,CurPerEn,DiscDate,DiscTime)>1 AS ambiguous
            FROM new_docs
            WHERE regexp_matches(DocType,'^[1234F][QY]FinancialStatements_Consolidated')
              AND CurPerType IN ('FY','1Q','2Q','3Q') AND CurPerEn IS NOT NULL AND DiscDate IS NOT NULL
            QUALIFY row_number() OVER(PARTITION BY Code,CurFYSt,CurFYEn,CurPerType,CurPerEn
                              ORDER BY DiscDate,DiscTime NULLS FIRST,DiscNo)=1
            ORDER BY DiscDate
        """).df()
        for code, day, clock, fq, fye, per, doc, ambiguous in self.first_reports.itertuples(index=False, name=None):
            if code in self.m.ids:
                self.actual_by_key[(self.m.ids[code], fq, fye)].append((day, clock, per, doc, ambiguous))

    def reset(self):
        self.state.clear()
        self.by_plan.clear()
        self.next_t = 0

    def through(self, t):
        for idx in range(self.next_t, t + 1):
            for key, pub, plan in self.schedule[idx]:
                _, old = self.state.get(key, (None, None))
                if old is not None:
                    self.by_plan[old].discard(key)
                self.state[key] = (pub, plan)
                if plan is not None:
                    self.by_plan[plan].add(key)
        self.next_t = t + 1

    def blocked(self, t):
        self.through(t)
        have_news = set(self.docs_by_day[t-1]) | set(self.docs_by_day[t])
        for day in self.m.dates[t-1:t+2]:
            have_news.update(key[0] for key in self.by_plan[day])
        return np.fromiter(have_news, dtype=int)

    def nonreport_by_next_morning(self, t):
        """Find known reporters around the reaction day before the next open."""
        self.through(t+1)
        m = self.m
        have_news = set(self.docs_by_day[t-1]) | set(self.docs_by_day[t])
        start, end, entry = m.dates[t-1:t+2]
        for date in pd.date_range(start, end).strftime("%Y-%m-%d"):
            have_news.update(self.docs_public_date[date])
        have_news.update(self.docs_pre0830[entry])
        for day in m.dates[t-1:t+2]:
            have_news.update(key[0] for key in self.by_plan[day])
        return np.fromiter(have_news, dtype=int)


def tails(score, ids, signed=False):
    if len(ids) < 10:
        return {1: np.array([], dtype=int), -1: np.array([], dtype=int)}
    count = len(ids) // 10
    order = ids[np.lexsort((ids, score[ids]))]
    low, high = order[:count], order[-count:][::-1]
    if signed:
        low, high = low[score[low] < 0], high[score[high] > 0]
    return {1: low, -1: high}
