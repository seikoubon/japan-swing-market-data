"""Use the trial's swing engine with fixed or archived directional weights."""

from collections import defaultdict
from pathlib import Path
import hashlib
import math
import sys

import numpy as np

PREVIOUS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PREVIOUS))
import pilot

CAPITAL = pilot.YEN
YEARS = ("2022", "2023")


def simulator():
    return pilot.create_close_pilot((
        (
            "    sequence = 0\n",
            "    sequence = 0\n    realized_side = Counter()\n",
        ),
        (
            "        cash += proceeds\n        trades.append",
            "        cash += proceeds\n        realized_side[p.get('direction', 1)] += proceeds-cost\n        trades.append",
        ),
        (
            "        previous = bars\n",
            """        for side, label in ((1,'buy'),(-1,'short')):
            curve[-1][label+'_pnl_to_date'] = realized_side[side] + sum(
                position_value(p)-p['cost'] for p in positions.values() if p['direction']==side)
        previous = bars
""",
        ),
        (
            """            side_count = 2 if paired else 1
            side_slots = cfg.max_positions // side_count
            side_budget = min(equity,cfg.capital) / side_count
            budget = side_budget / side_slots""",
            """            half = prepared.buy_weight.get(next_day, prepared.default_buy_weight)
            side_slots = prepared.side_slots
            side_budget = {1: max(0., min(equity,cfg.capital))*half,
                           -1: max(0., min(equity,cfg.capital))*(1-half)}
            budget = {d: side_budget[d]/max(1, side_slots[d]) for d in (1,-1)}""",
        ),
        (
            """            side_available = {side: max(0, side_budget-sum(""",
            """            side_available = {side: max(0, side_budget[side]-sum(""",
        ),
        (
            "if side_occupied[direction] >= side_slots:",
            "if side_occupied[direction] >= side_slots[direction]:",
        ),
        (
            "min(budget/(limit*(1+fee)),",
            "min(budget[direction]/(limit*(1+fee)),",
        ),
        (
            "            for rank,code,episode,volume,direction in bars.signals if can_finish_in_period else ():",
            """            candidates = prepared.candidates(bars,available,budget,side_available,side_occupied,held) if can_finish_in_period else ()
            for rank,code,episode,volume,direction in candidates:""",
        ),
        (
            "raise ValueError('Cash/position invariant violated')",
            "raise ValueError(f'資金・保有枠の制約を満たせない {when} 現金={cash:.2f}円 枠={occupied}/{cfg.max_positions}')",
        ),
    ))


class AccountInput(pilot.PreparedPilot):
    def __init__(self, market, ranked, slots, default_buy_weight, buy_weight=None):
        super().__init__(market, ranked)
        self.side_slots = dict(zip((1,-1), slots))
        self.default_buy_weight = default_buy_weight
        self.buy_weight = buy_weight or {}

    def candidates(self,bars,available,budget,side_available,side_occupied,held):
        provider = getattr(self.ranked,"pre_open_queue",None)
        if provider is None:
            return bars.signals
        return provider(bars,available,budget,side_available,side_occupied,held,self.side_slots)


class Topix:
    def __init__(self, market):
        self.quotes = pilot.topix_quotes()
        dates = [str(market.dates[t]) for t in market.sessions]
        assert len(self.quotes) == len(dates) == 490
        self.day = {date:i for i,date in enumerate(dates)}
        opening, closing = np.array([self.quotes[date] for date in dates]).T
        self.holding_return = closing[None,:]/opening[:,None]-1
        self.last = {year:max(i for day,i in self.day.items() if day.startswith(year)) for year in YEARS}
        self.end_date = {year:dates[i] for year,i in self.last.items()}

    def calc(self, entry, end, notional, direction):
        return float(notional*direction*self.holding_return[entry,end])


def signature(ranked, slots, default_weight, weights):
    h = hashlib.sha256(repr((slots, default_weight, tuple(sorted((weights or {}).items())))).encode())
    # Price and liquidity inputs are common. Code + order + side plus actual signal day
    # fully identify the candidate queue passed to this engine.
    if hasattr(ranked,"feed_hash"):
        ranked.feed_hash(h)
    else:
        for t, entries in sorted(ranked.items()):
            if not entries:
                continue
            h.update(str(t).encode())
            for item in entries:
                h.update((item[1] + ("+" if item[4] == 1 else "-")).encode())
    return h.hexdigest()


def run_hold(simulate, market, index, ranked, slots, default_weight, weights, hold):
    data = AccountInput(market,ranked,slots,default_weight,weights)
    config = pilot.swing.ExecutionConfig(hold_days=hold,capital=CAPITAL,max_positions=sum(slots),
        fee_bps=0,slippage_bps=0,impact_bps_at_one_percent=0,min_prior_close=0,
        min_daily_value=0,min_average_value=0,unknown_lot_policy="assume100")
    result,_ = simulate(data,config,paired=bool(slots[0] and slots[1]))
    return summarize(index, result, hold), result


def summarize(index, result, hold):
    closed = result["trades"]
    open_positions = result["open_positions"]
    totals = defaultdict(float)
    trade_counts = defaultdict(set)
    for trade in closed + open_positions:
        side = trade["direction"]
        start = index.day[trade["entry_date"]]
        end = index.day[trade["exit_date"]] if "exit_date" in trade else index.last["2023"]
        for year,last in index.last.items():
            if start <= last:
                totals[side,year] += index.calc(start,min(last,end),trade["cost"],side)
        if "exit_date" in trade:
            trade["topix_pnl_yen"] = index.calc(start,end,trade["cost"],side)
            trade["excess_pnl_yen"] = trade["pnl"]-trade["topix_pnl_yen"]
            trade_counts[trade["exit_date"][:4]].add(trade["position_id"])

    eoy = {year:next(d for d in result["curve"] if d["date"]==date) for year,date in index.end_date.items()}
    row = {}
    for side,label in ((1,"buy"),(-1,"short")):
        prior_pnl, prior_benchmark = 0, 0
        for year in YEARS:
            pnl = eoy[year][label+"_pnl_to_date"]
            benchmark = totals[side,year]
            row[f"{label}_{year}_pnl"] = pnl-prior_pnl
            row[f"{label}_{year}_topix"] = benchmark-prior_benchmark
            row[f"{label}_{year}_excess"] = (pnl-prior_pnl)-(benchmark-prior_benchmark)
            prior_pnl,prior_benchmark = pnl,benchmark
        row[f"{label}_total_pnl"] = prior_pnl
        row[f"{label}_total_topix"] = prior_benchmark
        row[f"{label}_total_excess"] = prior_pnl-prior_benchmark
    for span in (*YEARS, "total"):
        for key in ("pnl","topix","excess"):
            row[f"{span}_{key}"] = row[f"buy_{span}_{key}"]+row[f"short_{span}_{key}"]
    for year in YEARS:
        row[f"{year}_trades"] = len(trade_counts[year])
    assert math.isclose(row["total_pnl"], eoy["2023"]["equity"]-CAPITAL, abs_tol=1e-5)
    row.update(max_dd_pct=result["metrics"]["max_drawdown"]*100,
               trades=result["metrics"]["trade_count"],
               entry_count=sum(x["state"]=="filled" for x in result["orders"]),
               late_exits=sum(tx["holding_sessions"]>hold for tx in closed),
               unresolved=len(open_positions),
               attained_days=len({r["execution_date"] for r in result["orders"] if r["state"]=="filled"}))
    return row
