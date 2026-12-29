"""Timed feasibility run using the local prior-close swing engine and archived signals."""

from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
import csv
import hashlib
import importlib
import json
import sys
import warnings

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
REPORTS = OUT.parent
ROOT = REPORTS.parent
TRADING = ROOT.parent / "japan-swing-trading"
ASTRA = REPORTS / "hour-2m-20261119-2213"
FIRST = REPORTS / "hour-2m-20261119"
LATEST = REPORTS / "hour-2m-20261120-0041"
ISSUER = REPORTS / "issuer-disclosure-20261120-1408"
sys.path[:0] = [str(p) for p in (ASTRA, FIRST, LATEST, TRADING / "src")]
import engine as intraday
from japan_swing.backtest import execution as swing
from japan_swing.backtest.engine import positive

YEN = 2_000_000


def create_close_pilot(overrides=()):
    """Extend the existing simulator in memory. Base repo and evidence remain read-only."""
    path = Path(swing.__file__)
    source = path.read_text(encoding="utf-8")
    # Core portfolio loop and validations stay in the existing simulator. The new
    # snippets supply the closing phase and account for fully collateralized shorts.
    changes = [
        (
            "stop_loss=None):",
            "stop_loss=None, paired=False):",
        ),
        (
            "return sum(p['shares'] * p['mark'] for p in positions.values())",
            "return sum(position_value(p) for p in positions.values())",
        ),
        (
            "    def claim_value():",
            """    def position_value(p):
        marked = p['shares'] * p['mark']
        return marked if p.get('direction', 1) == 1 else 2 * p['cost'] - marked

    def claim_value():""",
        ),
        (
            "        proceeds = qty * price * (1-fee)\n",
            """        proceeds = qty * price * (1-fee)
        if p.get('direction', 1) == -1:
            proceeds = 2 * cost - qty * price * (1+fee)
""",
        ),
        (
            "'holding_sessions':session-p['entry_session'], 'exit_reason':reason})",
            "'holding_sessions':session-p['entry_session']+1, 'exit_reason':reason,\n"
            "                       'direction':p.get('direction', 1)})",
        ),
        (
            """            p = positions.get(order.get('position_id')) if order['side']=='sell' else None
            if order['side']=='sell' and (p is None or p.get('restricted') or p['code'] != order['code']):
                reason = 'position_restricted_or_converted'
            elif not r""",
            """            if not r""",
        ),
        (
            """                price, reason = fill_price(order['side'],r[4],order['reference'],qty,order['liquidity_volume'])
                if not reason and order['side']=='buy' and price > order['limit_price']+1e-9:
                    reason = 'buy_limit_exceeded'
                if not reason and order['side']=='buy':""",
            """                direction = 1 if order['side']=='buy' else -1
                price, reason = fill_price('buy' if direction==1 else 'sell',r[4],order['reference'],qty,order['liquidity_volume'])
                if not reason and price > order['limit_price']+1e-9:
                    reason = 'reserved_notional_exceeded'
                if not reason:""",
        ),
        (
            """                        'mark':r[4], 'lot_basis':order['lot_basis']}
                    if stop_loss is not None:
                        positions[sequence]['stop_basis'] = price
                elif not reason:
                    sell(p,qty,price,when,order.get('exit_reason','ordinary_open'),session)""",
            """                        'mark':r[4], 'lot_basis':order['lot_basis'], 'direction':direction}
                    log['position_id'] = sequence""",
        ),
        (
            "        invested = exposure()\n",
            """        # Today's opening orders were funded before this close. Close proceeds
        # and slots can first be used in the next session's opening orders.
        for p in list(positions.values()):
            if p.get('restricted') or session+1-p['entry_session'] < cfg.hold_days:
                continue
            r = bars.get(p['code'])
            if not r or r[3] != p['episode'] or not positive(r[5]):
                counts['exit_no_observed_close'] += 1
                continue
            x = bars.execution(p['code'])
            prior = previous.get(p['code']) if previous else None
            if not prior or not positive(prior[5]):
                counts['exit_no_reference_close'] += 1
                continue
            ref = prior[5] * r[7]
            width = limit_width(ref)
            if cfg.price_limit_guard and x['high']==x['low']==r[5] and (
                    r[5] <= ref-width+1e-9 if p['direction']==1 else r[5] >= ref+width-1e-9):
                counts['exit_close_limit_proxy'] += 1
                continue
            lot, _ = book.lot(p['code'], when, str(previous.date), cfg.unknown_lot_policy)
            qty = lot*floor(p['shares']/lot) if lot else 0
            if qty:
                sell(p, qty, r[5], when, 'scheduled_close', session)
        invested = sum(p['shares'] * p['mark'] for p in positions.values())
""",
        ),
        (
            "        equity = cash+invested+claim_value()",
            "        equity = cash+exposure()+claim_value()",
        ),
        (
            """            budget = (research.budget(cash, positions) if research else equity)/cfg.max_positions
            held = {p['code'] for p in positions.values()}
            for rank,code,episode,volume in bars.signals:""",
            """            can_finish_in_period = number + cfg.hold_days < len(prepared.meta['days'])
            side_count = 2 if paired else 1
            side_slots = cfg.max_positions // side_count
            side_budget = min(equity,cfg.capital) / side_count
            budget = side_budget / side_slots
            held = {p['code'] for p in positions.values()}
            side_occupied = Counter(p['direction'] for p in positions.values())
            side_available = {side: max(0, side_budget-sum(
                p['cost'] for p in positions.values() if p['direction']==side)) for side in (1,-1)}
            for rank,code,episode,volume,direction in bars.signals if can_finish_in_period else ():
                if side_occupied[direction] >= side_slots:
                    continue""",
        ),
        (
            """                qty = lot*floor(min(budget/(limit*(1+fee)),available/(limit*(1+fee)),""",
            """                qty = lot*floor(min(budget/(limit*(1+fee)),
                    min(available,side_available[direction])/(limit*(1+fee)),""",
        ),
        (
            """                available -= reserved
                slots -= 1""",
            """                available -= reserved
                side_available[direction] -= reserved
                side_occupied[direction] += 1
                slots -= 1""",
        ),
        (
            "pending.append({'side':'buy','code':code,'episode':episode",
            "pending.append({'side':'buy' if direction==1 else 'short','code':code,'episode':episode",
        ),
        (
            "unrealized=sum(p['shares']*p['mark']-p['cost'] for p in positions.values())",
            "unrealized=sum(position_value(p)-p['cost'] for p in positions.values())",
        ),
    ]
    for original, replacement in changes:
        if source.count(original) != 1:
            raise ValueError(f"Swing engine source unexpected at {original[:75]}")
        source = source.replace(original, replacement)
    open_exit_start = source.index("        if next_day:\n            for p in positions.values():")
    entry_start = source.index("            available = cash\n", open_exit_start)
    source = source[:open_exit_start] + "        if next_day:\n" + source[entry_start:]
    for original, replacement in overrides:
        if source.count(original) != 1:
            raise ValueError(f"Swing engine source unexpected at {original[:75]}")
        source = source.replace(original, replacement)
    namespace = {"__name__": swing.__name__, "__package__": swing.__package__}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["simulate_execution"], hashlib.sha256(path.read_bytes()).hexdigest()


class BarDay:
    def __init__(self, market, t, signals):
        self.market = market
        self.session = t
        self.date = date.fromisoformat(str(market.dates[t]))
        self.signals = signals

    def get(self, code):
        m = self.market
        r = m.b[self.session, m.code_index[code]]
        if not r["ep"]:
            return None
        return (self.date,self.session,code,str(r["ep"]), float(r["o"]), float(r["c"]),
                float(r["v"]), float(r["f"]), "3" if r["r"] else None, bool(r["ok"]))

    def execution(self, code):
        x = self.market.x[self.session, self.market.code_index[code]]
        return dict(high=float(x["h"]),low=float(x["l"]),value=float(x["va"]),
                    average_volume=float(x["av"][0]),average_value=float(x["av"][1]),product=int(x["ids"][1]),
                    market=int(x["ids"][0]))


class PreparedPilot:
    def __init__(self, market, ranked):
        self.ranked = ranked
        self.market = market
        self.sessions = [market.sessions[0]-1, *market.sessions]
        self.meta = dict(days=[[str(market.dates[t]), t, len(market.codes)] for t in self.sessions],
                         rows=len(self.sessions)*len(market.codes))

    def days(self, strategy):
        for t in self.sessions:
            day = BarDay(self.market,t,self.ranked.get(t+1,()))
            yield day.date,day


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_saved_signals(id_):
    entries = read_json(ISSUER / "registry.json")["all_results"]
    row = next(x for x in entries if x["id"] == id_)
    path = (ISSUER / row["summary_file"]).with_name("signals.csv")
    table = pd.read_csv(path,dtype={"entry":str,"code":str})
    return {d:g.set_index("code").score for d,g in table.groupby("entry")}


def build_ranks(market):
    work = [
        ("A1", "価格型", "flow_shapes"),
        ("PY002", "外部統計・買い売り併用", "firm_exit_channels"),
        ("IDR01", "開示型", None),
        ("IDR26", "開示型", None),
        ("MC04", "価格型・過去の類似局面を照合", "micro_queue"),
    ]
    sectors = intraday.panels(market)
    days_seconds, days_start = {}, perf_counter()
    days = {t:intraday.Day(market,t,sectors) for t in market.sessions}
    days_seconds["shared_eligible_universe_s"] = perf_counter()-days_start
    for id_, kind, module in work:
        started = perf_counter()
        if module is None:
            saved = load_saved_signals(id_)
            get_score = lambda day: saved[day.entry].reindex(day.codes).to_numpy() if day.entry in saved else None
        elif id_ == "MC04":
            mod = importlib.import_module(module)
            model = mod.matching.Matched(market,mod.H[id_][-1])
            get_score = model.predict
        else:
            mod = importlib.import_module(module)
            if mod.__file__.startswith(str(LATEST)):
                mod.OUT = LATEST
                if hasattr(mod,"save"):
                    original_save = mod.save
                    mod.save = lambda path, data: original_save(OUT / "signal-inputs" / path.name, data)
            aux = mod.prepare(market) if hasattr(mod,"prepare") else None
            get_score = lambda day: mod.signals(day,aux)[id_]
        paired = id_ == "PY002"
        rank_map = {}
        for t, day in days.items():
            scores = get_score(day)
            if scores is None:
                continue
            ranked = []
            for direction in ((1,-1) if paired else (1,)):
                signed = scores*direction
                ix = np.flatnonzero(np.isfinite(signed) & (signed > 0))
                order = ix[np.lexsort((day.codes[ix], -day.liq[ix], -signed[ix]))]
                ranked.extend((r, str(day.codes[j]), str(market.b[t-1,day.ids[j]]["ep"]),
                               float(day.v[-1,j]),direction) for r,j in enumerate(order,1))
            if ranked:
                rank_map[t] = ranked
        days_seconds[id_] = perf_counter()-started
        print("signals",id_,len(rank_map),round(days_seconds[id_],3),flush=True)
        yield id_, kind, paired, rank_map, dict(days_seconds)


def topix_quotes():
    path = REPORTS / "topix-trade-comparison-20261120" / "topix-input.csv"
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return {x["date"]:(float(x["open"]), float(x["close"])) for x in csv.DictReader(stream)
                if x["date"][:4] in {"2022","2023"}}


def write_csv(path, rows):
    if rows:
        pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")


def summarize(id_, kind, hold, result, index):
    per_side = defaultdict(float)
    marks = defaultdict(float)
    year_end = {"2022":"2022-12-30","2023":"2023-12-29"}
    for tx in result["trades"]:
        opening = index[tx["entry_date"]][0]
        closing = index[tx["exit_date"]][1]
        tx["topix_pnl_yen"] = tx["direction"]*tx["cost"]*(closing/opening-1)
        tx["excess_pnl_yen"] = tx["pnl"]-tx["topix_pnl_yen"]
        per_side[tx["direction"]] += tx["pnl"]
        marks[tx["direction"]] += tx["topix_pnl_yen"]
    eoy_nav = {day["date"][:4]:day["equity"] for day in result["curve"] if day["date"] in year_end.values()}
    closed_benchmarks = {}
    for year, end in year_end.items():
        closed_benchmarks[year] = sum(tx["direction"]*tx["cost"]*(
            index[min(end,tx["exit_date"])][1]/index[tx["entry_date"]][0]-1)
            for tx in result["trades"] if tx["entry_date"] <= end)
    total = eoy_nav["2023"]-YEN
    annual22, annual23 = eoy_nav["2022"]-YEN, eoy_nav["2023"]-eoy_nav["2022"]
    entry_count = sum(x["state"]=="filled" for x in result["orders"])
    return dict(id=id_,kind=kind,hold=hold,entry_count=entry_count,
                trades=result["metrics"]["trade_count"],pnl22=annual22,pnl23=annual23,pnl=total,
                dd_pct=result["metrics"]["max_drawdown"]*100,
                topix22=closed_benchmarks["2022"],topix23=closed_benchmarks["2023"]-closed_benchmarks["2022"],
                topix=closed_benchmarks["2023"],excess22=annual22-closed_benchmarks["2022"],
                excess23=annual23-(closed_benchmarks["2023"]-closed_benchmarks["2022"]),
                excess=total-closed_benchmarks["2023"],
                realized_buy=per_side[1],realized_short=per_side[-1],topix_buy=marks[1],topix_short=marks[-1],
                excess_buy=per_side[1]-marks[1],excess_short=per_side[-1]-marks[-1],
                unresolved=len(result["open_positions"]),
                late_exits=sum(tx["holding_sessions"]>hold for tx in result["trades"]))


def main():
    started = perf_counter()
    intraday.OUT = OUT
    intraday.base.OUT = OUT
    market = intraday.base.Market()
    market.code_index = {str(code): i for i,code in enumerate(market.codes)}
    simulator, source_hash = create_close_pilot()
    index = topix_quotes()
    assert all(str(market.dates[t]) in index for t in market.sessions)
    assert len(index)==490
    market_seconds = perf_counter()-started
    print("market",round(market_seconds,3),flush=True)
    summaries = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        for id_,kind,paired,ranked,timings in build_ranks(market):
            prepared = PreparedPilot(market,ranked)
            for hold in (5,10):
                clock = perf_counter()
                config = swing.ExecutionConfig(hold_days=hold,capital=YEN,max_positions=10 if paired else 5,
                    fee_bps=0,slippage_bps=0,impact_bps_at_one_percent=0,min_prior_close=0,
                    min_daily_value=0,min_average_value=0,unknown_lot_policy="assume100")
                result,_ = simulator(prepared,config,strategy=id_,paired=paired)
                row = summarize(id_,kind,hold,result,index)
                row["account_seconds"] = perf_counter()-clock
                path = OUT / "pilot" / id_ / str(hold)
                path.mkdir(parents=True,exist_ok=True)
                write_csv(path/"trades.csv",result["trades"])
                write_csv(path/"orders.csv",result["orders"])
                daily_fields = ("date","equity","cash","invested","drawdown")
                write_csv(path/"daily.csv",[{k:d[k] for k in daily_fields}
                                          for d in result["curve"] if d["date"] in index])
                summaries.append(row)
                write_csv(OUT/"pilot-results.csv",summaries)
                print("account",id_,hold,row["trades"],round(row["account_seconds"],3),flush=True)
            intraday.save(OUT/"pilot-timing.json",dict(market_seconds=market_seconds, signals_seconds=timings,
                           swing_engine_source_hash=source_hash,total_seconds=perf_counter()-started))


if __name__=="__main__":
    main()
