"""Rebuild the refill queue and require agreement with its archived pre-open prefix."""

import importlib.util
from pathlib import Path
from math import floor, isfinite

import pandas as pd

import transfer_sources as source


def read_module(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RefillRanks:
    def __init__(self,buy,short):
        self.watches = {1:buy,-1:short}

    def get(self,t,default):
        return default

    def feed_hash(self,h):
        h.update(b"paper_refill_full_rank_with_post_selection_collisions")
        for d,days in self.watches.items():
            for t,queue in sorted(days.items()):
                h.update((str(d)+":"+str(t)+":"+",".join(row[1] for row in queue)).encode())

    def pre_open_queue(self,bars,available,budget,side_available,side_occupied,held,slots):
        chosen = {1:[],-1:[]}
        for direction,days in self.watches.items():
            left = slots[direction]-side_occupied[direction]
            cash = side_available[direction]
            for row in days.get(bars.session+1,()):
                if not left:
                    break
                code = row[1]
                if code in held:
                    continue
                ref = bars.get(code)
                if not ref or not ref[9]:
                    continue
                x = bars.execution(code)
                values = (ref[5],ref[6],x["value"],x["average_value"],x["average_volume"])
                if x["product"]!=11 or not all(v is not None and isfinite(v) and v>0 for v in values):
                    continue
                limit = ref[5]*1.03
                qty = 100*floor(min(budget[direction]/limit,cash/limit,available/limit,
                    min(ref[6],x["average_volume"])*.01,
                    min(x["value"],x["average_value"])*.01/limit)/100)
                if not qty:
                    continue
                chosen[direction].append(row)
                cash -= qty*limit
                available -= qty*limit
                left -= 1
        opposite = {r[1] for r in chosen[1]}&{r[1] for r in chosen[-1]}
        return [row for side in (1,-1) for row in chosen[side] if row[1] not in opposite]


def restore_queue(saved):
    workspace = source.OUT/"refill-input"
    workspace.mkdir(exist_ok=True)
    paper = source.ROOT/source.W_REFILL
    archive_prefix = source.W_REFILL.rsplit("/",1)[0]+"/inputs/"
    signal_path = paper.parent/"signals.py"
    model = read_module("transfer_refill_signals",signal_path)
    model.DER = workspace
    with model.db() as con:
        dates = [d for d in model.days(con) if d<="2023-12-29"]
        for name, date_field in (("annual.csv.gz","decision"),("valuation.csv.gz","day"),
                                 ("filings.csv.gz","publication"),("short-increases.csv.gz","publication")):
            f = saved.read(archive_prefix+"derived/"+name)
            f = f[f[date_field]<="2023-12-29"].copy()
            if name=="valuation.csv.gz":
                early = []
                for j in range(2,len(dates)):
                    when = dates[j]
                    if "2022-01-01"<=when<="2022-03-01" and when[:7]!=dates[j-1][:7] and dates[j-2]<f.day.min():
                        early.append(dates[j-2])
                if early:
                    con.register("early_valuation_dates",pd.DataFrame({"day":early}))
                    original = con.execute("""SELECT cast(Date AS VARCHAR) AS day, Code, MktCap
                        FROM valuation JOIN early_valuation_dates ON Date=cast(day AS DATE)""").df()
                    assert set(original.day.astype(str))==set(early),early
                    f = pd.concat([f,original],ignore_index=True)
            f.to_csv(workspace/name,index=False)
        factors = model.feature_tables(dates)
        decisions = {}
        for d in saved.previous_date.values():
            decisions.setdefault(int(d[:4]),[]).append(d)
        queue = []
        if set(saved.trade_session)-set(dates):
            raise ValueError("過去の取引日を再現できない")
        for year,ds in decisions.items():
            ds.sort()
            # The last trading date is used as an entry, never as a decision.
            queue.extend(model.select_year(con,dates,year,ds,factors,rank_limit=None))
    frame = pd.DataFrame(queue,columns=model.WATCH)
    frame = frame[frame.strategy.isin(("H206","R076"))]
    old = saved.read(archive_prefix+"explore/watch.csv.gz")
    old = old[old.strategy.isin(("H206","R076"))]
    keys = ["day","decision","strategy","rank","code"]
    original = set(old[keys].itertuples(index=False,name=None))
    regenerated = set(frame.loc[frame["rank"]<=10,keys].itertuples(index=False,name=None))
    diffs = original^regenerated
    if diffs:
        d = sorted(diffs)[0]
        raise ValueError(f"凍結済み2022〜2023年の上位10順位が不一致 {len(diffs)}行。初回 {d[0]} {d[2]} {d[-1]}。"
                         "当時の全順位または入力版の照合が必要")
    b = saved.ranks(frame.loc[frame.strategy=="H206"],1)
    s = saved.ranks(frame.loc[frame.strategy=="R076"],-1)
    return RefillRanks(b,s),str(signal_path)+" + workplace.zipの凍結入力"
