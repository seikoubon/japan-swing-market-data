"""Restore pre-open rankings with the frozen input and original score code."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter
import hashlib
import importlib
import inspect
import sys
import traceback

import numpy as np
import pandas as pd

import account
import transfer_sources as source

PILOT = account.pilot
ASTRA, FIRST, LATEST = PILOT.ASTRA, PILOT.FIRST, PILOT.LATEST
LEGACY_DIRS = [source.REPORTS/name for name in source.HOURS]


class RankBook:
    """Keep queues as signed stock indexes until the engine requests one day."""

    def __init__(self, market):
        self.market = market
        self.days = {}

    def get(self, t, default):
        seq = self.days.get(t)
        if seq is None:
            return default
        return self.iter_entries(seq,self.market.codes,self.market.b[t-1])

    @staticmethod
    def iter_entries(seq,codes,bars):
        rank = {1:0,-1:0}
        for val in seq.tolist():
            side = 1 if val>0 else -1
            j = abs(val)-1
            rank[side] += 1
            yield (rank[side],str(codes[j]),str(bars[j]["ep"]),float(bars[j]["v"]),side)

    def feed_hash(self,h,only_buy=False):
        for t,entries in sorted(self.days.items()):
            if only_buy:
                entries = entries[entries>0]
            if entries.size:
                h.update(str(t).encode())
                codes = self.market.codes
                h.update("".join(str(codes[abs(j)-1])+("+" if j>0 else "-")
                                 for j in entries.tolist()).encode())

    def verify(self, old_orders):
        if old_orders.empty:
            return 0
        matches = 0
        sessions = {str(self.market.dates[t]):t for t in self.market.sessions}
        for day, frame in old_orders.groupby("day",sort=False):
            entries = self.days.get(sessions[day], np.empty(0,dtype=np.int16))
            comparisons = frame.groupby("side") if "side" in frame else [("buy",frame)]
            for side, group in comparisons:
                direction = 1 if side=="buy" else -1
                avail = entries[entries*direction>0]
                ranks = group["rank"].to_numpy(dtype=int)
                if np.any(ranks<1) or np.any(ranks>len(avail)):
                    raise ValueError(f"凍結時の注文順位が復元した候補にない {day} {side}")
                if np.any(self.market.codes[np.abs(avail[ranks-1])-1]!=group.code.to_numpy()):
                    raise ValueError(f"凍結時の注文順位と復元した候補が不一致 {day} {side}")
                matches += len(group)
        return matches


class BuyRanks:
    def __init__(self,book):
        self.book = book

    def get(self,t,default):
        seq = self.book.days.get(t)
        if seq is None:
            return default
        return self.book.iter_entries(seq[seq>0],self.book.market.codes,self.book.market.b[t-1])

    def feed_hash(self,h):
        self.book.feed_hash(h,only_buy=True)


def rank_day(day,scores,both):
    scores = np.asarray(scores)
    if scores.shape != day.ids.shape:
        raise ValueError("元ルールの得点と対象銘柄のサイズが異なる")
    seq = []
    for direction in ((1,-1) if both else (1,)):
        signed = scores*direction
        z = np.flatnonzero(np.isfinite(signed)&(signed>0))
        order = z[np.lexsort((day.codes[z],-day.liq[z],-signed[z]))]
        seq.append((day.ids[order]+1)*direction)
    return np.concatenate(seq).astype(np.int16)


def issuer(runner):
    plans = {p["id"]:p for f in source.ISSUER.glob("plans-*.json") for p in source.json_data(f)}
    market = runner.market
    sectors = PILOT.intraday.panels(market)
    for id_,path in source.issuer_files().items():
        row = runner.ids[id_]
        if not runner.pending(row):
            continue
        timer = perf_counter()
        try:
            p = path.with_name("signals.csv")
            f = pd.read_csv(p,dtype={"entry":str,"code":str,"stamp":str})
            book = RankBook(market)
            price_rank = bool(plans[id_].get("rank_in_yen",id_=="IDR06"))
            for d,records in f.groupby("entry",sort=False):
                t = runner.saved.trade_session[d]
                assert (pd.to_datetime(records.stamp)<pd.Timestamp(d+" 08:30")).all()
                assert records.code.is_unique
                day = PILOT.intraday.Day(market,t,sectors)
                score = records.set_index("code").score.reindex(day.codes).to_numpy()
                seq = rank_day(day,score/day.c[-1] if price_rank else score,False)
                if seq.size:
                    book.days[t] = seq
            book.verify(runner.saved.read(path.with_name("orders.csv.gz")))
        except Exception as exc:
            runner.error(row,f"{type(exc).__name__}: {exc}")
            continue
        runner.timings["saved_ranks"] += perf_counter()-timer
        runner.execute(row,book,p)


def configure_study(directory):
    candidates = [directory,ASTRA,FIRST]
    for name,mod in list(sys.modules.items()):
        location = getattr(mod,"__file__",None)
        if location and name!="engine" and any(Path(location).is_relative_to(study) for study in LEGACY_DIRS):
            sys.modules.pop(name,None)
    for p in reversed(list(dict.fromkeys(candidates))):
        value = str(p)
        sys.path[:] = [q for q in sys.path if q!=value]
        sys.path.insert(0,value)
    base = PILOT.intraday
    base.OUT = directory
    base.save = lambda path,obj: base.base.save(source.OUT/"prepared-source"/directory.name/Path(path).name,obj)
    if directory==FIRST:
        old_engine = importlib.import_module("engine_five_slots")
        old_engine.OUT,old_engine.save = base.OUT,base.save


def run_batch(runner,name,cases,model,days,path):
    started = perf_counter()
    try:
        aux = model.prepare(runner.market) if hasattr(model,"prepare") else None
        books = {row["original_id"]:RankBook(runner.market) for row in cases}
        for t,day in days.items():
            scores = model.signals(day,aux)
            for id_,book in books.items():
                seq = rank_day(day,scores[id_],True)
                if seq.size:
                    book.days[t] = seq
    except Exception as exc:
        print("SIGNAL_ERROR",name,traceback.format_exc(limit=5),flush=True)
        for row in cases:
            runner.error(row,f"{name} {type(exc).__name__}: {exc}")
        return
    finally:
        runner.timings["recompute_ranks"] += perf_counter()-started
    for row in cases:
        timer = perf_counter()
        book = books[row["original_id"]]
        orders,meta = runner.saved.origin_orders(row)
        try:
            book.verify(runner.saved.read(orders))
        except Exception as exc:
            runner.error(row,f"{name} {type(exc).__name__}: {exc}")
            continue
        runner.timings["reconcile_frozen_ranks"] += perf_counter()-timer
        slots = int(meta["buy_slots"]),int(meta["short_slots"])
        runner.execute(row,book if slots[1] else BuyRanks(book),path,slots=slots)
    print("BATCH",name,len(cases),round(perf_counter()-started,3),flush=True)


def home(runner):
    market = runner.market
    timer = perf_counter()
    sectors = PILOT.intraday.panels(market)
    days = {t:PILOT.intraday.Day(market,t,sectors) for t in market.sessions}
    runner.timings["shared_features"] += perf_counter()-timer
    for directory in (LATEST,source.REPORTS/"hour-2m-20261119-2318",ASTRA,FIRST):
        options = defaultdict(list)
        for row in runner.ids.values():
            if not row["source_group"].endswith("・"+directory.name) or not runner.pending(row):
                continue
            _,meta = runner.saved.origin_orders(row)
            options[meta["batch"]].append(row)
        if not options:
            continue
        configure_study(directory)
        identified = {hashlib.sha256(p.read_bytes()).hexdigest():p for p in directory.glob("*.py")}
        tasks = defaultdict(dict)
        for batch,cases in options.items():
            frozen = source.json_data(directory/batch/"freeze.json")
            path = identified.get(frozen["code"])
            if path is None:
                for row in cases:
                    runner.error(row,f"{batch} 凍結時のコードが見つからない SHA-256 {frozen['code']}")
            else:
                tasks[path][batch] = cases
        for path,batches in tasks.items():
            try:
                model = importlib.import_module(path.stem)
                assert Path(model.__file__).resolve()==path.resolve(), (model.__file__,path)
                if hasattr(model,"signals"):
                    assert len(batches)==1
                    batch,cases = next(iter(batches.items()))
                    run_batch(runner,batch,cases,model,days,path)
                else:
                    def capture(m,tag,generated):
                        if tag in batches:
                            cases = batches[tag]
                            run_batch(runner,tag,cases,generated,days,path)
                            batches.pop(tag)
                    model.evaluate = capture
                    model.prepare = lambda:market
                    model.CUTOFF = float("inf")
                    if inspect.signature(model.run).parameters:
                        model.run([x.rsplit("_",1)[-1] for x in batches])
                    else:
                        model.run()
                for batch,cases in batches.items():
                    for row in cases:
                        if row["id"] not in runner.done:
                            runner.error(row,f"{batch} 旧バッチから対応するシグナル処理を取得できない")
            except Exception as exc:
                print("MODULE_ERROR",path,traceback.format_exc(limit=5),flush=True)
                for batch,cases in batches.items():
                    for row in cases:
                        if runner.pending(row):
                            runner.error(row,f"{batch} {type(exc).__name__}: {exc}")


def capital(runner):
    study = source.REPORTS/"capital-first-20261119"
    from allocation import AllocationModel, GreedyRanks
    market = AllocationModel(runner.market)
    for row in runner.ids.values():
        if row["source_group"]!="自宅200万円・資金配分" or not runner.pending(row):
            continue
        id_ = row["id"]
        family,variant = id_.split("-")
        runner.execute(row,GreedyRanks(market,family,variant=="pair"),
                       str(study/"run.py")+" (貪欲配分の目的関数・寄り前順位を当日の空き枠で適用)")


def refill(runner):
    row = runner.ids["H206+R076-refill"]
    if not runner.pending(row):
        return
    from restore_refill import restore_queue
    try:
        ranked,path = restore_queue(runner.saved)
    except Exception as exc:
        print("REFILL_ERROR",traceback.format_exc(limit=4),flush=True)
        runner.error(row,f"{type(exc).__name__}: {exc}")
        return
    runner.execute(row,ranked,path)
