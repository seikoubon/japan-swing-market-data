"""Run the archived swing transfer in resumable batches."""

from collections import Counter
from datetime import datetime
from time import perf_counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import warnings

import pandas as pd

import account
import transfer_sources as sources

OUT = sources.OUT
LOG = OUT/"checkpoint.jsonl"
PILOT = account.pilot


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=lambda n:n.item()), encoding="utf-8")
    temp.replace(path)


def checkpoint():
    if not LOG.exists():
        return {}
    return {r["id"]:r for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip()
            for r in (json.loads(line),)}


def ensure_old_market_inputs(current):
    required = ("flags","labels","meta","first","last","sessions","mapped_slices")
    for study in sources.HOURS:
        frozen = sources.json_data(sources.REPORTS/study/"inputs.json")
        assert all(frozen[k]==current[k] for k in required), study


def protect_archives():
    """Legacy signal imports may create caches. Block writes outside this run."""
    body = str(OUT.resolve()).casefold()+os.sep

    def checked(path):
        if isinstance(path,(str,bytes,os.PathLike)):
            name = str(Path(os.fsdecode(path)).resolve()).casefold()
            if not name.startswith(body) and name != body[:-1] and name != "nul":
                raise PermissionError(f"既存資料への書込みを防止: {path}")

    def audit(event,args):
        if event=="open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            checked(args[0])
        if event in {"os.remove","os.rmdir","os.mkdir","os.rename"}:
            checked(args[0])
            if event=="os.rename":
                checked(args[1])

    sys.addaudithook(audit)


class Runner:
    def __init__(self, retry=False):
        self.started = perf_counter()
        self.done = checkpoint()
        self.retry = retry
        self.ids = {r["id"]:r for r in sources.scope()}
        self.cache = {r["signature"]:r for r in self.done.values()
                      if r.get("signature") and r.get("state") in ("完了","約定なし","決済未確定")}
        PILOT.intraday.OUT = OUT
        PILOT.intraday.base.OUT = OUT
        self.market = PILOT.intraday.base.Market()
        self.market.code_index = {str(c):i for i,c in enumerate(self.market.codes)}
        ensure_old_market_inputs(sources.json_data(OUT/"inputs.json"))
        self.index = account.Topix(self.market)
        self.saved = sources.SavedData(self.market,self.index)
        self.simulate, self.engine_hash = account.simulator()
        self.wanted_milestone = (len(self.done)//500+1)*500
        self.audit_ids = {"IDR01","IDR26","MC04","A1","PY002-pair","H206","R076","H206+R076-dynamic"}
        self.timings = Counter()

    def pending(self,row):
        old = self.done.get(row["id"])
        return old is None or (old["state"]=="復元できず" and self.retry)

    def record(self,row):
        self.done[row["id"]] = row
        with LOG.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,default=lambda n:n.item())+"\n")
        if len(self.done) >= self.wanted_milestone:
            states = Counter(r["state"] for r in self.done.values())
            ack = {"time":datetime.now().astimezone().isoformat(),"processed":len(self.done),"states":dict(states),
                   "elapsed_process_seconds":round(perf_counter()-self.started,1)}
            write_json(OUT/f"milestone-{self.wanted_milestone}.json",ack)
            self.wanted_milestone += 500
            print("MILESTONE",json.dumps(ack,ensure_ascii=False),flush=True)

    def error(self,row,reason,part="signal"):
        value = {**row, "state":"復元できず","reason":str(reason),"reason_stage":part}
        try:
            if part != "original":
                value.update(self.saved.original_result(row))
        except Exception as exc:
            value["oc_data_note"] = str(exc)
        self.record(value)

    def execute(self,row,ranks,source,slots=None,weights=None):
        id_ = row["id"]
        direction = row["direction"]
        if slots is None:
            slots = {"買い単独":(5,0),"売り単独":(0,5),"買い・売り併用":(5,5)}[direction]
        default = {"買い単独":1.,"売り単独":0.,"買い・売り併用":.5}[direction]
        clock = perf_counter()
        try:
            old = self.saved.original_result(row)
        except Exception as exc:
            old = {"oc_data_note":str(exc)}
        self.timings["saved_original"] += perf_counter()-clock
        digest = account.signature(ranks,slots,default,weights)
        existed = self.cache.get(digest)
        scopes = {}
        if existed:
            metrics = existed["results"]
            canonical = existed["calculated_as"]
        else:
            canonical = id_
            metrics = {}
            clock = perf_counter()
            for hold in (5,10):
                try:
                    summary,result = account.run_hold(self.simulate,self.market,self.index,ranks,slots,default,weights,hold)
                    metrics[str(hold)] = summary
                    scopes[hold] = result
                except Exception as exc:
                    metrics[str(hold)] = {"error":f"{type(exc).__name__}: {exc}"}
                    print("ACCOUNT_ERROR",id_,hold,traceback.format_exc(limit=2),flush=True)
            self.timings["account_two_holds"] += perf_counter()-clock
        state = (
            "復元できず" if any("error" in m for m in metrics.values())
            else "決済未確定" if any(m["unresolved"] for m in metrics.values())
            else "約定なし" if all(not m["entry_count"] for m in metrics.values())
            else "完了"
        )
        result = {**row, **old,"rank_source":str(source),"state":state,"results":metrics,
                  "calculated_as":canonical,"signature":digest,"buy_slots":slots[0],"short_slots":slots[1]}
        if state=="復元できず":
            result.update(reason=" / ".join(m.get("error","") for m in metrics.values() if "error" in m),
                          reason_stage="swing_account")
        if state!="復元できず":
            self.cache.setdefault(digest,result)
        self.record(result)
        if id_ in self.audit_ids or result["existing_verdict"]=="見送り" and any(
                m.get("2022_excess",0)>0 and m.get("2023_excess",0)>0
                and m.get("2022_pnl",0)>0 and m.get("2023_pnl",0)>0 and not m.get("unresolved")
                for m in metrics.values()):
            clock = perf_counter()
            for hold,detail in scopes.items():
                path = OUT/"detail"/id_/str(hold)
                path.mkdir(parents=True,exist_ok=True)
                if detail["trades"]:
                    pd.DataFrame(detail["trades"]).to_csv(path/"trades.csv",index=False,encoding="utf-8-sig")
                if detail["orders"]:
                    pd.DataFrame(detail["orders"]).to_csv(path/"orders.csv",index=False,encoding="utf-8-sig")
                cols = ["date","cash","equity","invested","drawdown","buy_pnl_to_date","short_pnl_to_date"]
                pd.DataFrame(detail["curve"])[cols].to_csv(path/"daily.csv",index=False,encoding="utf-8-sig")
                if detail["corporate_event_history"] or detail["open_positions"]:
                    write_json(path/"execution-exceptions.json",dict(events=detail["corporate_event_history"],
                                                                   open_positions=detail["open_positions"]))
            self.timings["details"] += perf_counter()-clock

    def workplace(self):
        for row in self.ids.values():
            if not row["source_group"].startswith("職場") or not self.pending(row):
                continue
            if row["id"]=="H206+R076-refill":
                continue
            t = perf_counter()
            try:
                ranks,source = self.saved.workplace_ranks(row)
                dynamic = row["original_id"].endswith("/dynamic")
                weights = self.saved.dynamic_weights(row) if dynamic else None
            except Exception as exc:
                self.error(row,f"{type(exc).__name__}: {exc}")
                continue
            self.timings["saved_ranks"] += perf_counter()-t
            self.execute(row,ranks,source,weights=weights)

    def save_times(self, section):
        write_json(OUT/f"timing-{section}.json",dict(
            elapsed_process_seconds=perf_counter()-self.started,phase_seconds=dict(self.timings),
            completed=len(self.done),states=dict(Counter(r["state"] for r in self.done.values())),
            engine_source_sha256=self.engine_hash,
            input_scope_sha256=hashlib.sha256((sources.PREVIOUS/"scope.csv").read_bytes()).hexdigest()))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("section",choices=["workplace","issuer","home","capital","refill","all"])
    cli.add_argument("--retry",action="store_true")
    args = cli.parse_args()
    protect_archives()
    warnings.filterwarnings("ignore",category=RuntimeWarning)
    runner = Runner(retry=args.retry)
    targets = ("workplace","issuer","home","capital","refill") if args.section=="all" else (args.section,)
    for target in targets:
        print("START",target,len(runner.done),datetime.now().astimezone().isoformat(),flush=True)
        if target=="workplace":
            runner.workplace()
        else:
            import restore
            getattr(restore,target)(runner)
        runner.save_times(target)
        print("FINISH",target,len(runner.done),datetime.now().astimezone().isoformat(),flush=True)


if __name__ == "__main__":
    main()
