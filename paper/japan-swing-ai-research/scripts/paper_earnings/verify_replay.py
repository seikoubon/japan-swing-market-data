"""Verify the saved-data replay, including immutability and an unscheduled exit."""
from collections import Counter
from contextlib import closing
import copy
from pathlib import Path
import json
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import duckdb

import study
from run import ARCHIVE, BASE, OUTPUT, Journal, previous, record_cost, status
from source import Feed, hashjson, session_days


def verify():
    root=OUTPUT/"replay"
    j=Journal(root,"replay")
    days=session_days(ARCHIVE)
    prior=duckdb.read_parquet(str(BASE/"paper_runtime/global-quant-first-pass-20261123/idea1-2026.parquet")).filter(
        "side='long' AND arm IN ('earnings_max','momentum')").project("signal,arm,code,score").fetchall()
    control={}
    for day,arm,code,score in prior:
        control.setdefault((day,arm),[]).append((code,score))
    start,end=j.first(),j.last()
    assert end=="2026-11-20"
    tallies=Counter()
    first_filled=None
    differences=[]
    for d in days[(days>=start)&(days<=end)]:
        day=str(d)
        m=j.read(day,"morning")
        s=j.read(day,"settlement")
        assert m["previous_session"]==previous(days,day)
        assert all(r["PubDate"][:10]<day for r in m["versions"])
        assert hashjson(m["versions"])==m["version_sha256"]
        assert hashjson(m)==s["morning_sha256"]
        assert len(s["state"]["open"])<=5 and min(s["state"]["cash"])>=0
        assert len(m["reservations"]) + len(m["state"]["open"])<=5
        tallies["sessions"]+=1
        tallies["versioned_source_rows"]+=len(m["versions"])
        for arm,rows in m["ranks"].items():
            assert [r["rank"] for r in rows]==list(range(1,len(rows)+1))
            assert all(rows[i]["score"]>=rows[i+1]["score"] for i in range(len(rows)-1))
            selected=[(r["code"],r["score"]) for r in rows if r["signal"]]
            expected=sorted(control.get((day,arm),[]),key=lambda r:(-r[1],r[0]))
            if [r[0] for r in selected]!=[r[0] for r in expected]:
                differences.append([day,arm,len(selected),len(expected)])
            else:
                for (_,actual),(_,ref) in zip(selected,expected):
                    assert abs(actual-ref)<1e-8
            tallies["signals_"+arm]+=len(selected)
        for r in m["reservations"]:
            assert all(x["shares"]%100==0 for x in r["legs"])
        for x in s["opening"]:
            assert min(x["amounts"])==x["common_invested_yen"]
            tallies["reserved_pairs"]+=1
            if x["common_invested_yen"]>0:
                tallies["filled_pairs"]+=1
                assert x["model_cost_yen"]==0 and x["commission_yen"] is None
                first_filled=first_filled or (day,x["pair"])
            else:
                tallies["unfilled_pairs"]+=1
        tallies["exit_legs"]+=sum(x["status"]=="model_fill" for x in s["exits"])
    assert not differences,differences
    assert tallies["filled_pairs"]>0 and tallies["unfilled_pairs"]>0 and tallies["exit_legs"]>0

    # An advance change seen by the morning updates the exit only; opening cash remains based on yesterday.
    entry,pair_id=first_filled
    future=str(days[days.searchsorted(entry)+1])
    original=j.read(entry,"settlement")["state"]
    pos=next(pair["legs"][0] for pair in original["open"] if pair["id"]==pair_id)
    extractor=study.earnings
    def cancelled(feed,tape,day):
        e,rows=extractor(feed,tape,day)
        e.state[(tape.ids[pos["code"]],pos["fq"],pos["fye"])]=(entry,None)
        return e,rows

    with patch.object(study,"earnings",cancelled):
        m=study.morning(Feed(ARCHIVE,root),days,future,copy.deepcopy(original),{})
    leg=next(p["legs"][0] for p in m["state"]["open"] if p["id"]==pair_id)
    assert (leg["phase"],leg["due"])==("open",future)
    assert m["state"]["cash"]==original["cash"]

    with TemporaryDirectory(dir=OUTPUT) as tmp:
        backup=Path(tmp)/"journal.sqlite3"
        with closing(sqlite3.connect(backup)) as target:
            j.db.backup(target)
        test=Journal(Path(tmp),"replay")
        args=SimpleNamespace(pair=pair_id,arm="earnings_max",cost_kind="entry_commission",yen=100.,source="確認用",ref="fixture")
        record_cost(test,args,entry)
        record_cost(test,args,entry)
        ledger_status=status(test)
        assert ledger_status["fee_records"]==1
        assert ledger_status["costs"]["earnings_max"]["confirmed_fees"]==100.
        test.db.close()
    summary=dict(start=start,end=end,counts=dict(tallies),open_pairs=len(status(j)["state"]["open"]),
                 no_rank_differences=True,change_to_unplanned_open_exit=True,repeat_fee_insert_idempotent=True)
    (OUTPUT/"verification.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    verify()
