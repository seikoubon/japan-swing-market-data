"""Prospective paper replay. This program has read-only market data inputs."""
import argparse
from contextlib import contextmanager
from datetime import date, datetime, timedelta
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys

from source import ARCHIVE, BASE, FREEZE, OFFICIAL_END, WARMUP, InputsUnavailable, Feed, finance_final, hashjson, iso, jtime, session_days, stamp
from study import ARMS, disclosures, initial, morning, settle

sys.path.append(str(BASE/"scripts"))
from paper_drafts import REFERENCE_START, reconstruction, fingerprint, load_draft, partitions, save_draft, tomorrow
from plan_view import plan_groups

OUTPUT=BASE/"paper_runtime/earnings-max-paper-20261123"
PAPER_START="2026-11-24"


class Journal:
    def __init__(self,root,mode):
        root.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(root/"journal.sqlite3",timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(
              day TEXT NOT NULL, kind TEXT NOT NULL, recorded TEXT NOT NULL, hash TEXT NOT NULL, payload BLOB NOT NULL,
              PRIMARY KEY(day,kind)
            );
            CREATE TABLE IF NOT EXISTS attempts(
              id INTEGER PRIMARY KEY, day TEXT NOT NULL, phase TEXT NOT NULL, recorded TEXT NOT NULL, reason TEXT NOT NULL
            );
        """)
        settings={"mode":mode,"freeze_sha256":sha256(FREEZE.read_bytes()).hexdigest()}
        with self.db:
            for key,value in settings.items():
                self.db.execute("INSERT OR IGNORE INTO settings VALUES (?,?)",(key,value))
        if dict(self.db.execute("SELECT key,value FROM settings"))!=settings:
            raise ValueError("記録モードまたは固定条件が台帳と一致しない")

    @contextmanager
    def transaction(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            yield

    def read(self,day,kind):
        row=self.db.execute("SELECT payload FROM events WHERE day=? AND kind=?",(day,kind)).fetchone()
        return json.loads(gzip.decompress(row[0])) if row else None

    def add(self,day,kind,body):
        self.db.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                        (day,kind,stamp().isoformat(),hashjson(body),
                         gzip.compress(json.dumps(body,ensure_ascii=False,allow_nan=False).encode(),mtime=0)))

    def first(self):
        return self.db.execute("SELECT MIN(day) FROM events WHERE kind='morning'").fetchone()[0]

    def last(self):
        return self.db.execute("SELECT MAX(day) FROM events WHERE kind='settlement'").fetchone()[0]

    def used(self,day,start):
        result={}
        for d, in self.db.execute("SELECT day FROM events WHERE kind='morning' AND day>=? AND day<? ORDER BY day",(start,day)):
            candidate=self.read(d,"morning")
            for arm in ARMS:
                for r in candidate["ranks"][arm]:
                    if r["signal"]:
                        result[arm,r["code"],r["fq"],r["fye"]]=d
        return result

    def failure(self,day,phase,reason):
        with self.db:
            self.db.execute("INSERT INTO attempts(day,phase,recorded,reason) VALUES(?,?,?,?)",
                            (day,phase,stamp().isoformat(),reason))


def entry_window(first,day):
    start=date.fromisoformat(first or day)
    try:
        close=start.replace(year=start.year+1)
    except ValueError:
        close=start.replace(year=start.year+1,day=28)
    return date.fromisoformat(day)<close


def previous(days,day):
    return str(days[days.searchsorted(day)-1])


def historical_seed(archive_days,day):
    prior=BASE/"paper_runtime/global-quant-first-pass-20261123/idea1-2026.parquet"
    import duckdb
    start=str(archive_days[max(0,archive_days.searchsorted(day)-90)])
    if not prior.is_file():
        raise InputsUnavailable("元シグナルの90営業日重複防止用の保存明細が未確認")
    rows=duckdb.read_parquet(str(prior)).filter(
        f"side='long' AND arm IN ('earnings_max','momentum') AND signal BETWEEN '{start}' AND '{day}' AND signal<'{day}'"
    ).project("arm,code,fq,fye,signal").order("signal").fetchall()
    return {(arm,code,fq,fye):signal for arm,code,fq,fye,signal in rows}


def warm_scope(feed,days,day,*,overnight=False):
    prev=previous(days,day)
    saved_end=feed.checkpoint.get("end","")
    if not saved_end:
        raise InputsUnavailable("同期済みデータの完全取得チェックポイントがない")
    trading=[str(d) for d in days if saved_end<d<=prev]
    finance_start=date.fromisoformat(min(saved_end,prev))+timedelta(days=1)
    # The preview uses all disclosures already present. The morning still verifies
    # complete coverage of every intervening closed day, including zero-result days.
    end = date.fromisoformat(prev) + timedelta(days=1) if overnight else date.fromisoformat(day)
    finance_days=[(finance_start+timedelta(days=k)).isoformat()
                  for k in range((end-finance_start).days)]
    return [(n,d) for d in trading for n in ("prices","master","indices","earnings_dates")]+[
        ("financials",d,finance_final(d),d>prev) for d in finance_days]


def refresh_disclosures(feed,day):
    final=finance_final(day)
    feed.pull_scope([("financials",day,final if stamp()>=final else jtime(day,"18:00:00"))])


def prepare(root,archive,days,day):
    now=stamp()
    cutoff=jtime(day,"08:30:00")
    if now.date().isoformat()!=day or now>=cutoff:
        raise InputsUnavailable("対象日の08:30より前に取得準備を実行してください")
    feed=Feed(archive,root,cutoff)
    scope=warm_scope(feed,days,day)
    feed.pull_scope(scope)
    # A same-morning read is an additional source, only when one is configured.
    import os
    if os.getenv("JQUANTS_API_KEY"):
        feed.pull_scope([("financials",day,jtime(day,"08:00:00"))])
    return {"phase":"prepare","date":day,"required_scopes":len(scope),"observed":stamp().isoformat()}


def morning_plan(j, root, feed, days, day, *, use_draft):
    prev = previous(days,day)
    last = j.last()
    if j.first() and (last!=prev or not j.read(prev,"settlement")):
        raise InputsUnavailable(f"前営業日 {prev} の紙上決済が未処理")
    state = j.read(prev,"settlement")["state"] if last==prev else initial()
    start = str(days[max(0,days.searchsorted(day)-90)])
    used = historical_seed(days,day) | j.used(day,start)
    allow_entries = entry_window(j.first(),day)
    if not use_draft or not feed.cloud.get("object_cache"):
        return morning(feed,days,day,state,used,allow_entries), last, None, False
    used_versions = sorted(tuple(str(item) for item in (*key,value)) for key,value in used.items())
    since = (date.fromisoformat(day)-timedelta(days=180)).isoformat()
    bounds = {name: (WARMUP,prev) for name in ("prices","master","indices")}
    bounds.update(earnings_dates=(since,(date.fromisoformat(day)-timedelta(days=1)).isoformat()),
                  financials=(WARMUP,day))
    versions = {}
    for name,(first,end) in bounds.items():
        cached = {}
        for folder in (root/"feed"/name).glob("*"):
            if first <= folder.name <= end:
                observed = feed.cached(name,folder.name)
                if observed and not feed.archive_covers(folder.name,datetime.fromisoformat(observed["retrieved_at"])):
                    cached[folder.name] = [observed["sha256"],observed["retrieved_at"]]
        versions[name] = [partitions(feed.cloud["objects"],(name,),first,end),cached]
    key = fingerprint({"day":day,"previous":prev,"state":state,"used":used_versions,"entries":allow_entries,
                       "versions":versions,"calendar":days[days<=day].tolist(),
                       "code":[sha256(p.read_bytes()).hexdigest() for p in
                               (Path(__file__),Path(morning.__code__.co_filename),Path(Feed.__init__.__code__.co_filename),FREEZE)]})
    draft = root/"overnight"/f"{day}.json"
    saved = load_draft(draft,key)
    if saved is not None:
        return saved,last,key,True
    payload = morning(feed,days,day,state,used,allow_entries)
    return payload,last,key,False


def overnight(j, root, archive, days, day):
    prev = previous(days,day)
    if j.first() and j.last()!=prev:
        first = j.last() or j.first()
        for d in days[(days>=first)&(days<=prev)]:
            finish(j,root,archive,days,str(d))
    feed = Feed(archive,root,jtime(day,"08:30:00"),overnight=True)
    if not feed.cloud.get("object_cache"):
        raise InputsUnavailable("前夜の固定したR2入力がありません")
    feed.cutoff = datetime.fromisoformat(feed.cloud["retrieved_at"])
    if feed.cutoff.date() != date.fromisoformat(day)-timedelta(days=1):
        raise InputsUnavailable("取引前夜の受信時刻を確認できません")
    feed.pull_scope(warm_scope(feed,days,day,overnight=True))
    payload,_,key,reused = morning_plan(j,root,feed,days,day,use_draft=True)
    if not reused:
        save_draft(root/"overnight"/f"{day}.json",key,payload)
    with j.transaction():
        prior = j.read(day,"plan_preview")
        preview = plan_groups(payload,day,stamp().isoformat(),prior)
        if preview["accounts"]:
            if prior:
                preview["accounts"] = prior["accounts"] | preview["accounts"]
                j.db.execute("DELETE FROM events WHERE day=? AND kind='plan_preview'", (day,))
            j.add(day,"plan_preview",preview)
    return {"status":"reused" if reused else "calculated","date":day,
            "reservations":len(payload["reservations"])}


def capture(j,root,archive,days,day,replay=False):
    original=j.read(day,"morning")
    if original:
        return "existing",original
    if j.read(day,"settlement"):
        raise InputsUnavailable("この日の欠測または決済は確定済み")
    cutoff=jtime(day,"08:30:00")
    if not replay and not cutoff<=stamp()<jtime(day,"09:00:00"):
        raise InputsUnavailable("08:30〜寄り前に取得済み資料で実行してください。時刻をさかのぼって登録しません")
    if not replay and os.environ.get("PAPER_CLOUD_MARKET_MANIFEST"):
        from r2_sync import restore_morning_inputs
        restore_morning_inputs(root / "r2", archive, day)
    feed=Feed(archive,root,None if replay else cutoff)
    if not replay:
        feed.pull_scope(warm_scope(feed,days,day))
    payload,last,_,reused=morning_plan(j,root,feed,days,day,use_draft=not replay)
    payload.update(day=day,decision_cutoff=cutoff.isoformat(),recorded_at=stamp().isoformat(),
                   source_mode="replay_reconstructed" if replay else "observed_before_cutoff",
                   archive_checkpoint=feed.checkpoint,
                   r2_snapshot={k:feed.cloud[k] for k in ("manifest_sha256","retrieved_at","files")} if
                   all(k in feed.cloud for k in ("manifest_sha256","retrieved_at","files")) else None,
                   finance_same_morning_available=feed.cached("financials",day) is not None,
                   reused_overnight=reused)
    if not replay and stamp()>=jtime(day,"09:00:00"):
        raise InputsUnavailable("候補の計算が寄り前に完了しなかった")
    with j.transaction():
        existing=j.read(day,"morning")
        if existing:
            return "existing",existing
        if j.last()!=last or j.read(day,"settlement"):
            raise InputsUnavailable("他の処理が先に台帳を更新しました。再実行してください")
        if not replay:
            changes = plan_groups(payload,day,payload["recorded_at"],j.read(day,"plan_preview"))
            if changes["accounts"]:
                j.add(day,"plan_revision",changes)
        j.add(day,"morning",payload)
    return "created",payload


def audit_docs(j,feed,day,result):
    observations=disclosures(feed,day,result["contracts"])
    with j.transaction():
        for row in observations:
            kind="disclosure:"+hashjson({key:row[key] for key in ("pair","arm","doc","source_sha")})
            if not j.read(day,kind):
                j.add(day,kind,row)


def append_disclosures(j,feed,day,result,replay):
    if not replay:
        try:
            refresh_disclosures(feed,day)
        except InputsUnavailable as exc:
            j.failure(day,"disclosure",str(exc))
            return False
    audit_docs(j,feed,day,result)
    return True


def finish(j,root,archive,days,day,replay=False):
    prev=previous(days,day)
    if not replay and stamp()<jtime(day,"16:30:00"):
        raise InputsUnavailable("終値の公表前。日足が揃ってから再実行します")
    feed=Feed(archive,root)
    existing=j.read(day,"settlement")
    if existing:
        ready=append_disclosures(j,feed,day,existing,replay)
        return "existing",dict(existing,disclosures_checked=ready)
    last=j.last()
    if last and last!=prev:
        raise InputsUnavailable(f"前営業日 {prev} の処理が未確定")
    memo=j.read(day,"morning")
    reference = None
    if not memo and not replay and day >= REFERENCE_START:
        cutoff = jtime(day, "08:30:00")
        observed = Feed(archive,root,cutoff,reference=True)
        try:
            memo,_,_,_ = morning_plan(j,root,observed,days,day,use_draft=False)
        finally:
            observed.con.close()
        reference = reconstruction(day,prev)
        reference["note"] += " 決算開示の情報期限は当日08:30 JST。"
        memo.update(source_mode="reconstructed",decision_cutoff=cutoff.isoformat(),recorded_at=stamp().isoformat())
    if not memo:
        if not last:
            raise InputsUnavailable("最初の08:30記録がまだありません")
        # Carry previously known exits. Missing morning inputs cannot create new paper positions.
        memo=dict(state=j.read(last,"settlement")["state"],reservations=[],previous_session=prev)
        missing=True
    else:
        missing=False
    if not replay:
        feed.pull_scope([(n,day) for n in ("prices","master")])
    result=settle(feed,day,memo)
    result.update(day=day,missing_morning=missing,
                  morning_sha256=None if missing else hashjson(memo),recorded_at=stamp().isoformat())
    with j.transaction():
        existing=j.read(day,"settlement")
        if existing:
            return "existing",existing
        if j.last()!=last:
            raise InputsUnavailable("他の処理が先に台帳を更新しました。再実行してください")
        if reference:
            if j.read(day,"morning"):
                raise InputsUnavailable("朝の記録が追加されました。再実行してください")
            result.update(reconstruction=reference, missing_morning=True)
            j.add(day,"morning",memo)
        j.add(day,"settlement",result)
    ready=append_disclosures(j,feed,day,result,replay)
    return "created",dict(result,disclosures_checked=ready)


def status(j):
    last=j.last()
    events=dict(j.db.execute("SELECT kind,COUNT(*) FROM events WHERE kind IN ('morning','settlement') GROUP BY kind"))
    adjustments=j.db.execute("SELECT COUNT(*) FROM events WHERE kind LIKE 'cost:%'").fetchone()[0]
    rows=j.db.execute("SELECT day,phase,reason FROM attempts ORDER BY id DESC LIMIT 5").fetchall()
    state=j.read(last,"settlement")["state"] if last else initial()
    return dict(first=j.first(),last=last,events=events,fee_records=adjustments,
                state=state,costs=cost_summary(j,state),recent_data_failures=rows)


def cost_summary(j,state):
    summary={a:dict(confirmed_fees=0.,confirmed_dividends=0.,expected=set(),observed=set()) for a in ARMS}
    settlements=[d for d, in j.db.execute("SELECT day FROM events WHERE kind='settlement'")]
    for day in settlements:
        result=j.read(day,"settlement")
        for row in result["opening"]:
            if row["common_invested_yen"]>0:
                for arm in ARMS:
                    for kind in ("entry_commission","entry_slippage","dividend"):
                        summary[arm]["expected"].add((day,row["pair"],kind))
        for row in result["exits"]:
            if row["status"]=="model_fill":
                for kind in ("exit_commission","exit_slippage"):
                    summary[row["arm"]]["expected"].add((day,row["pair"],kind))
    for day,key in j.db.execute("SELECT day,kind FROM events WHERE kind LIKE 'cost:%'"):
        row=j.read(day,key)
        group=summary[row["arm"]]
        field="confirmed_dividends" if row["kind"]=="dividend" else "confirmed_fees"
        group[field]+=row["yen"]
        group["observed"].add((row["pair"],row["kind"]))
    for side,arm in enumerate(ARMS):
        group=summary[arm]
        expected={(pair,kind) for _,pair,kind in group.pop("expected")}
        missing=len(expected-group.pop("observed"))
        gross=state["nav"][side]-5_000_000
        partial=gross-group["confirmed_fees"]+group["confirmed_dividends"]
        group.update(gross_marked_pnl_yen=gross,unconfirmed_cost_or_dividend_fields=missing,
                     marked_pnl_with_known_adjustments_yen=partial,
                     fully_reconciled_cost_net_pnl_yen=None if missing else partial)
    return summary


def record_cost(j,args,day):
    event=j.read(day,"settlement")
    names={"entry_commission","entry_slippage","exit_commission","exit_slippage","dividend"}
    if args.cost_kind not in names or args.arm not in ARMS or not args.source.strip():
        raise ValueError("費用種別・戦略・資料の根拠を指定してください")
    if not event or not any(x["id"]==args.pair for x in event["contracts"]):
        raise ValueError("この日の決済台帳に対象組がない")
    if args.cost_kind.startswith("entry") and not any(x["pair"]==args.pair and x["common_invested_yen"]>0 for x in event["opening"]):
        raise ValueError("当日の建てに対応する費用ではない")
    if args.cost_kind.startswith("exit") and not any(x["pair"]==args.pair and x["arm"]==args.arm and x["status"]=="model_fill" for x in event["exits"]):
        raise ValueError("当日の決済に対応する費用ではない")
    key="cost:"+hashjson([args.pair,args.arm,args.cost_kind,args.ref])
    body=dict(pair=args.pair,arm=args.arm,kind=args.cost_kind,yen=args.yen,evidence=args.source,reference=args.ref)
    with j.transaction():
        existing=j.read(day,key)
        if existing and existing!=body:
            raise ValueError("同じ参照番号に異なる費用。訂正は別の参照番号で差額を記録してください")
        if not existing:
            j.add(day,key,body)
    return body


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","overnight","morning","settle","replay","status","export","cost","preflight"])
    parser.add_argument("--date",type=iso)
    parser.add_argument("--from",dest="first",type=iso)
    parser.add_argument("--to",dest="last",type=iso)
    parser.add_argument("--store",type=Path)
    parser.add_argument("--mode",choices=["live","replay"],default="live",help="status, export, cost の読出しモード")
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    parser.add_argument("--defer-unpublished",action="store_true")
    for field in ("pair","arm","cost-kind","source","ref"):
        parser.add_argument("--"+field,default="")
    parser.add_argument("--yen",type=float)
    args=parser.parse_args()
    day=args.date or stamp().date().isoformat()
    mode="replay" if args.action=="replay" else args.mode if args.action in ("status","export","cost") else "live"
    root=args.store or OUTPUT/mode
    j=Journal(root,mode)
    if args.action=="status":
        print(json.dumps(status(j),ensure_ascii=False,default=str))
        return
    if args.action=="export":
        content={kind:j.read(day,kind) for kind, in j.db.execute("SELECT kind FROM events WHERE day=? ORDER BY kind",(day,))}
        print(json.dumps(content,ensure_ascii=False,default=str))
        return
    if args.action=="cost":
        import math
        if args.yen is None or not math.isfinite(args.yen) or not args.ref:
            parser.error("cost requires --yen and --ref")
        print(json.dumps(record_cost(j,args,day),ensure_ascii=False))
        return
    days=session_days(args.archive)
    try:
        if args.action=="overnight":
            if args.date or stamp()<jtime(day,"20:00:00"):
                raise InputsUnavailable("夜の締めと候補計算は20:00以降、日付指定なしで実行してください")
            target = tomorrow(day,days)
            if target and target>=PAPER_START:
                print(json.dumps(overnight(j,root,args.archive,days,target),ensure_ascii=False))
                return
            args.action = "settle"
            args.defer_unpublished = True
        if args.action=="preflight":
            import os
            d=str(days[days.searchsorted(day)])
            feed=Feed(args.archive,root,jtime(d,"08:30:00"))
            missing=[(n,s) for n,s,*requirements in warm_scope(feed,days,d)
                     if not feed.scope_available(n,s,*requirements)]
            print(json.dumps(dict(next_session=d,archive_through=feed.checkpoint.get("end"),
                                  missing=missing,api_key_configured=bool(os.getenv("JQUANTS_API_KEY"))),ensure_ascii=False))
            return
        if mode=="live" and day>OFFICIAL_END:
            raise InputsUnavailable("保存したJPX営業日の範囲を超えた")
        if mode=="live" and day not in days:
            print(json.dumps({"status":"market_closed","day":day},ensure_ascii=False))
            return
        if args.action=="replay":
            if not args.first or not args.last or args.last<args.first:
                parser.error("replay requires --from and --to")
            if j.last():
                if args.last<=j.last():
                    print(json.dumps(dict(status="existing",**status(j)),ensure_ascii=False,default=str))
                    return
            for d in days[(days>=args.first)&(days<=args.last)]:
                d=str(d)
                if j.last() and d<=j.last():
                    continue
                a,memo=capture(j,root,args.archive,days,d,True)
                b,result=finish(j,root,args.archive,days,d,True)
                print(d,a,b,[sum(x["signal"] for x in v) for v in memo["ranks"].values()],
                      len(memo["reservations"]),len(result["exits"]),flush=True)
            print(json.dumps(status(j),ensure_ascii=False,default=str))
        elif args.action=="prepare":
            prep=prepare(root,args.archive,days,day)
            end=previous(days,day)
            recovered=[]
            if j.first() and j.last()!=end:
                begin=j.last() or j.first()
                for d in days[(days>=begin)&(days<=end)]:
                    a,_=finish(j,root,args.archive,days,str(d))
                    if a=="created":
                        recovered.append(str(d))
            print(json.dumps(dict(prep,recovered_settlements=recovered),ensure_ascii=False))
        elif args.action=="morning":
            if day<PAPER_START:
                raise InputsUnavailable("予定したペーパー検証の開始日より前")
            a,memo=capture(j,root,args.archive,days,day)
            print(json.dumps(dict(status=a,date=day,version_hash=memo["version_sha256"],
                                 versions=len(memo["versions"]),ranks={k:len(v) for k,v in memo["ranks"].items()},
                                 reservations=len(memo["reservations"]),reused_overnight=memo.get("reused_overnight",False),
                                 journal_revision=bool(j.read(day,"plan_revision"))),ensure_ascii=False))
        elif args.action=="settle":
            if args.defer_unpublished:
                if not j.first():
                    print(json.dumps({"status":"awaiting_first_morning","day":day}))
                    return
                feed=Feed(args.archive,root)
                through=feed.checkpoint.get("end","")
                eligible=days[(days<=through)&(days<=day)]
                if not len(eligible) or eligible[-1]<j.first():
                    print(json.dumps({"status":"awaiting_r2_bars","day":day,"through":through},ensure_ascii=False))
                    return
                if eligible[-1]<day:
                    print(json.dumps({"status":"awaiting_r2_bars","day":day,"through":through},ensure_ascii=False))
                day=str(eligible[-1])
            last=j.last()
            first=last or j.first() or day
            pending=False
            for d in days[(days>=first)&(days<=day)]:
                a,result=finish(j,root,args.archive,days,str(d))
                print(json.dumps(dict(status=a,day=str(d),opening=len(result["opening"]),
                                     exits=len(result["exits"]),missing_morning=result["missing_morning"],
                                     disclosures_checked=result["disclosures_checked"]),ensure_ascii=False))
                pending |= not result["disclosures_checked"]
            if pending:
                raise SystemExit(2)
    except InputsUnavailable as exc:
        j.failure(day,args.action,str(exc))
        print(json.dumps(dict(status="input_unavailable",day=day,phase=args.action,reason=str(exc)),ensure_ascii=False))
        raise SystemExit(2) from None


if __name__=="__main__":
    main()
