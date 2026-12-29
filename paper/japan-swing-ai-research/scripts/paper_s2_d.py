"""Operate the S2-10 Nikkei-decline paper sleeve with the tested replay engine."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "paper_runtime/nikkei225-options-equities-20261125"
SWING = ROOT / "paper_runtime/paper-nz001-swing-20261124"
HOLDOUT = ROOT / "paper_runtime/paper-holdout-20261120"
sys.path[:0] = [str(HOLDOUT), str(SWING), str(PREVIOUS)]
import ledger
import paper_inputs
from equity_inputs import READ, START as HISTORY, LOT, load_market
from equity_replay import swing_overlay
from market import digest
from paper_drafts import REFERENCE_START, reconstruction, confirmation_window, fingerprint, load_draft, local_versions, save_draft
from research_workspace import temporary_duckdb
from r2_cache import publish


KEY = "S2-D"
START = "2026-11-26"
DESK = ROOT / "output/paper-s2-d"
INDEX_URL = "https://indexes.nikkei.co.jp/nkave/archives/data"
INDEX_CSV = "https://indexes.nikkei.co.jp/nkave/historical/nikkei_stock_average_daily_jp.csv"
SEED = ROOT / "paper_runtime/nikkei225-options-20261124/source/nikkei.csv"
CONTRACT = {
    "strategy": KEY, "mode": "paper", "first_day": START, "capital": 2_000_000, "slots": 5,
    "hold_sessions": 10, "roundtrip_bp": 0, "buy_gap_ceiling": .03, "liquidity_fraction": .01,
    "early_exit_quantile": .11, "prior_sessions": 60, "starting_positions": [],
}
WaitForData = paper_inputs.WaitForData
basis = ledger.original


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, value)


def initialize(book):
    path = book / "account.json"
    if path.is_file():
        if basis.load(path) != CONTRACT:
            raise ValueError("S2-Dの口座条件が一致しません")
    else:
        save(path, CONTRACT)


def enabled(day, book=None):
    return day >= START and ((book or DESK) / "account.json").is_file()


def observe_index(book, day, close, *, now=None, calendar=None, source=INDEX_URL):
    now = now or ledger.now()
    calendar = calendar if calendar is not None else paper_inputs.local_calendar()
    if (source not in (INDEX_URL, INDEX_CSV) or day not in calendar or now < ledger.clock(day, "15:30")
            or not np.isfinite(close) or close <= 0):
        raise ValueError("大引け後の日経公式日次表の東証営業日・確定終値が必要です")
    path = book / "nikkei" / f"{day}.json"
    if path.is_file():
        row = basis.load(path)
        if row["close"] != close:
            raise ValueError(f"{day} の保存済み日経終値と異なります")
        return row
    row = {"day": day, "close": close, "source": source, "observed_jst": now.isoformat()}
    save(path, row)
    return row


def index_window(book, day, calendar, now):
    position = calendar.index(day)
    sessions = calendar[position-62:position]
    frame = pd.read_csv(SEED, encoding="cp932", usecols=[0, 1], dtype=str)
    dates = frame.iloc[:, 0].str.replace("/", "-", regex=False)
    amounts = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    closes = dict(zip(dates, amounts, strict=True))
    observations = {}
    for session in sessions:
        path = book / "nikkei" / f"{session}.json"
        if path.is_file():
            row = basis.load(path)
            observed = pd.Timestamp(row["observed_jst"])
            if (row["day"] != session or row["source"] not in (INDEX_URL, INDEX_CSV)
                    or observed.tzinfo is None or observed > now):
                raise WaitForData(f"{session} の日経平均の受信記録が確認できません")
            closes[session] = row["close"]
            observations[session] = row
    series = pd.Series([closes.get(d, np.nan) for d in sessions], index=sessions)
    missing = series.index[~(np.isfinite(series) & series.gt(0))].tolist()
    return series,observations,missing


def index_signal(book, day, calendar, now):
    series,observations,missing = index_window(book,day,calendar,now)
    sessions = series.index
    if len(sessions) != 62 or missing:
        raise WaitForData("日経平均の確定終値待ち " + "、".join(missing))
    returns = series.pct_change(fill_method=None).iloc[1:]
    boundary = float(returns.iloc[:-1].quantile(CONTRACT["early_exit_quantile"]))
    value = float(returns.iloc[-1])
    return {"decision_date": sessions[-1], "close": float(series.iloc[-1]), "return": value,
            "threshold": boundary, "early": value <= boundary, "history_from": returns.index[0],
            "history_to": returns.index[-2], "history_days": len(returns)-1,
            "closes_sha256": fingerprint(series.to_dict()), "observations": observations}


def partitions(through):
    remote = READ.parent / ".remote.json"
    state = basis.load(READ.parent / "state.json")
    pins = basis.load(remote)["files"]
    if state.get("incremental_update", {}).get("end", "") < through:
        raise WaitForData(f"{through} のJ-Quants日足待ち")
    groups = {}
    for name in ("prices", "master", "calendar", "indices"):
        paths = sorted(p for p in (READ / name).glob("*.parquet") if HISTORY[:7] <= p.stem <= through[:7])
        if not paths or paths[-1].stem != through[:7]:
            raise WaitForData(f"{through} のJ-Quants {name} 待ち")
        groups[name] = paths
    versions = local_versions(READ.parent, {
        name: pins.get(name) for paths in groups.values() for p in paths
        for name in [p.relative_to(READ.parent).as_posix()]
    })
    return groups, fingerprint(versions)


@lru_cache(maxsize=1)
def market_at(through, signature):
    groups, version = partitions(through)
    if signature != version:
        raise WaitForData("処理中に株価スナップショットが変わりました")
    try:
        with temporary_duckdb(threads=4, memory_limit="1050MB") as db:
            for name, paths in groups.items():
                db.read_parquet([str(p) for p in paths], union_by_name=True).create_view(name)
            for name in ("prices", "master", "indices"):
                if not db.execute(f"SELECT 1 FROM {name} WHERE Date=?::DATE LIMIT 1", [through]).fetchone():
                    raise WaitForData(f"{through} のJ-Quants {name} 待ち")
            values = db.execute("""SELECT Date FROM calendar WHERE HolDiv IN ('1','2')
                               AND Date<=?::DATE AND Date<>DATE '2020-10-01' ORDER BY Date""", [through]).fetchnumpy()
            cash = pd.DatetimeIndex(values["Date"])
            if not len(cash) or cash[-1].date().isoformat() != through:
                raise WaitForData(f"{through} をJ-Quantsの営業日として確認できません")
            market = load_market(db, cash, pd.DataFrame({"spot": np.nan}, index=cash))
    except duckdb.Error as exc:
        raise WaitForData(f"{through} のJ-Quants読取待ち: {exc}") from exc
    if partitions(through)[1] != signature:
        raise WaitForData("市場データが更新されたため再試行が必要です")
    return market


class Session:
    def __init__(self, pilot, market, day, carry, *, plan=False, orders=(), early=False):
        t = len(market.dates) - 1
        ranks = [(i, str(market.codes[j]), str(market.ep[t,j]), float(market.b["v"][t,j]), 1)
                 for i,j in enumerate(market.ranks["S2"][t], 1)] if plan else []
        self.ranks = ranks
        self.checkpoint = carry
        self.plan = plan
        self.orders = orders
        self.today = pilot.BarDay(market,t,())
        self.prior = pilot.BarDay(market,t-1,())
        self.early = {t} if early and not plan else set()
        self.half = self.close_today = self.sector_cap = set()
        self.sector = lambda *_: -1
        self.default_buy_weight = 1.
        self.buy_weight = {}
        self.side_slots = {1: CONTRACT["slots"], -1: 0}
        # Keep the historical engine's end-of-replay entry guard open for a continuing paper account.
        # The engine reads the next session date for orders; the remainder only supplies the horizon.
        days = [day] if not plan else [str(self.today.date),day,*["paper-horizon"] * CONTRACT["hold_sessions"]]
        self.meta = {"days": [[d, t+i, len(market.codes)] for i,d in enumerate(days)],
                     "rows": len(market.codes)}

    def days(self, _):
        yield self.today.date, self.today

    def candidates(self, *_):
        return self.ranks


@lru_cache(maxsize=1)
def engine():
    account = basis.account
    pilot = account.pilot
    create = pilot.create_close_pilot
    overrides = (
        ("    fee = cfg.fee_bps / 10000", """    from copy import deepcopy
    account = deepcopy(prepared.checkpoint)
    previous_realized = account.get('realized', 0.)
    def restore():
        return (account.get('cash', cfg.capital),
                {p['id']: p for p in account.get('positions', [])},
                account.get('claims', []), account.get('sequence', 0), account.get('dividend_income', 0.))
    if not prepared.plan:
        cash, positions, claims, sequence, dividend_income = restore()
        pending = deepcopy(prepared.orders)
        previous = prepared.prior
        events = account.get('events', [])
        seen_events = {(e['position_id'], e['reason']) for e in events}
    fee = cfg.fee_bps / 10000"""),
        ("        invested = sum(p['shares'] * p['mark'] for p in positions.values())",
         """        if prepared.plan:
            cash, positions, claims, sequence, dividend_income = restore()
        invested = sum(p['shares'] * p['mark'] for p in positions.values())"""),
        ("residual=curve[-1]['equity']-cfg.capital-realized-unrealized-dividend_income",
         "residual=curve[-1]['equity']-cfg.capital-previous_realized-realized-unrealized-dividend_income"),
        ("    return result, ", """    result['checkpoint'] = dict(cash=cash, positions=list(positions.values()), claims=claims,
        sequence=sequence, dividend_income=dividend_income, realized=previous_realized+realized,
        events=account.get('events', []) if prepared.plan else event_history)
    result['pending_orders'] = pending
    return result, """),
    )
    with patch.object(pilot,"create_close_pilot",side_effect=lambda parts:create((*parts,*overrides))):
        execute = swing_overlay(account)
    cfg = pilot.swing.ExecutionConfig(hold_days=10, capital=2_000_000, max_positions=5,
              fee_bps=0, slippage_bps=0, impact_bps_at_one_percent=0, min_prior_close=0,
              min_daily_value=0, min_average_value=0, unknown_lot_policy="assume100")
    lots = pilot.swing.CorporateBook(r for r in basis.load(LOT) if r["verified"])
    return pilot, execute, cfg, lots


def run_session(market, day, carry, **kwargs):
    pilot,execute,cfg,lots = engine()
    prepared = Session(pilot,market,day,carry,**kwargs)
    raw,_ = execute(prepared,cfg,book=lots)
    return raw, len(prepared.ranks)


def pending_dates(through, calendar, book=None):
    book = book or DESK
    if not enabled(through,book):
        return []
    last = max((p.parent.name for p in book.glob("20??-??-??/closing.json")), default="")
    return [d for d in calendar if max(START,last) <= d <= through and d>last]


def status(day, book=None):
    book = book or DESK
    path = book / day / "buy-confirmation.json"
    if path.is_file():
        row = basis.load(path)
        return {"status":"confirmed", "orders":len(row["orders"]), "early_signal":row["signal"]["early"],
                "ranked": row["ranked"]}
    failure = book / day / "morning-status.json"
    return basis.load(failure) if failure.is_file() else {"status":"pending","reason":"朝の確定記録なし"}


def prepare(day, calendar, *, confirm=False, book=None, overnight=False):
    book = book or DESK
    now = ledger.now()
    if not enabled(day,book) or day not in calendar:
        raise ValueError("S2-Dの運用開始日以降のJPX営業日が必要です")
    folder = book / day
    seal = folder / "buy-confirmation.json"
    if seal.is_file():
        return basis.load(seal)
    if confirm and not confirmation_window(day, now, overnight=overnight):
        raise ValueError("S2-Dのペーパー注文の確定時間外です")
    signal = index_signal(book,day,calendar,now)
    carry = ledger.checkpoint(book,day,calendar)
    decision = signal["decision_date"]
    _,version = partitions(decision)
    key = fingerprint({"day":day, "checkpoint":carry, "signal":signal,
                       "market":version,"inputs":[digest(Path(__file__)),digest(LOT)]})
    path = folder/"preview.json"
    draft = load_draft(path,key)
    if draft is None:
        market = market_at(decision,version)
        plan,count = run_session(market,day,carry,plan=True)
        draft = {"strategy":KEY,"day":day,"decision":decision,"signal":signal,
                 "orders":plan["pending_orders"],"ranked":count,"market_version":version,
                 "carry_sha256":fingerprint(carry),"prepared_jst":(ledger.now()).isoformat(),
                 "open_early_positions":[p["id"] for p in carry.get("positions",[])
                                         if not p.get("restricted") and (signal["early"] or p.get("option_early"))]}
        save_draft(path,key,draft)
    if confirm:
        seal_time = ledger.now()
        if not confirmation_window(day, seal_time, overnight=overnight):
            raise WaitForData("09:00までにS2-Dの候補計算が終わりませんでした")
        draft = {**draft,"confirmed_jst":seal_time.isoformat()}
        save(seal,draft)
        ledger.records(folder/"confirmed.csv",draft["orders"],ledger.ORDER_FIELDS)
    return draft


def morning(day, calendar, book=None, *, overnight=False):
    book = book or DESK
    with ledger.book_lock(book):
        try:
            prepare(day,calendar,confirm=True,book=book,overnight=overnight)
        except WaitForData as exc:
            save(book/day/"morning-status.json",{"status":"pending","reason":str(exc)})
        return status(day,book)


def settle(day, calendar, book=None):
    book = book or DESK
    path = book / day / "closing.json"
    if ledger.now() < ledger.clock(day,"15:30"):
        raise WaitForData(f"{day} の大引け待ち")
    with ledger.book_lock(book):
        if path.is_file():
            return basis.load(path)
        carry = ledger.checkpoint(book,day,calendar)
        seal = book / day / "buy-confirmation.json"
        morning = basis.load(seal) if seal.is_file() else None
        reference = None
        if morning is None and day >= REFERENCE_START:
            morning = prepare(day, calendar, book=book)
            reference = dict(reconstruction(day, morning["decision"]), plan=morning)
        if morning and fingerprint(carry)!=morning["carry_sha256"]:
            raise ValueError("S2-Dの朝確定後に前営業日の残高が変わりました")
        _,version = partitions(day)
        raw,_ = run_session(market_at(day,version),day,carry,
                            orders=morning["orders"] if morning else (),
                            early=bool(morning and morning["signal"]["early"]))
        from paper_actions import swing_check
        swing_check(raw, carry, day, READ)
        point = raw["curve"][-1]
        result = {"day":day,"strategy":KEY,"equity":point["equity"],"cash":point["cash"],
                  "checkpoint":raw["checkpoint"], "market_version":version,
                  "morning_status":"confirmed" if morning else "missed",
                  "orders":raw["orders"],"trades":raw["trades"],
                  "early_exits":sum(t["exit_reason"]=="option_early_open" for t in raw["trades"]),
                  "filled":sum(r["state"]=="filled" for r in raw["orders"])}
        if reference:
            result.update(reconstruction=reference, morning_status="reconstructed")
        path.parent.mkdir(parents=True, exist_ok=True)
        ledger.records(path.parent/"fills.csv",result["orders"],ledger.ORDER_FIELDS)
        ledger.records(path.parent/"trades.csv",result["trades"],ledger.TRADE_FIELDS)
        save(path,result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("setup","observe-index","index-needed","preview","status"))
    parser.add_argument("day", nargs="?")
    parser.add_argument("close", nargs="?", type=float)
    args = parser.parse_args()
    from json import dumps
    calendar = paper_inputs.local_calendar()
    if args.phase=="setup":
        if START not in calendar or ledger.now()>=ledger.clock(START,"09:00"):
            raise ValueError("開始日の寄り前に東証営業日を確認できません")
        with ledger.book_lock(DESK):
            initialize(DESK)
        result = CONTRACT
    elif args.phase=="observe-index":
        with ledger.book_lock(DESK):
            result = observe_index(DESK,args.day,args.close,calendar=calendar)
    elif args.phase=="index-needed":
        day = args.day or ledger.now().date().isoformat()
        result = {"day":day,"missing":[]}
        if enabled(day) and day in calendar:
            result["missing"] = index_window(DESK,day,calendar,ledger.now())[2]
    elif args.phase=="preview":
        with ledger.book_lock(DESK):
            result = prepare(args.day,calendar)
    else:
        result = status(args.day)
    print(dumps(result,ensure_ascii=False,default=lambda x:x.item(),allow_nan=False))


if __name__ == "__main__":
    main()
