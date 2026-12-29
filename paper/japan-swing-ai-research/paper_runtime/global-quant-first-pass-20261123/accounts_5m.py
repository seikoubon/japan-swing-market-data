"""Map the surviving legs to the earlier prior-close portfolio simulator."""
from collections import defaultdict
from hashlib import sha256
import sys
from unittest.mock import patch

from common import OUT, ROOT, STAGES, db, np, pd, save, write_rows

REPORTS = ROOT / "paper_runtime"
sys.path[:0] = [str(REPORTS / "simple-daily-hypotheses-20261122"),
                str(REPORTS / "swing-transfer-20261120/full")]
import tape
import account

CAPITAL = 5_000_000
SLOTS = 5

# New scheduling hooks only. Sizing, points-in-time liquidity, limits, cash,
# quantity conversion, exit settlement and accounting use the archived engine.
OVERRIDES = (
    ("'lot_basis':order['lot_basis'], 'direction':direction}",
     "'lot_basis':order['lot_basis'], 'direction':direction, 'entry_code':order['code']}"),
    ("if p.get('restricted') or session+1-p['entry_session'] < cfg.hold_days:",
     "if p.get('restricted') or not prepared.exit_due(p, when, 'close'):"),
    ("        # Pending orders were fixed at the previous close. Failed orders do not replenish the candidate list.",
     """        # A schedule change known by 08:30 can trigger an exit at this opening.
        # It cannot change the entry list or its reserved cash.
        for p in list(positions.values()):
            if p.get('restricted') or not prepared.exit_due(p, when, 'open'):
                continue
            r = bars.get(p['code'])
            liq = liquidity(previous, p['code'], r[7]) if r else None
            if not r or r[3] != p['episode'] or not positive(r[4]) or not liq:
                counts['exit_no_observed_open'] += 1
                continue
            lot, _ = book.lot(p['code'], when, str(previous.date), cfg.unknown_lot_policy)
            qty = lot*floor(p['shares']/lot) if lot else 0
            if not qty:
                continue
            price, reason = fill_price('sell' if p['direction']==1 else 'buy',r[4],liq['reference'],qty,liq['volume'])
            if reason:
                counts['exit_open_'+reason] += 1
                continue
            sell(p, qty, price, when, 'schedule_change_open', session)
        # Pending orders were fixed at the previous close. Failed orders do not replenish the candidate list."""),
)


class Intent(account.AccountInput):
    def __init__(self, market, queue, exits, side):
        super().__init__(market, queue, (SLOTS, 0) if side == 1 else (0, SLOTS), 1. if side == 1 else 0.)
        self.exits = exits

    def exit_due(self, pos, when, phase):
        day, time = self.exits[(pos["entry_date"], pos["entry_code"])]
        return day <= when and time == phase


def engine():
    base = account.pilot.create_close_pilot
    def schedule_extension(changes):
        return base((*changes, *OVERRIDES))
    with patch.object(account.pilot, "create_close_pilot", side_effect=schedule_extension):
        return account.simulator()


def rows(idea, stage):
    frame = db.read_parquet(str(OUT / f"idea{idea}-{stage}.parquet")).df()
    if idea == 1:
        frame = frame[frame.side.eq("long")].copy()
        frame["rank_score"] = frame.score
        frame["tie_score"] = 0.
    else:
        frame = frame[frame.side.eq("short")].copy()
        # The control must be present on that date, without conditioning on fills.
        days = frame.groupby("signal").arm.nunique()
        frame = frame[frame.signal.isin(days[days.eq(3)].index)].copy()
        frame["rank_score"] = frame.magnitude
        frame["tie_score"] = frame.match_dist.fillna(0.)
    return frame.sort_values(["entry", "rank_score", "tie_score", "code"], ascending=[True,False,True,True])


def order_queue(m, orders, side):
    queue = defaultdict(list)
    exits, unmapped, duplicate, outside = {}, 0, 0, 0
    admissible = set(m.sessions)
    for r in orders.itertuples(index=False):
        t = m.date_index.get(r.entry)
        j = m.code_index.get(r.code)
        if t not in admissible:
            outside += 1
            continue
        if j is None or not m.b["ep"][t-1,j]:
            unmapped += 1
            continue
        key = r.entry, r.code
        if key in exits:
            duplicate += 1
            continue
        prior = m.b[t-1,j]
        queue[t].append((len(queue[t])+1, r.code, str(prior["ep"]), float(prior["v"]), side))
        exits[key] = r.exit, r.exit_type
    return queue, exits, dict(no_legacy_episode=unmapped, duplicate=duplicate, outside=outside)


def matched_topix(m, plan, trades, ending, side):
    active = []
    for item in trades + [{**p, "exit_date": ending} for p in plan]:
        entry = item["entry_date"]
        when = item["exit_date"]
        column = "opening" if item.get("exit_reason") == "schedule_change_open" else "closing"
        active.append(item["cost"] * side * (float(m.topix.at[when,column])/float(m.topix.at[entry,"opening"])-1))
    return sum(active)


def price_parity(m, stage):
    path = str(OUT / f"idea1-{stage}.parquet").replace("'", "''")
    sample = db.sql(f"""
        SELECT * FROM read_parquet('{path}') WHERE status='ok' AND exit_type='close'
        ORDER BY md5(signal || code || arm || side) LIMIT 1000
    """).df()
    comparisons = []
    for row in sample.itertuples():
        en, ex, j = m.date_index.get(row.entry), m.date_index.get(row.exit), m.code_index.get(row.code)
        if en is None or ex is None or j is None:
            continue
        value = m.outcome(en, ex-en+1, np.array([j]))[0]
        if np.isfinite(value):
            direction = 1 if row.side == "long" else -1
            comparisons.append(abs(direction * value * 10000-row.gross_bp))
    assert len(comparisons) >= 500
    assert max(comparisons) < .10, max(comparisons)
    return dict(sampled=len(sample), comparable=len(comparisons), max_difference_bp=max(comparisons))


def run():
    archive = OUT / "legacy-market"
    archive.mkdir(exist_ok=True)
    freeze = sha256((OUT / "protocol.md").read_bytes()).hexdigest()
    (archive / "freeze.json").write_text('{"protocol_sha256":"' + freeze + '"}\n', encoding="utf-8")
    tape.OUT = archive
    simulate, digest = engine()
    report, parity = [], {}
    for stage in ("2024-25","2026"):
        m = tape.Market("discovery" if stage == "2024-25" else "holdout")
        first, last = STAGES[stage]
        m.sessions = [t for t in m.sessions if first <= m.dates[t] <= last]
        parity[stage] = price_parity(m, stage)
        for idea, side in [(1,1),(2,-1)]:
            table = rows(idea, stage)
            for arm, data in table.groupby("arm"):
                queue, exits, mapping = order_queue(m, data, side)
                config = account.pilot.swing.ExecutionConfig(hold_days=1,capital=CAPITAL,max_positions=SLOTS,
                    fee_bps=0,slippage_bps=0,impact_bps_at_one_percent=0,min_prior_close=0,
                    min_daily_value=0,min_average_value=0,unknown_lot_policy="assume100")
                raw, _ = simulate(Intent(m,queue,exits,side),config,paired=False)
                curve, log, trades = (pd.DataFrame(raw[k]) for k in ["curve","orders","trades"])
                assert curve.cash.min() >= -1e-6
                assert abs(raw["accounting_audit"]["reconciliation_error"]) < .001
                curve = curve.drop(columns="asset_components")
                if len(log):
                    assert (log.execution_date > log.decision_date).all()
                actual = raw["open_positions"]
                reference = matched_topix(m, actual, raw["trades"], curve.date.iloc[-1], side)
                tag = f"account-{idea}-{arm}-{stage}"
                for kind, frame in [("curve", curve), ("orders", log), ("closed", trades)]:
                    if len(frame):
                        write_rows(f"{tag}-{kind}.parquet", frame)
                audit = raw["execution_audit"]
                stats = raw["metrics"]
                fill = log[log.state.eq("filled")]
                report.append(dict(period=stage, idea=idea, arm=arm, side="long" if side == 1 else "short",
                     signal_days=int(data.signal.nunique()), eligible_orders=len(data), **mapping,
                     pnl_yen=float(curve.equity.iloc[-1]-CAPITAL), return_pct=100*stats["total_return"],
                     max_dd_pct=100*stats["max_drawdown"], mean_utilization_pct=100*stats["utilization"],
                     entries=len(fill), entry_days=int(fill.execution_date.nunique()),
                     closed=stats["trade_count"], open_positions=len(actual),
                     unconfirmed=stats["unresolved_event_count"], amended_open_exits=int(trades.exit_reason.eq("schedule_change_open").sum()),
                     matched_topix_yen=reference, excess_topix_yen=float(curve.equity.iloc[-1]-CAPITAL-reference),
                     audit=audit))
                print(idea, stage, arm, len(fill), round(curve.equity.iloc[-1]-CAPITAL), flush=True)
        save("accounts-5m.json", dict(capital=CAPITAL, max_positions=SLOTS, participation=config.participation,
             reserve_buffer=config.buy_limit_buffer, roundtrip_bp=0, engine_sha256=digest, legacy_price_parity=parity, results=report))


if __name__ == "__main__":
    run()
