"""Feed a single ten-session swing paper account to the original execution engine."""

from datetime import date
from pathlib import Path
from unittest.mock import patch
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ARCHIVE = ROOT / "paper_runtime/swing-shared-final-20261121"
sys.path.insert(0, str(ARCHIVE))

from freeze import FIXED, original, shared
from run_final import simulator

CONFIG = original.load(FIXED)
HOLD = shared.HOLDS["NZ001"]
CAPITAL, SLOTS, LOT = (CONFIG[key] for key in ("capital", "slots", "lot"))
assert (HOLD, CAPITAL, SLOTS, LOT, CONFIG["roundtrip_bp"]) == (10, 2_000_000, 5, 100, 0)
pilot = original.account.pilot

# Leave the frozen rank, order sizing, pending-order checks, corporate events
# and closing fills in the validated simulator. Only adapt its start/end state.
CHECKPOINT = (
    (
        "    fee = cfg.fee_bps / 10000",
        """    from copy import deepcopy
    checkpoint = deepcopy(prepared.checkpoint)
    before_realized = checkpoint.get('realized', 0.)
    realized_strategy[prepared.strategy] = before_realized
    realized_side[1] = before_realized
    event_start = len(checkpoint.get('events', ()))
    def restore():
        return (checkpoint.get('cash', cfg.capital),
                {p['id']: p for p in checkpoint.get('positions', [])},
                checkpoint.get('claims', []), checkpoint.get('sequence', 0),
                checkpoint.get('dividend_income', 0.))
    if not prepared.plan:
        cash, positions, claims, sequence, dividend_income = restore()
        pending = deepcopy(prepared.orders_to_execute)
        previous = prepared.prior
        events = checkpoint.get('events', [])
        seen_events = {(e['position_id'], e['reason']) for e in events}
    fee = cfg.fee_bps / 10000""",
    ),
    (
        "        invested = sum(p['shares'] * p['mark'] for p in positions.values())",
        """        if prepared.plan:
            # The prior close is already processed. Use its bars only for sizing.
            cash, positions, claims, sequence, dividend_income = restore()
        invested = sum(p['shares'] * p['mark'] for p in positions.values())""",
    ),
    (
        "residual=curve[-1]['equity']-cfg.capital-realized-unrealized-dividend_income",
        "residual=curve[-1]['equity']-cfg.capital-before_realized-realized-unrealized-dividend_income",
    ),
    (
        "    return result, ",
        """    result['checkpoint'] = dict(cash=cash, positions=list(positions.values()), claims=claims,
        sequence=sequence, dividend_income=dividend_income, realized=before_realized+realized,
        events=event_history)
    result['session_events'] = event_history[event_start:]
    result['next_orders'] = pending
    return result, """,
    ),
)


def paper_simulator():
    create = pilot.create_close_pilot

    def checkpoint_builder(changes):
        return create((*changes, *CHECKPOINT))

    with patch.object(pilot, "create_close_pilot", checkpoint_builder):
        return simulator()


class Session(shared.SharedInput):
    def __init__(self, market, t, checkpoint, ranks, confirmed, planning, strategy):
        rank_book = original.RankBook(market)
        rank_book.days[t] = ranks
        super().__init__(market, {strategy: rank_book}, (strategy,))
        self.strategy = strategy
        self.owners.update((p["id"], strategy) for p in checkpoint.get("positions", ()))
        self.checkpoint = checkpoint
        self.orders_to_execute = confirmed
        self.plan = planning
        self.prior = pilot.BarDay(market, t - 1, ())
        day = self.prior if planning else pilot.BarDay(market, t, ())
        self.one_day = day
        sessions = (t - 1, t) if planning else (t,)
        self.meta = {"days": [[str(market.dates[i]), i, len(market.codes)] for i in sessions],
                     "rows": len(market.codes)}

    def days(self, strategy):
        yield self.one_day.date, self.one_day

    def candidates(self, bars, available, budget, side_available, side_occupied, held):
        for row in self.books[self.strategy].get(bars.session + 1, ()):
            yield (*row, self.strategy, HOLD)

    def capture(self, day, positions):
        # The checkpoint below is the carried ledger, including restricted lots.
        pass


def config():
    return pilot.swing.ExecutionConfig(
        hold_days=HOLD, capital=CAPITAL, max_positions=SLOTS, fee_bps=0,
        slippage_bps=0, impact_bps_at_one_percent=0, min_prior_close=0,
        min_daily_value=0, min_average_value=0, unknown_lot_policy="assume100",
    )


def run_session(execute, market, t, checkpoint, *, ranks=(), confirmed=(), planning=False, strategy="NZ001"):
    run = Session(market, t, checkpoint, ranks, list(confirmed), planning, strategy)
    raw, _ = execute(run, config(), paired=False)
    return raw
