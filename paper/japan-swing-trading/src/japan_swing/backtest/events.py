"""Verified corporate-event extension; unknown consideration is never synthesized."""
from dataclasses import dataclass
from datetime import date
from math import isfinite

from ..lake import canonical, digest


@dataclass(frozen=True)
class CashSettlement:
    code: str
    observation_date: str
    effective_date: str
    known_at: str
    payment_date: str
    cash_per_share: float
    source_url: str
    verified: bool

    def __post_init__(self):
        for field in ('observation_date', 'effective_date', 'known_at', 'payment_date'):
            date.fromisoformat(getattr(self, field))
        if self.verified is not True or not self.source_url.startswith('https://'):
            raise ValueError('A verified primary source is required')
        if not isfinite(self.cash_per_share) or self.cash_per_share < 0:
            raise ValueError('Unknown or invalid settlement consideration')
        if not self.known_at <= self.observation_date or not self.effective_date <= self.observation_date:
            raise ValueError('Event would introduce future information')
        if self.payment_date < self.observation_date:
            raise ValueError('Settlement predates observation; resolve historical event timing first')


class SettlementBook:
    """Cash events implemented; stock exchange/rights need explicit future handlers.

    Input schema requires actual known dates and verified consideration. Classification
    research files with null consideration intentionally cannot be used as settlement books.
    """
    def __init__(self, records):
        self.hash = digest(canonical(records))
        self.events = {}
        for record in records:
            record = dict(record)
            if record.pop('kind') != 'cash':
                raise ValueError('Stock exchange, rights and code succession require another event handler')
            event = CashSettlement(**record)
            key = (event.code, event.observation_date)
            if key in self.events:
                raise ValueError('Duplicate settlement event')
            self.events[key] = event

    def missing(self, code, day):
        return self.events.get((code, str(day)))
