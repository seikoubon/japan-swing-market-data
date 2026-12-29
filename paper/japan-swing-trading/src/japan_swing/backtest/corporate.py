"""Evidence-backed event/lot ledgers; unknown dates never become settlement dates."""
from dataclasses import asdict
from datetime import date
from math import isfinite

from ..lake import canonical, digest
from .events import CashSettlement
from .settlement import validate_entitlement

LOT_SOURCE = 'https://www.jpx.co.jp/equities/improvements/unit/index.html'


def evidence(record):
    if record.get('verified') is not True or not record.get('source_url', '').startswith('https://'):
        raise ValueError('Verified primary evidence is required')


def day(value):
    date.fromisoformat(value)
    return value


class CorporateBook:
    def __init__(self, records=()):
        records = sorted(list(records), key=canonical)
        self.hash = digest(canonical(records))
        self.actions, self.dividends, self.lots, self.lot_changes = {}, [], [], []
        for original in records:
            r = dict(original)
            kind = r.pop('kind')
            if kind == 'cash_entitlement':
                validate_entitlement(r)
            else:
                evidence(r)
            if kind == 'cash_entitlement':
                pass
            elif kind == 'cash':
                # Reuse the established cash-settlement validation and schema.
                observation = day(r['observation_date'])
                if r['known_at'] > observation:
                    raise ValueError('Cash terms were not known at disappearance')
                r = asdict(CashSettlement(**{**r, 'observation_date':max(observation, r['effective_date'])}))
                r['observation_date'] = observation
            elif kind in ('exchange', 'merger', 'code_change'):
                for field in ('observation_date', 'effective_date', 'known_at'):
                    day(r[field])
                if r['known_at'] >= r['observation_date'] or r['effective_date'] < r['observation_date']:
                    raise ValueError('Exchange terms must be public before disappearance')
                if not isfinite(r['ratio']) or r['ratio'] <= 0 or r['code'] == r['successor_code']:
                    raise ValueError('Invalid exchange ratio or successor')
                for field in ('delivery_date', 'tradable_date'):
                    if r.get(field) is not None and day(r[field]) < r['effective_date']:
                        raise ValueError('Delivery/trading cannot precede effectiveness')
                if r.get('tradable_date') and (not r.get('delivery_date') or r['tradable_date'] < r['delivery_date']):
                    raise ValueError('Trading requires verified delivery')
                if r.get('status') == 'verified' and (not r.get('delivery_date') or not r.get('tradable_date') or r.get('unconfirmed')):
                    raise ValueError('Verified exchange status requires complete delivery and trading conditions')
            elif kind == 'dividend':
                for field in ('ex_date', 'entitlement_known_at', 'amount_known_at', 'payment_date'):
                    day(r[field])
                if r['entitlement_known_at'] >= r['ex_date'] or r['payment_date'] < max(r['ex_date'], r['amount_known_at']):
                    raise ValueError('Invalid dividend availability dates')
                if r.get('share_basis') != 'pre_ex' or not isfinite(r['cash_per_share']) or r['cash_per_share'] < 0:
                    raise ValueError('Verified pre-ex share basis and amount required')
                self.dividends.append(r)
                continue
            elif kind == 'lot_change':
                day(r['trading_date'])
                if any(type(r[n]) is not int or r[n] <= 0 for n in ('old_lot', 'new_lot')):
                    raise ValueError('Invalid documented lot change')
                self.lot_changes.append(r)
                continue
            elif kind == 'lot':
                for field in ('start', 'known_at'):
                    day(r[field])
                if r.get('end') and day(r['end']) < r['start']:
                    raise ValueError('Invalid lot period')
                if type(r['lot']) is not int or r['lot'] <= 0:
                    raise ValueError('Invalid historical lot')
                self.lots.append(r)
                continue
            else:
                raise ValueError('Unsupported corporate event kind')
            r['kind'] = kind
            key = (r['code'], r['observation_date'])
            if key in self.actions:
                raise ValueError('Duplicate corporate event')
            self.actions[key] = r
        self.lots_by_code, self.changes_by_code = {}, {}
        for record in self.lots:
            self.lots_by_code.setdefault(record['code'], []).append(record)
        for record in self.lot_changes:
            self.changes_by_code.setdefault(record['code'], []).append(record)
        for records_for_code in self.changes_by_code.values():
            records_for_code.sort(key=lambda r:r['trading_date'])
        keys = [(r['code'], r['ex_date']) for r in self.dividends]
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate dividend entitlement')

    def missing(self, code, when):
        r = self.actions.get((code, str(when)))
        if r is None or r['kind'] != 'cash' or r['effective_date'] > str(when):
            return None
        return CashSettlement(**{k: v for k, v in r.items() if k != 'kind'})

    def cash(self, record):
        r = {k:v for k,v in record.items() if k != 'kind'}
        r['observation_date'] = max(r['observation_date'], r['effective_date'])
        return CashSettlement(**r)

    def lot(self, code, trading_day, information_day, unknown='exclude'):
        candidates = [r for r in self.lots_by_code.get(code, []) if r['start'] <= trading_day
                      and (not r.get('end') or trading_day <= r['end']) and r['known_at'] <= information_day]
        if len(candidates) > 1:
            raise ValueError('Overlapping historical lot evidence')
        if candidates:
            return candidates[0]['lot'], 'verified_issuer_history'
        # Nationwide ordinary domestic share rule; historical constituent lots before this are unknown.
        if trading_day >= '2018-10-01' and information_day >= '2018-09-28':
            return 100, 'verified_nationwide_rule'
        changes = self.changes_by_code.get(code, [])
        observed = [r for r in changes if r['trading_date'] <= information_day]
        if observed:
            return observed[-1]['new_lot'], 'verified_observed_postchange_rule'
        if changes and unknown == 'assume100':
            return changes[0]['old_lot'], 'inferred_prechange_unit_start_unverified'
        return (100, 'assumed_100_unverified_history') if unknown == 'assume100' else (None, 'unknown_history')
