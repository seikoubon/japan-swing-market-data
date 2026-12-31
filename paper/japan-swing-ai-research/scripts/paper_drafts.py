"""Input versions and atomic storage for unconfirmed paper candidates."""

from datetime import date, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

from r2_cache import canonical, metadata, publish


# Earlier closed ledgers retain the policy in force on their trading day.
REFERENCE_START = "2026-12-11"
REFERENCE_STATUS = "事後補算（参考値）"


def reconstruction(day, decision):
    return {"decision": decision, "note": f"{REFERENCE_STATUS}。{decision}までの市場情報と"
            f"当時の売買条件から注文を復元し、{day}の日足で理論約定を判定。"}


def tomorrow(today, sessions):
    day = (date.fromisoformat(today) + timedelta(days=1)).isoformat()
    return day if day in sessions else None


def follows_market_closure(previous_session, day):
    return (date.fromisoformat(day) - date.fromisoformat(previous_session)).days > 1


from contextvars import ContextVar
from contextlib import contextmanager
from paper_conditions import next_session

EARLY=False
boundary=ContextVar("paper_boundary",default=None)


@contextmanager
def market_evening(previous,calendar):
    target=next_session(previous,calendar)
    token=boundary.set((previous,target))
    try:
        yield target
    finally:
        boundary.reset(token)


def confirmation_window(day, stamp, *, overnight=False, start="00:00", decision=None):
    if overnight:
        today=stamp.date().isoformat()
        if decision and decision==today<day and stamp.hour==20:
            return True
        return (stamp.hour>=20 and tomorrow(today,(day,))==day or
                EARLY and stamp.hour==20 and boundary.get()==(today,day))
    return (datetime.fromisoformat(f"{day}T{start}:00+09:00") <= stamp
            < datetime.fromisoformat(f"{day}T09:00:00+09:00"))


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


def partitions(pins, groups, first, last):
    return {
        path: digest for path, digest in pins.items()
        if path.startswith(tuple(f"clean/{group}/" for group in groups))
        and first[:7] <= Path(path).stem <= last[:7]
    }


def local_versions(root, pins):
    return {path: [digest, metadata(root / path)] for path, digest in pins.items()}


def load_draft(path, key):
    """Use a draft only when both its inputs and its stored result match."""
    try:
        draft = json.loads(path.read_bytes())
        return draft["payload"] if draft["key"] == key and fingerprint(draft["payload"]) == draft["sha256"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_draft(path, key, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(payload, default=lambda item: item.item(), allow_nan=False))
    publish(path, {"key": key, "sha256": fingerprint(payload), "payload": payload})
