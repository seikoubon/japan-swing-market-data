"""Extend locally synchronized sessions through a verified JPX calendar interval for morning orders."""
from datetime import date,timedelta
# Cash equity holidays checked against JPX's 2026 list. Only this interval is asserted.
SOURCE="https://www.jpx.co.jp/corporate/about-jpx/calendar/index.html"
def extended(actual):
    start=date.fromisoformat(actual[-1]);end=date(2026,12,31)
    if not date(2026,11,18)<=start<end:return list(actual)
    x=start+timedelta(days=1);out=list(actual)
    while x<=end:
        if x.weekday()<5 and x not in (date(2026,11,23),date(2026,12,31)):out.append(x.isoformat())
        x+=timedelta(days=1)
    return out

