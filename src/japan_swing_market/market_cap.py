"""Explicit, same-session Japanese-equity market capitalization in yen."""

from math import isfinite
from statistics import median

THRESHOLDS_YEN = (10_000_000_000, 100_000_000_000, 1_000_000_000_000)
DEFINITIONS = {"listed": "market_cap_listed_yen", "net": "market_cap_net_yen"}
REFERENCE_CODES = ("94320", "83060", "72030", "67580", "68570")
MILLION_YEN = 1_000_000


def valid_million(value):
    try:
        value = float(value) * MILLION_YEN
    except (TypeError, ValueError, OverflowError):
        return False
    return isfinite(value) and value > 0


def yen(field):
    source = f"try_cast({field} AS DOUBLE)"
    scaled = f"({source} * {MILLION_YEN})"
    return f"CASE WHEN isfinite({scaled}) AND {source}>0 THEN {scaled} END"


def bucket(field):
    low, middle, high = THRESHOLDS_YEN
    return f"""CASE WHEN {field} >= {high} THEN 4 WHEN {field} >= {middle} THEN 3
        WHEN {field} >= {low} THEN 2 WHEN {field} > 0 THEN 1 ELSE 0 END"""


def select_candidates(rankings, caps, *, definition, minimum_yen, unavailable=False):
    """Filter in original order. An unavailable definition explicitly blocks new entries."""
    if definition == "unrestricted":
        return rankings, "ready"
    if definition not in DEFINITIONS:
        raise ValueError(f"Unknown market capitalization definition: {definition}")
    if unavailable or not any(value is not None and isfinite(value) and value > 0 for value in caps.values()):
        return {name: [] for name in rankings}, "market_cap_unavailable"
    return {
        name: [
            row
            for row in rows
            if caps.get(row[0]) is not None and isfinite(caps[row[0]]) and caps[row[0]] >= minimum_yen
        ]
        for name, rows in rankings.items()
    }, "ready"


def install_view(con, *, valuation):
    price_columns = {r[0] for r in con.execute("DESCRIBE prices").fetchall()}
    valuation_columns = {r[0] for r in con.execute("DESCRIBE valuation").fetchall()} if valuation else set()
    listed = yen("p.MktCap") if "MktCap" in price_columns else "NULL::DOUBLE"
    net = yen("v.MktCap") if "MktCap" in valuation_columns else "NULL::DOUBLE"
    join = "LEFT JOIN valuation v ON p.Date=v.Date AND p.Code=v.Code" if "MktCap" in valuation_columns else ""
    con.execute(f"""CREATE VIEW market_caps AS SELECT p.Date,p.Code,
        {listed} AS market_cap_listed_yen, {net} AS market_cap_net_yen
        FROM prices p {join}""")


def health(con, first, last, *, universe):
    """Check a narrow recent window. Historical validation is kept offline."""
    source = "market_caps JOIN universe USING(Date,Code)" if universe else "market_caps"
    days = {}
    for definition, column in DEFINITIONS.items():
        bands = con.execute(
            f"""SELECT Date,{bucket(column)} AS band,count(*) AS n,
            count(*) FILTER (WHERE Code IN ({",".join("?" for _ in REFERENCE_CODES)}) AND
              ({column} IS NULL OR {column}<{THRESHOLDS_YEN[-1]})) AS large_missing_or_small
            FROM {source} WHERE Date BETWEEN ? AND ? GROUP BY Date,band ORDER BY Date,band""",
            [*REFERENCE_CODES, first, last],
        ).fetchall()
        counts = {}
        for day, band, count, reference in bands:
            row = counts.setdefault(str(day), {"buckets": [0] * 5, "large_missing_or_small": 0})
            row["buckets"][band] = count
            row["large_missing_or_small"] += reference
        days[definition] = counts
    return evaluate(days)


def evaluate(days):
    for definition, counts in days.items():
        previous = []
        for day, row in counts.items():
            missing, *valid = row["buckets"]
            total = missing + sum(valid)
            rate = missing / total
            baseline = median(previous[-10:]) if previous else None
            # Listed data is retired. All-missing is normal for that definition after the cutover.
            expected = definition == "net" or day < "2026-12-28"
            row.update(
                missing_rate=rate,
                reference_missing_or_small=bool(expected and row["large_missing_or_small"]),
                absent=bool(expected and not sum(valid)),
                concentrated=bool(sum(valid) >= 100 and max(valid) / sum(valid) >= 0.95),
                missing_rate_jump=bool(expected and len(previous) >= 3 and rate - baseline >= 0.05),
            )
            previous.append(rate)
    return days
