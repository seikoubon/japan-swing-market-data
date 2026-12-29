"""Separately evidenced consideration, recognition and cash availability for non-tender holders."""

from datetime import date
from math import isfinite


def validate_entitlement(r):
    """A verified amount is not proof of receipt. Future facts cannot backdate recognition."""
    if not r.get("source_url", "").startswith("https://"):
        raise ValueError("Primary evidence is required")
    for key in ("observation_date", "effective_date", "amount_known_at", "event_known_at"):
        date.fromisoformat(r[key])
    if r["effective_date"] < r["observation_date"]:
        raise ValueError("Entitlement effective date precedes observed disappearance")
    if r["consideration_basis"] not in ("compulsory_sale", "consolidation_fraction"):
        raise ValueError("Tender offer price alone is not compulsory settlement consideration")
    if r["share_basis"] != "pre_event" or not isfinite(r["cash_per_share"]) or r["cash_per_share"] < 0:
        raise ValueError("Verified pre-event share consideration required")
    if r["status"] not in ("partial", "verified") or r.get("amount_verified") is not True:
        raise ValueError("Only independently verified consideration may be recognized")
    if r["consideration_basis"] == "consolidation_fraction" and (
        type(r.get("consolidation_denominator")) is not int or r["consolidation_denominator"] <= 1
    ):
        raise ValueError("Fraction settlement requires the actual consolidation denominator")
    for key in ("payment_start_date", "announced_bank_transfer_date", "receipt_date", "receipt_known_at"):
        if r.get(key) is not None:
            date.fromisoformat(r[key])
            if r[key] < r["effective_date"]:
                raise ValueError("Payment/receipt evidence predates effectiveness")
    if r.get("receipt_date"):
        if not r.get("receipt_source_url", "").startswith("https://") or not r.get("receipt_known_at"):
            raise ValueError("Actual receipt requires independently dated evidence")
        if r["receipt_date"] < r["amount_known_at"]:
            raise ValueError("Consideration recognition must precede receipt")
    if r["status"] == "verified" and (not r.get("receipt_date") or r.get("unconfirmed")):
        raise ValueError("Verified status requires complete receipt conditions")
    if r.get("announced_bank_transfer_date"):
        if not r.get("payment_source_url", "").startswith("https://") or not r.get("payment_known_at"):
            raise ValueError("Bank transfer model requires a dated primary payment notice")
        date.fromisoformat(r["payment_known_at"])
        if r["payment_known_at"] > r["announced_bank_transfer_date"]:
            raise ValueError("Do not backdate model cash using a later payment announcement")
    return r


def receipt_terms(r, policy):
    if r.get("receipt_date"):
        return max(r["receipt_date"], r["receipt_known_at"]), "verified_receipt"
    if policy == "announced_bank_transfer" and r.get("announced_bank_transfer_date"):
        return r["announced_bank_transfer_date"], "MODELED_registered_bank_transfer_close"
    return None, "receipt_unverified_cash_locked"


def asset_components(cash, positions, claims):
    """Disjoint reference values; unknown dividends are unpriced, never claimed to be zero."""
    a = {
        "available_cash": cash,
        "market_tradable_shares_reference": 0.0,
        "confirmed_unreceived_cash_claims": 0.0,
        "exchange_delivery_pending_reference": 0.0,
        "unpriced_restricted_assets_reference": 0.0,
        "confirmed_dividend_claims": 0.0,
        "unconfirmed_dividend_claims_value": None,
        "known_unpriced_dividend_claims_count": 0,
        "dividend_coverage_complete": False,
    }
    for p in positions.values():
        value = p["shares"] * p["mark"]
        locked = value if p.get("restricted") else p.get("odd_shares", 0) * p["mark"]
        key = (
            "exchange_delivery_pending_reference"
            if p.get("converted") and p.get("restricted")
            else "unpriced_restricted_assets_reference"
        )
        a[key] += locked
        a["market_tradable_shares_reference"] += value - locked
    for c in claims:
        if c["kind"] == "dividend":
            a["confirmed_dividend_claims"] += c.get("amount", 0)
            a["known_unpriced_dividend_claims_count"] += int(not c["recognized"])
        else:
            a["confirmed_unreceived_cash_claims"] += c.get("amount", 0)
    a["priced_reference_total"] = sum(
        a[k]
        for k in (
            "available_cash",
            "market_tradable_shares_reference",
            "confirmed_unreceived_cash_claims",
            "exchange_delivery_pending_reference",
            "unpriced_restricted_assets_reference",
            "confirmed_dividend_claims",
        )
    )
    return a
