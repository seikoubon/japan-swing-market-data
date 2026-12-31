"""Synthetic tests, with no paper ledger or market access."""

from pathlib import Path

import pytest


@pytest.fixture()
def terms(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "paper/japan-swing-ai-research/scripts"))
    import paper_conditions

    return paper_conditions


def test_closure(terms):
    days = ["2027-01-08", "2027-01-12", "2027-01-13"]
    assert terms.next_session(days[0], days) == days[1]
    assert terms.next_session("2027-01-10", days) is None
    with pytest.raises(ValueError):
        terms.next_session(days[-1], days)


def test_unit_reset(terms, tmp_path, monkeypatch):
    import json

    receipt = tmp_path / "events.json"
    day, target = "2027-01-08", "2027-01-12"
    receipt.write_text(
        json.dumps(
            dict(
                day=day,
                target=target,
                version="sample",
                events={"11110": ["併合"], "11120": ["配当"], "11130": ["停止・再開未確認"]},
            )
        )
    )
    monkeypatch.setenv("PAPER_OUTLOOK", str(receipt))
    ticket = dict(orders=[dict(code=c, rank=i) for i, c in enumerate(["11110", "11120", "11130"], 1)])
    terms.guard(ticket, day, "2027-01-13")
    assert len(ticket["orders"]) == 3
    terms.guard(ticket, day, target)
    assert ticket["orders"] == [dict(code="11120", rank=2)]
    assert [r["rank"] for r in ticket["withheld"]] == [1, 3]


def test_unpriced_action(terms):
    day, target = "2027-01-08", "2027-01-12"
    event = dict(kind="分割", code="11110", effective=target, record="2027-01-13")
    evidence = dict(
        rights=dict(status="ok", data=dict(through="2027-01-22", rows=[event])),
        news=dict(status="empty", data=[]),
        halts=dict(status="empty", data=[]),
        limits=dict(status="empty", data={}),
        ratios=dict(status="failed"),
    )
    b = dict(day=day, sha256="sample", complete=True, available=day + "T19:34:00+09:00", evidence=evidence)
    quote = dict(close=2000, domestic=True, name="test")
    assert not terms.assess(b, target, "11110", quote)["confirmed"]
    evidence["ratios"] = dict(data={"2027-01-13": {"11110": dict(lot=100, ratio="2")}})
    assert terms.assess(b, target, "11110", quote)["reference"] == 1000
    event["kind"] = "併合"
    assert not terms.assess(b, target, "11110", quote)["confirmed"]
    assert not terms.assess(None, target, "11110", quote)["confirmed"]
