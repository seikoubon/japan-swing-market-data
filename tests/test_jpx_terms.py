from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from botocore.exceptions import ClientError

from japan_swing_market import jpx_terms as t

DAY = "2027-01-08"
RUN = dict(started_at=DAY + "T19:30:00+09:00", expected_session=DAY, end=DAY)


def test_disclosures():
    def sample(body):
        return (
            "日付(date),銘柄コード(code),ストップ情報種別(type of closing price),ストップ配分連続日(consecutive business date)\n"
            + body
        ).encode("cp932")

    assert t.limits(sample(""), DAY) == {}
    assert t.limits(sample("2027/1/8,1001,2,1"), DAY) == {"10010": [2, 1]}
    for raw in (sample("2027/1/7,1001,1,2"), b"", sample("2027/1/8,1001,0,2")):
        with pytest.raises((ValueError, StopIteration)):
            t.limits(raw, DAY)
    for raw in (b"", b"<html>service outage</html>"):
        result = t.collect(DAY, lambda _, document=raw: document)
        assert all(item["status"] == "failed" for item in result.values())
    assert t.ratios("sample,1001,100,1:2,2,test".encode())["10010"]["ratio"] == "2"
    with pytest.raises(ValueError):
        t.ratios(b"sample,1001,100,1:2,3,test")
    with pytest.raises(ValueError):
        t.stops("本日の売買停止情報不明過去の売買停止情報", DAY)


@pytest.mark.parametrize("failure", ["timeout", "http", "malformed", "save", "readback", "stale", "none"])
def test_isolation(monkeypatch, failure):
    source = b"market"
    pointer = dict(target=DAY, session=DAY, phase="evening", market_sha256=t.digest(source), sha256="x")
    objects = {"latest.json": source, "paper-market/evening/latest.json": t.canonical(pointer)}
    if failure == "stale":
        objects["latest.json"] = b"another"

    def get(storage, key):
        if key not in objects:
            raise ClientError({"Error": {"Code": "404"}}, "GetObject")
        if failure == "readback" and key.startswith(t.ROOT):
            return {}, b""
        return {}, objects[key]

    def put(storage, key, body):
        if failure == "save":
            raise OSError()
        objects[key] = body
        if get(storage, key)[1] != body:
            raise ValueError()

    monkeypatch.setattr(t, "get", get)
    monkeypatch.setattr(t, "create_checked", put)
    calls = []

    def request(req):
        calls.append(req.url.path)
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(503 if failure == "http" else 200, content=b"bad")

    client = httpx.Client(transport=httpx.MockTransport(request))
    monkeypatch.setattr(t.httpx, "Client", Mock(return_value=client))
    storage = SimpleNamespace()
    assert t.acquire(storage, dict(RUN, started_at=DAY + "T04:00:00+09:00"), client) is None
    assert t.acquire(storage, dict(RUN, expected_session="2027-01-07"), client) is None
    assert not calls
    assert t.scheduled(storage, RUN) is False
    assert len(calls) == len(set(calls)) <= 4
    if failure not in ("readback", "save", "stale"):
        assert t.acquire(storage, RUN, client) is False
        assert len(calls) == 4
    assert objects["paper-market/evening/latest.json"] == t.canonical(pointer)
