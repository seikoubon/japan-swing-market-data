"""In-memory synthetic responses. No credentials or cloud writes."""

import gzip
import io
from datetime import UTC, datetime, timedelta

import pyarrow.parquet as pq
import pytest

from japan_swing_market.delta import changes, delivery, history, observations, restore, semantic_hash
from japan_swing_market.lake import canonical, digest, normalize, table
from japan_swing_market.catalog import DATASETS


class Archive:
    def __init__(self, name, month):
        self.bucket, self.s3, self.name, self.month = "fake", self, name, month
        self.db, self.clean, self.version = {}, {}, None

    @staticmethod
    def key(s):
        return s

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.db[Key])}

    def put(self, data):
        sha = digest(data)
        self.db[f"blobs/{sha}"] = data
        return sha

    def request(self, records, stamp, status="applied", *, bulk=False, missing=0):
        rows = normalize(self.name, records, stamp.isoformat())
        body = canonical({"data": records})
        ext = "json"
        if bulk:
            text = (
                ",".join(records[0]) + "\n" + "".join(",".join(map(str, r.values())) + "\n" for r in records)
            )
            body, ext = gzip.compress(text.encode(), mtime=0), "csv-gzip"
        sha = self.put(gzip.compress(body, mtime=0))
        return dict(
            dataset=self.name,
            scope=sorted({str(r[DATASETS[self.name].date]) for r in rows}),
            codes=None,
            raw=[f"raw/{self.name}/{digest(body)}.{ext}.gz"],
            raw_sha256=[sha],
            started_at=stamp.isoformat(),
            saved_at=stamp.isoformat(),
            status=status,
            normalized_sha256=semantic_hash(self.name, rows),
            missing_keys=missing,
            received_at=None if status == "reused" else stamp.isoformat(),
        )

    def save(self, rows, stamp, receipts, state="published"):
        path = f"clean/{self.name}/{self.month}.parquet"
        parts = {}
        if rows is not None:
            out = io.BytesIO()
            pq.write_table(
                table(self.name, normalize(self.name, rows, stamp.isoformat())), out, compression="zstd"
            )
            parts[path] = {"before": self.clean.get(path), "after": self.put(out.getvalue())}
            self.clean[path] = parts[path]["after"]
        data = dict(
            schema=1,
            baseline=self.version is None,
            state="baseline" if not self.version else state,
            recorded_at=stamp.isoformat(),
            receipts=receipts,
            changes=parts,
            parent=self.version,
            clean_sha256=digest(canonical(self.clean)),
        )
        self.version = self.put(gzip.compress(canonical(data), mtime=0))
        self.db["latest.json"] = canonical({"history": self.version, "files": self.clean})
        return self.version

    def read(self, **kwargs):
        return restore(self, self.name, self.month, **kwargs)


T = datetime(2026, 11, 20, 10, tzinfo=UTC)
D = timedelta(hours=1)
M = dict(Date="2026-11-19", Code="11110", PubDate="2026-11-20", LongVol="100")
N = dict(M, PubDate="2026-11-23")
P = dict(M, LongVol="200")


@pytest.mark.parametrize("name", list(DATASETS))
def test_all_keys(name):
    row = dict.fromkeys(DATASETS[name].keys, "key")
    assert changes(name, [], [row])[0]["kinds"] == ["new"]
    assert changes(name, [row], [dict(row, _observed_at="later")]) == []
    assert semantic_hash(name, [row]) == semantic_hash(name, [dict(row, _observed_at="later")])


def test_types():
    assert changes("margin", [M], [N])[0]["kinds"] == ["publication"]
    assert changes("margin", [M], [P])[0]["kinds"] == ["numeric"]
    assert changes("margin", [M], [M], stage="final")[0]["kinds"] == ["final", "identical"]
    assert changes("margin", [], [M], stage="preliminary")[0]["kinds"] == ["new", "preliminary"]
    missing = changes("margin", [M], [])[0]
    assert missing["kinds"] == ["missing_unconfirmed"]
    assert changes("margin", [M], [], deletions=[missing["key"]])[0]["kinds"] == ["deleted"]
    assert changes("master", [M], [dict(M, Mkt="X")])[0]["kinds"] == ["column_added", "master"]
    px = changes("prices", [dict(M, AdjFactor=1)], [dict(M, AdjFactor=0.5)])[0]
    assert px["kinds"] == ["factor", "numeric"]
    assert changes("margin", [dict(M, LongVol=None)], [M])[0]["kinds"] == ["filled"]
    assert changes("margin", [M], [dict(M, LongVol=None)])[0]["kinds"] == ["became_null"]
    assert changes("margin", [dict(M, Other=None)], [M])[0]["kinds"] == ["column_removed"]
    with pytest.raises(ValueError):
        changes("margin", [], [M, N])
    with pytest.raises(ValueError):
        semantic_hash("margin", [dict(M, LongVol=float("nan"))])


def test_transport():
    a, b = b"x,y\n1,2\n", b"y,x\n2,1\n"
    c = gzip.compress(a, mtime=0)
    assert delivery(c, c) == "identical"
    assert delivery(c, gzip.compress(a, mtime=1)) == "compression_only"
    assert delivery(c, gzip.compress(b)) == "column_order"
    assert delivery(c, gzip.compress(b"x,y\n")) == "empty"
    assert delivery(c, gzip.compress(b"x,y\n2,3\n")) == "compare_values"
    with pytest.raises(OSError):
        delivery(c, b"broken")
    assert semantic_hash("margin", [M, N]) == semantic_hash("margin", [N, dict(reversed(list(M.items())))])


def test_cutoff_and_chain():
    a = Archive("margin", "2026-11")
    base = a.save([P], T, [])
    first = a.save([N], T + 3 * D, [a.request([M], T + D), a.request([N], T + 2 * D, bulk=True)])
    a.save([M], T + 5 * D, [a.request([M], T + 4 * D)])
    assert len(list(history(a, a.name, a.month))) == 3
    assert len(list(observations(a, a.name, a.month))) == 4
    assert a.read(mode="version", version=base)[0]["LongVol"] == 200
    assert a.read(mode="version", version=first)[0]["PubDate"].day == 23
    assert a.read()[0]["PubDate"].day == 20
    assert a.read(mode="first")[0]["LongVol"] == 100
    assert a.read(mode="receipt", cutoff=T + D)[0]["LongVol"] == 200
    assert a.read(mode="receipt", cutoff=T + 2 * D)[0]["PubDate"].day == 20
    assert a.read(mode="receipt", cutoff=T + 4 * D)[0]["PubDate"].day == 23
    assert a.read(mode="receipt", cutoff=T + 6 * D)[0]["PubDate"].day == 20

    def when(name, row, rev):
        return datetime.fromisoformat(rev["receipt"]["received_at"]) - D if rev["receipt"] else None

    assert a.read(mode="public", public=when, cutoff=T + 2 * D)[0]["PubDate"].day == 23
    with pytest.raises(LookupError):
        a.read(mode="receipt", cutoff=T)
    with pytest.raises(ValueError):
        a.read(mode="receipt", cutoff=datetime(2026, 11, 21))
    with pytest.raises(ValueError):
        a.read(mode="public", cutoff=T)
    with pytest.raises(LookupError):
        a.read(mode="version", version="bad")
    with pytest.raises(ValueError):
        a.read(mode="public", cutoff=T + D, public=lambda *_: T)


def test_initial_and_reused():
    a = Archive("margin", "2026-11")
    a.save([P], T + D, [])
    a.save([M], T + 2 * D, [a.request([M], T)])
    assert a.read(mode="receipt", cutoff=T + 3 * D)[0]["LongVol"] == 100
    a.save([N], T + 4 * D, [a.request([N], T + 3 * D, "reused")])
    assert a.read(mode="first")[0]["PubDate"].day == 20
    assert a.read(mode="receipt", cutoff=T + 3 * D)[0]["PubDate"].day == 20
    assert a.read(mode="receipt", cutoff=T + 4 * D)[0]["PubDate"].day == 23


def test_pending_failure_and_missing():
    a = Archive("margin", "2026-11")
    a.save([M], T, [])
    a.save([N], T + 2 * D, [a.request([N], T + D, "failed")], "pending")
    assert a.read()[0]["PubDate"].day == 20
    assert a.read(mode="receipt", cutoff=T + 3 * D)[0]["PubDate"].day == 20
    with pytest.raises(ValueError):
        a.read(mode="version", version=a.version)
    a.save([P], T + 4 * D, [a.request([P], T + 3 * D, missing=1)])
    with pytest.raises(ValueError):
        a.read()
    with pytest.raises(ValueError):
        a.read(mode="receipt", cutoff=T + 5 * D)


@pytest.mark.parametrize("damage", ["blob", "raw", "normalized", "clean"])
def test_corruption(damage):
    a = Archive("margin", "2026-11")
    a.save([M], T, [])
    req = a.request([N], T + D)
    if damage == "normalized":
        req["normalized_sha256"] = "0" * 64
    a.save([N], T + 2 * D, [req])
    victim = {"raw": req["raw_sha256"][0], "blob": a.version, "clean": next(iter(a.clean.values()))}
    if damage in victim:
        a.db["blobs/" + victim[damage]] = b"broken"
    with pytest.raises(ValueError):
        if damage in {"raw", "normalized"}:
            a.read(mode="receipt", cutoff=T + 3 * D)
        else:
            a.read()
    if damage in {"raw", "normalized"}:
        assert a.read(mode="receipt", cutoff=T + D)[0]["PubDate"].day == 20


def test_checkpoint_recovered_without_more_changes():
    a = Archive("margin", "2026-11")
    a.save([M], T, [])
    a.save([N], T + 2 * D, [a.request([N], T + D)], "pending")
    with pytest.raises(ValueError):
        a.read(mode="receipt", cutoff=T + 4 * D)
    a.save(None, T + 3 * D, [])
    assert a.read()[0]["PubDate"].day == 23
    with pytest.raises(ValueError):
        a.read(mode="receipt", cutoff=T + 3 * D)
    assert a.read(mode="receipt", cutoff=T + 4 * D)[0]["PubDate"].day == 23
