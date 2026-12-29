"""Lossless, versioned column selection. Original market hashes never change."""
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from .lake import digest

ROOT = "paper-market/columns"
GENERATOR = digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
PATH = re.compile(r"clean/(master|prices|valuation)/(\d{4}-(?:0[1-9]|1[012]))\.parquet")
HEX = re.compile("[a-f0-9]{64}")
MASTER = "CoName CoNameEn Code Date Mkt MktNm Mrgn MrgnNm ProdCat S17 S17Nm S33 S33Nm ScaleCat _observed_at"
PRICES = "AdjFactor C Code Date ExRT H L LL MktCap O UL Va Vo "
COLUMNS = {
    "master": [MASTER.split()],
    "prices": [(PRICES + suffix).split() for suffix in (
        "_observed_at", "_mktcap_observed_at _mktcap_row_hash _observed_at"
    )],
    "valuation": [["Date", "Code", "MktCap", "PBR"]],
}


def eligible(path):
    match = PATH.fullmatch(path)
    return bool(match and (match[1] == "valuation" or match[2] <= "2023-12"))


def _sha(value):
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ValueError("Invalid column object digest")
    return value


def key(sha):
    return f"{ROOT}/{_sha(sha)}.parquet"


def valid(path, sha, entry, detail):
    if not eligible(path) or not isinstance(entry, dict):
        return False
    return (
        set(entry) == {"columns", "source_sha256", "rows", "size", "sha256"}
        and entry["columns"] in COLUMNS[path.split("/")[1]]
        and entry["source_sha256"] == sha
        and type(entry["rows"]) is int and entry["rows"] == detail["rows"] >= 0
        and type(entry["size"]) is int and 0 < entry["size"] < detail["size"]
        and isinstance(entry["sha256"], str) and HEX.fullmatch(entry["sha256"]) is not None
        and entry["sha256"] != sha
    )


def project(path, sha, raw, detail):
    """Return one checked descriptor and its Parquet bytes, preserving row order and types."""
    if not eligible(path) or len(raw) != detail["size"] or digest(raw) != _sha(sha):
        raise ValueError("Invalid projection source")
    name = path.split("/")[1]
    source = pq.read_table(pa.BufferReader(raw), use_threads=False)
    if source.num_rows != detail["rows"] or len(set(source.column_names)) != source.num_columns:
        raise ValueError("Invalid projection input")
    keep = COLUMNS[name][0] if name == "valuation" else [
        col for col in source.column_names if col != "_row_hash"
    ]
    if (keep not in COLUMNS[name] or not set(keep) <= set(source.column_names)
            or name != "valuation" and "_row_hash" not in source.column_names):
        raise ValueError("Unknown projected schema")
    selected = source.select(keep).replace_schema_metadata(None)
    sink = pa.BufferOutputStream()
    pq.write_table(selected, sink, compression="zstd", compression_level=5)
    body = sink.getvalue().to_pybytes()
    restored = pq.read_table(pa.BufferReader(body), use_threads=False)
    if not restored.equals(selected, check_metadata=True):
        raise ValueError("Projection changed values")
    record = dict(source_sha256=sha, columns=keep, rows=selected.num_rows, sha256=digest(body), size=len(body))
    if not valid(path, sha, record, detail):
        raise ValueError("Invalid projected output")
    return record, body


def manifest(market, mapping):
    return dict(version=1, generator=GENERATOR, market_sha256=_sha(market), files=mapping)
