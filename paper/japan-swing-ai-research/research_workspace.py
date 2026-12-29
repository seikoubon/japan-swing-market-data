"""Per-connection disk space for disposable DuckDB spill files."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


@contextmanager
def temporary_duckdb(database=":memory:", *, read_only=False, **config):
    with TemporaryDirectory(prefix="swing-duckdb-") as work:
        with duckdb.connect(
            str(database),
            read_only=read_only,
            config={**config, "temp_directory": str(Path(work) / "spill")},
        ) as connection:
            yield connection
