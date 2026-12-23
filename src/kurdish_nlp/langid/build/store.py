"""Disk-backed SQLite work store for multi-million-record builds.

Only compact per-record attributes, keys and byte offsets are stored; text and
full provenance stay in the verified source files and are re-read by offset for
the (much smaller) set of exported records. After ingestion the table is
rewritten in byte-wise record-ID order so that ``ord`` (the row ID) is an
input-order-independent rank.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

COLUMNS = (
    "record_id",
    "family",
    "source_id",
    "label",
    "source_label",
    "domain",
    "license",
    "doc",
    "source_split",
    "original_split",
    "contributor",
    "variety",
    "script",
    "flags",
    "n_chars",
    "n_tokens",
    "n_letters",
    "exact",
    "loose",
    "loose_tokens",
    "file_index",
    "canon_offset",
    "prov_offset",
    "rkey",
    "ingest_reasons",
    "review",
)
_DEFINITIONS = """
    record_id TEXT NOT NULL, family TEXT NOT NULL, source_id TEXT NOT NULL,
    label TEXT NOT NULL, source_label TEXT NOT NULL, domain TEXT NOT NULL,
    license TEXT NOT NULL, doc TEXT NOT NULL, source_split TEXT NOT NULL,
    original_split TEXT, contributor TEXT, variety TEXT, script TEXT NOT NULL,
    flags TEXT NOT NULL, n_chars INTEGER NOT NULL, n_tokens INTEGER NOT NULL,
    n_letters INTEGER NOT NULL, exact BLOB NOT NULL, loose BLOB,
    loose_tokens INTEGER NOT NULL, file_index INTEGER NOT NULL,
    canon_offset INTEGER NOT NULL, prov_offset INTEGER NOT NULL,
    rkey INTEGER NOT NULL, ingest_reasons TEXT, review TEXT NOT NULL
"""


class DuplicateRecordIdError(ValueError):
    """Raised when two sources emit the same canonical record ID."""


class WorkStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.connection = sqlite3.connect(path, isolation_level=None)
        for pragma in (
            "PRAGMA journal_mode=OFF",
            "PRAGMA synchronous=OFF",
            "PRAGMA temp_store=FILE",
            "PRAGMA cache_size=-262144",
            "PRAGMA locking_mode=EXCLUSIVE",
        ):
            self.connection.execute(pragma)
        self.connection.execute(f"CREATE TABLE staging ({_DEFINITIONS})")
        self.connection.execute(
            "CREATE TABLE benchmark_matches (record_id TEXT NOT NULL, benchmark_id TEXT NOT NULL,"
            " benchmark_record_id TEXT NOT NULL, match_type TEXT NOT NULL, score REAL)"
        )
        self.connection.execute(
            "CREATE TABLE sentences (record_id TEXT NOT NULL, sentence_key BLOB NOT NULL)"
        )
        self.connection.execute("BEGIN")
        self._insert = f"INSERT INTO staging ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})"
        self.finalized = False

    def insert(self, rows: Sequence[tuple[Any, ...]]) -> None:
        self.connection.executemany(self._insert, rows)

    def insert_matches(self, rows: Sequence[tuple[Any, ...]]) -> None:
        self.connection.executemany(
            "INSERT INTO benchmark_matches VALUES (?,?,?,?,?)", rows
        )

    def insert_sentences(self, rows: Sequence[tuple[str, bytes]]) -> None:
        self.connection.executemany("INSERT INTO sentences VALUES (?,?)", rows)

    def finalize(self) -> int:
        """Rewrite rows in record-ID order; ``ord`` = row ID - 1. Returns count."""

        connection = self.connection
        connection.execute(
            f"CREATE TABLE records (ord INTEGER PRIMARY KEY, {_DEFINITIONS}, UNIQUE(record_id))"
        )
        try:
            connection.execute(
                f"INSERT INTO records (ord, {','.join(COLUMNS)}) "
                f"SELECT ROW_NUMBER() OVER (ORDER BY record_id) - 1, {','.join(COLUMNS)} "
                "FROM staging ORDER BY record_id"
            )
        except sqlite3.IntegrityError as error:
            duplicate = connection.execute(
                "SELECT record_id FROM staging GROUP BY record_id HAVING COUNT(*) > 1 LIMIT 1"
            ).fetchone()
            raise DuplicateRecordIdError(
                f"record ID emitted by more than one input row: {duplicate[0] if duplicate else '?'}"
            ) from error
        connection.execute("DROP TABLE staging")
        connection.execute("COMMIT")
        connection.execute("CREATE INDEX records_loose ON records(loose, ord)")
        connection.execute("CREATE INDEX records_doc ON records(doc, ord)")
        connection.execute(
            "CREATE INDEX records_label_source ON records(label, source_id, ord)"
        )
        connection.execute("CREATE INDEX sentences_key ON sentences(sentence_key)")
        self.finalized = True
        return self.count()

    def count(self) -> int:
        return self.connection.execute("SELECT COUNT(*) FROM records").fetchone()[0]

    def query(
        self, sql: str, parameters: Sequence[Any] = ()
    ) -> Iterator[tuple[Any, ...]]:
        cursor = self.connection.execute(sql, parameters)
        while True:
            rows = cursor.fetchmany(10_000)
            if not rows:
                return
            yield from rows

    def rows_for(
        self, ords: Iterable[int], columns: Sequence[str]
    ) -> dict[int, tuple[Any, ...]]:
        """Fetch selected columns for a set of ``ord`` values."""

        wanted = sorted(set(ords))
        result: dict[int, tuple[Any, ...]] = {}
        selection = ",".join(("ord", *columns))
        for start in range(0, len(wanted), 900):
            chunk = wanted[start : start + 900]
            placeholders = ",".join("?" * len(chunk))
            for row in self.connection.execute(
                f"SELECT {selection} FROM records WHERE ord IN ({placeholders})", chunk
            ):
                result[row[0]] = row[1:]
        return result

    def size_bytes(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    def close(self) -> None:
        self.connection.close()
