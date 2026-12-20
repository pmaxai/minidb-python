"""PEP 249 (DB-API 2.0) driver for minidb.

    import pyminidb.dbapi as minidb
    con = minidb.connect("shop.db")
    cur = con.cursor()
    cur.execute("INSERT INTO users (name) VALUES (?)", ["Anna"])
    con.commit()

Like Python's sqlite3, a transaction starts by itself before the first statement that changes
something (unless `autocommit=True`), and `commit()` / `rollback()` end it.
"""
from __future__ import annotations

import datetime as _dt
import os
import time as _time
import weakref
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from . import _sql
from ._process import Process
from .errors import (  # noqa: F401 - part of the PEP 249 module interface
    DatabaseError,
    DataError,
    Error,
    IntegrityError,
    InterfaceError,
    InternalError,
    NotSupportedError,
    OperationalError,
    ProgrammingError,
    Warning,
    from_minidb,
)

apilevel = "2.0"
threadsafety = 1  # threads may share the module, not connections
paramstyle = "qmark"  # `:name` with a mapping works too

# minidb follows SQLite's SQL and behaviour (SQLite 3.45 and later). SQLAlchemy's SQLite support
# reads this to decide which SQL it may use.
sqlite_version_info = (3, 45, 0)
sqlite_version = "3.45.0"

Date, Time, Timestamp = _dt.date, _dt.time, _dt.datetime
Binary = bytes


def DateFromTicks(ticks: float) -> _dt.date:  # noqa: N802 - PEP 249 name
    return _dt.date(*_time.localtime(ticks)[:3])


def TimeFromTicks(ticks: float) -> _dt.time:  # noqa: N802
    return _dt.time(*_time.localtime(ticks)[3:6])


def TimestampFromTicks(ticks: float) -> _dt.datetime:  # noqa: N802
    return _dt.datetime(*_time.localtime(ticks)[:6])


class _Type:
    def __init__(self, *names: str):
        self.names = names

    def __eq__(self, other: object) -> bool:
        return other in self.names

    def __hash__(self) -> int:
        return hash(self.names)


STRING = _Type("TEXT")
BINARY = _Type("BLOB")
NUMBER = _Type("INTEGER", "REAL")
DATETIME = _Type("TEXT")
ROWID = _Type("INTEGER")
VECTOR = _Type("VECTOR")

_READS = {"SELECT", "WITH", "VALUES", "EXPLAIN"}
_TX = {"BEGIN", "COMMIT", "END", "ROLLBACK"}
_BATCH_ROWS = 500          # rows per INSERT when executemany() combines them
_BATCH_CHARS = 2_000_000   # and at most about this much SQL per statement


def decode(value: Any) -> Any:
    """minidb JSON value → Python: vectors become lists of floats, blobs bytes."""
    if isinstance(value, dict):
        if "vector" in value:
            return [float(x) for x in value["vector"]]
        if "blob" in value:
            return bytes.fromhex(value["blob"])
    return value


def connect(database: str | os.PathLike | None = None, *, binary: str | os.PathLike | None = None,
            models: str | os.PathLike | None = None, branch: str | None = None,
            autocommit: bool = False, timeout: float | None = None) -> Connection:
    """Open a database file (created if missing), or an in-memory database when `database` is
    None or ":memory:". `binary` is the minidb program (default: $MINIDB_BIN, then the PATH);
    `models` the folder with the text models (default: `models/` next to the program);
    `branch` the branch to start on; `timeout` the seconds to wait for one statement."""
    return Connection(database, binary=binary, models=models, branch=branch, autocommit=autocommit,
                      timeout=timeout)


class Connection:
    # PEP 249 optional extension: exceptions as connection attributes
    Error, InterfaceError, DatabaseError, DataError = Error, InterfaceError, DatabaseError, DataError
    OperationalError, IntegrityError, InternalError = OperationalError, IntegrityError, InternalError
    ProgrammingError, NotSupportedError, Warning = ProgrammingError, NotSupportedError, Warning

    def __init__(self, database=None, *, binary=None, models=None, branch=None, autocommit=False, timeout=None):
        self.database = None if database in (None, "", ":memory:") else os.fspath(database)
        self._process = Process(self.database, binary=binary, branch=branch, models=models, timeout=timeout)
        self.autocommit = autocommit
        self.in_transaction = False
        self._pending_rowid: weakref.ReferenceType[Cursor] | None = None

    # -- PEP 249
    def cursor(self) -> Cursor:
        self._check_open()
        return Cursor(self)

    def commit(self) -> None:
        self._check_open()
        if self.in_transaction:
            self._run("COMMIT")

    def rollback(self) -> None:
        self._check_open()
        if self.in_transaction:
            self._run("ROLLBACK")

    def close(self) -> None:
        if self._process is None:
            return
        try:
            if self.in_transaction and not self._process.closed:
                self._run("ROLLBACK")
        except Error:
            pass
        finally:
            self._process.close()
            self._process = None

    # -- conveniences, as in sqlite3
    def execute(self, sql: str, parameters: Any = None) -> Cursor:
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Iterable[Any]) -> Cursor:
        return self.cursor().executemany(sql, seq_of_parameters)

    def executescript(self, script: str) -> Cursor:
        """Run several statements separated by `;`. Commits a pending transaction first, as sqlite3 does."""
        self.commit()
        cur = self.cursor()
        for statement in _sql.split_script(script):
            cur.execute(statement)
        return cur

    @property
    def closed(self) -> bool:
        return self._process is None

    def __enter__(self) -> Connection:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Like sqlite3: commit on success, roll back on an exception; the connection stays open.
        if self._process is None:
            return
        if exc_type is None:
            self.commit()
        else:
            self.rollback()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - never raise from __del__
            pass

    # -- internals
    def _check_open(self) -> None:
        if self._process is None:
            raise ProgrammingError("the connection is closed")

    def _run(self, statement: str) -> dict[str, Any]:
        """Send one statement and track transactions. Raises the matching exception on errors."""
        self._check_open()
        word = _sql.first_word(statement)
        answer = self._process.run(statement)
        if not answer.get("ok"):
            raise from_minidb(answer.get("error") or {}, statement)
        if word == "BEGIN":
            self.in_transaction = True
        elif word in ("COMMIT", "END", "ROLLBACK"):
            self.in_transaction = False
        return answer

    def _prepare(self, statement: str, cursor: Cursor) -> None:
        """Called before each statement: resolve another cursor's pending lastrowid, and start the
        implicit transaction if needed."""
        pending = self._pending_rowid() if self._pending_rowid else None
        if pending is not None and pending is not cursor:
            pending._resolve_lastrowid()
        self._pending_rowid = None
        word = _sql.first_word(statement)
        if (not self.autocommit and not self.in_transaction and word not in _READS and word not in _TX
                and not _is_branch_statement(statement)):
            self._run("BEGIN")


def _is_branch_statement(statement: str) -> bool:
    """CREATE / DROP / USE BRANCH: never started inside an implicit transaction."""
    words = statement.split(None, 2)
    return len(words) >= 2 and words[0].upper() in ("CREATE", "DROP", "USE") and words[1].upper() == "BRANCH"


class Cursor:
    def __init__(self, connection: Connection):
        self.connection = connection
        self.arraysize = 1
        self.description: tuple | None = None
        self.rowcount = -1
        self._rows: list[tuple] = []
        self._pos = 0
        self._closed = False
        self._lastrowid: int | None = None
        self._rowid_table: str | None = None

    # -- PEP 249
    def execute(self, operation: str, parameters: Sequence[Any] | Mapping[str, Any] | None = None) -> Cursor:
        self._check()
        sql = _sql.bind(operation, parameters)
        statement = _sql.single_statement(sql)
        self._reset()
        if statement is None:
            return self
        self.connection._prepare(statement, self)
        answer = self.connection._run(statement)
        self._take(answer, statement)
        return self

    def executemany(self, operation: str, seq_of_parameters: Iterable[Any]) -> Cursor:
        self._check()
        rows = list(seq_of_parameters)
        self._reset()
        if not rows:
            self.rowcount = 0
            return self
        group = _sql.values_group(operation)
        if group is None:
            total = 0
            for params in rows:
                self.execute(operation, params)
                total += max(self.rowcount, 0)
            self.rowcount = total
            return self
        # INSERT ... VALUES (...): send the rows in a few multi-row INSERTs
        head, row_sql = group
        total, batch, size = 0, [], 0
        for params in rows:
            text = _sql.bind(row_sql, params)
            if batch and (len(batch) >= _BATCH_ROWS or size + len(text) > _BATCH_CHARS):
                total += self._insert_batch(head, batch)
                batch, size = [], 0
            batch.append(text)
            size += len(text)
        total += self._insert_batch(head, batch)
        self.rowcount = total
        return self

    def _insert_batch(self, head: str, rows: list[str]) -> int:
        statement = head + " " + ", ".join(rows)
        self.connection._prepare(statement, self)
        answer = self.connection._run(statement)
        self._take(answer, statement)
        return max(self.rowcount, 0)

    def fetchone(self) -> tuple | None:
        self._check()
        if self._pos >= len(self._rows):
            return None
        row = self._rows[self._pos]
        self._pos += 1
        return row

    def fetchmany(self, size: int | None = None) -> list[tuple]:
        self._check()
        n = self.arraysize if size is None else size
        rows = self._rows[self._pos:self._pos + n]
        self._pos += len(rows)
        return rows

    def fetchall(self) -> list[tuple]:
        self._check()
        rows = self._rows[self._pos:]
        self._pos = len(self._rows)
        return rows

    def close(self) -> None:
        self._closed = True
        self._rows = []

    def setinputsizes(self, sizes: Any) -> None:
        pass

    def setoutputsize(self, size: Any, column: Any = None) -> None:
        pass

    @property
    def lastrowid(self) -> int | None:
        """The rowid of the last row inserted by this cursor's last INSERT."""
        self._resolve_lastrowid()
        return self._lastrowid

    def __iter__(self):
        return self

    def __next__(self) -> tuple:
        row = self.fetchone()
        if row is None:
            raise StopIteration
        return row

    def __enter__(self) -> Cursor:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- internals
    def _check(self) -> None:
        if self._closed:
            raise ProgrammingError("the cursor is closed")
        self.connection._check_open()

    def _reset(self) -> None:
        self.description, self.rowcount, self._rows, self._pos = None, -1, [], 0
        self._lastrowid, self._rowid_table = None, None

    def _take(self, answer: dict[str, Any], statement: str) -> None:
        if "rows" in answer:
            columns = answer.get("columns") or []
            self.description = tuple((name, None, None, None, None, None, None) for name in columns)
            self._rows = [tuple(decode(v) for v in row) for row in answer["rows"]]
            self.rowcount = -1
        else:
            self.description = None
            self._rows = []
            self.rowcount = int(answer.get("changes", 0))
            table = _sql.insert_table(statement)
            if table is not None and self.rowcount > 0:
                # minidb doesn't report the new rowid. It is the highest rowid of the table now,
                # read on demand (one connection per file, so nothing else can insert in between).
                self._rowid_table = table
                self.connection._pending_rowid = weakref.ref(self)

    def _resolve_lastrowid(self) -> None:
        if self._rowid_table is None:
            return
        table, self._rowid_table = self._rowid_table, None
        if self.connection._pending_rowid and self.connection._pending_rowid() is self:
            self.connection._pending_rowid = None
        answer = self.connection._run(f"SELECT max(rowid) FROM {table}")
        rows = answer.get("rows") or [[None]]
        self._lastrowid = rows[0][0]
