"""The pyminidb client: a small, Pythonic way to work with minidb.

    import pyminidb
    db = pyminidb.Database("shop.db")
    db.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT, "
               "emb VECTOR(384) GENERATED ALWAYS AS (embed(body)) STORED)")
    db.execute("INSERT INTO docs (body) VALUES (?)", ["my parcel never arrived"])
    for row in db.search("docs", "lost parcel", k=3):
        print(row["id"], row["body"], row["distance"])

Statements run one at a time and are committed at once, unless they are inside
`with db.transaction():`.
"""
from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from . import _sql
from .dbapi import Connection, connect
from .errors import ProgrammingError


class Row(tuple):
    """A result row: use it as a tuple, or by column name (`row["name"]`, `row.keys()`)."""

    _columns: tuple[str, ...] = ()
    _index: dict[str, int] = {}

    def __new__(cls, values: Iterable[Any], columns: tuple[str, ...], index: dict[str, int]):
        row = super().__new__(cls, values)
        row._columns, row._index = columns, index
        return row

    def __getitem__(self, key):  # type: ignore[override]
        if isinstance(key, str):
            try:
                return tuple.__getitem__(self, self._index[key])
            except KeyError:
                raise KeyError(f"no column {key!r}; columns: {', '.join(self._columns)}") from None
        return tuple.__getitem__(self, key)

    def keys(self) -> tuple[str, ...]:
        return self._columns

    def asdict(self) -> dict[str, Any]:
        return dict(zip(self._columns, self))

    def __repr__(self) -> str:
        return "Row(" + ", ".join(f"{k}={v!r}" for k, v in zip(self._columns, self)) + ")"


class Result:
    """What a statement returned: `rows` and `columns` for queries, `changes` for the rest."""

    def __init__(self, columns: tuple[str, ...], rows: list[Row], changes: int, lastrowid=None):
        self.columns, self.rows, self.changes = columns, rows, changes
        self._lastrowid = lastrowid

    @property
    def lastrowid(self) -> int | None:
        return self._lastrowid() if callable(self._lastrowid) else self._lastrowid

    def __iter__(self) -> Iterator[Row]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def first(self) -> Row | None:
        return self.rows[0] if self.rows else None

    def one(self) -> Row:
        if len(self.rows) != 1:
            raise ProgrammingError(f"expected exactly one row, got {len(self.rows)}")
        return self.rows[0]

    def scalar(self) -> Any:
        row = self.first()
        return row[0] if row else None

    def dicts(self) -> list[dict[str, Any]]:
        return [r.asdict() for r in self.rows]

    def __repr__(self) -> str:
        if self.columns:
            return f"<Result {len(self.rows)} rows: {', '.join(self.columns)}>"
        return f"<Result {self.changes} changes>"


_VECTOR_COLUMN = re.compile(
    r"""["`\[]?([A-Za-z_][A-Za-z0-9_]*)["`\]]?\s+VECTOR\s*\(\s*(\d+)\s*\)""", re.I)


class Database:
    """A minidb database. `path=None` (or ":memory:") keeps it in memory.

    Options: `binary` (the minidb program; default $MINIDB_BIN or the PATH), `models` (folder
    with the text models), `branch` (branch to start on), `timeout` (seconds per statement).
    `Database(connection=...)` wraps an existing pyminidb DB-API connection instead."""

    def __init__(self, path: str | os.PathLike | None = None, *, connection: Connection | None = None,
                 **options: Any):
        self.connection = connection if connection is not None else connect(path, autocommit=True, **options)
        self._depth = 0

    # -- running SQL
    def execute(self, sql: str, params: Sequence[Any] | Mapping[str, Any] | None = None) -> Result:
        """Run one statement. `?` takes a sequence of parameters, `:name` a mapping."""
        cur = self.connection.cursor()
        cur.execute(sql, params)
        return self._result(cur)

    def executemany(self, sql: str, seq_of_params: Iterable[Any]) -> Result:
        """Run one statement for each set of parameters. Many-row INSERTs are sent in batches."""
        with self.transaction():
            cur = self.connection.cursor()
            cur.executemany(sql, seq_of_params)
        return self._result(cur)

    def executescript(self, script: str) -> None:
        """Run several statements separated by `;`."""
        for statement in _sql.split_script(script):
            self.execute(statement)

    def query(self, sql: str, params: Sequence[Any] | Mapping[str, Any] | None = None) -> list[Row]:
        return self.execute(sql, params).rows

    def scalar(self, sql: str, params: Sequence[Any] | Mapping[str, Any] | None = None) -> Any:
        return self.execute(sql, params).scalar()

    @contextlib.contextmanager
    def transaction(self):
        """`with db.transaction():` commits at the end, or rolls back if an exception escapes.
        Nested blocks join the outer transaction."""
        if self._depth or self.connection.in_transaction:
            self._depth += 1
            try:
                yield self
            finally:
                self._depth -= 1
            return
        self.connection._run("BEGIN")
        self._depth = 1
        try:
            yield self
        except BaseException:
            self._depth = 0
            if self.connection.in_transaction:
                self.connection._run("ROLLBACK")
            raise
        self._depth = 0
        if self.connection.in_transaction:
            self.connection._run("COMMIT")

    # -- search by meaning
    def embed(self, text: str | Sequence[str], model: str | None = None,
              purpose: str | None = None) -> list[float] | list[list[float]]:
        """The vector of a text (or a list of vectors for a list of texts), from minidb's
        built-in models. `purpose` is "query" or "document" for models that use prefixes."""
        texts = [text] if isinstance(text, str) else list(text)
        if not texts:
            return []
        args = "column1" + ("" if model is None and purpose is None else f", {_sql.literal(model or 'minilm')}") \
            + ("" if purpose is None else f", {_sql.literal(purpose)}")
        vectors = []
        for i in range(0, len(texts), 256):
            chunk = texts[i:i + 256]
            values = ", ".join(f"({_sql.literal(t)})" for t in chunk)
            rows = self.query(f"SELECT embed({args}) FROM (VALUES {values})")
            vectors += [r[0] for r in rows]
        return vectors[0] if isinstance(text, str) else vectors

    def search(self, table: str, query: str | Sequence[float], *, k: int = 10, column: str | None = None,
               columns: str = "*", where: str | None = None,
               params: Sequence[Any] | Mapping[str, Any] | None = None,
               metric: str = "cosine", model: str | None = None) -> list[Row]:
        """The `k` rows of `table` closest to `query` (a text, embedded with `model`, or a vector),
        with their distance in the extra column `distance`. `column` is the VECTOR column (found
        by itself if the table has only one); `where` an optional filter with its own `params`."""
        if metric not in ("cosine", "l2"):
            raise ProgrammingError("metric must be 'cosine' or 'l2'")
        column = column or self._vector_column(table)
        if isinstance(query, str):
            target = f"embed({_sql.literal(query)}" + (f", {_sql.literal(model)})" if model else ")")
        else:
            target = _sql.vector_literal(query)
        sql = (f"SELECT {columns}, vec_distance_{metric}({column}, {target}) AS distance FROM {table}"
               + (f" WHERE {where}" if where else "") + f" ORDER BY distance LIMIT {int(k)}")
        return self.query(sql, params)

    def _vector_column(self, table: str) -> str:
        sql = self.scalar("SELECT sql FROM minidb_schema WHERE type = 'table' AND name = ?", [table])
        if sql is None:
            raise ProgrammingError(f"no such table: {table}")
        found = _VECTOR_COLUMN.findall(sql)
        if len(found) != 1:
            names = ", ".join(n for n, _ in found) or "none"
            raise ProgrammingError(f"pass column=...: table {table} has these VECTOR columns: {names}")
        return found[0][0]

    # -- schema, models, branches
    def tables(self) -> list[str]:
        return [r[0] for r in self.query("SELECT name FROM minidb_schema WHERE type = 'table'")]

    def schema(self) -> list[Row]:
        """One row per table and index: type, name, table_name, sql."""
        return self.query("SELECT type, name, table_name, sql FROM minidb_schema")

    def models(self) -> list[Row]:
        return self.query("SELECT * FROM minidb_models")

    def branches(self) -> list[Row]:
        return self.query("SELECT * FROM minidb_branches")

    def create_branch(self, name: str, from_branch: str | None = None) -> None:
        self.execute(f"CREATE BRANCH {_name(name)}" + (f" FROM {_name(from_branch)}" if from_branch else ""))

    def use_branch(self, name: str) -> None:
        self.execute(f"USE BRANCH {_name(name)}")

    def drop_branch(self, name: str, if_exists: bool = False) -> None:
        self.execute("DROP BRANCH " + ("IF EXISTS " if if_exists else "") + _name(name))

    # -- lifetime
    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _result(self, cur) -> Result:
        if cur.description is not None:
            columns = tuple(d[0] for d in cur.description)
            index = {c: i for i, c in enumerate(columns)}
            return Result(columns, [Row(r, columns, index) for r in cur.fetchall()], -1)
        return Result((), [], cur.rowcount, lambda: cur.lastrowid)


def _name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ProgrammingError(f"not a valid branch name: {name!r}")
    return name
