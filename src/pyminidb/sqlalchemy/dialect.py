"""SQLAlchemy dialect for minidb: `create_engine("minidb:///shop.db")`.

minidb speaks SQLite's SQL, so this builds on SQLAlchemy's SQLite dialect and changes what
minidb does differently:

- no RETURNING: new ids come from the driver's `lastrowid`;
- no PRAGMA or sqlite_master: reflection reads minidb's `minidb_schema` table (the table
  definitions are read by SQLite's own parser in a throw-away in-memory database);
- one connection per database file (minidb doesn't lock its file): the pool holds one connection;
- VECTOR columns, `CREATE VECTOR INDEX`, and isolation level AUTOCOMMIT.

URL options: `minidb:///path.db?binary=/path/to/minidb&models=/path/to/models&branch=name&timeout=30`.
`minidb://` (no path) is an in-memory database.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any

from sqlalchemy import pool
from sqlalchemy.dialects.sqlite.base import SQLiteDDLCompiler, SQLiteDialect, ischema_names
from sqlalchemy.engine import reflection
from sqlalchemy.schema import Index

from .types import Vector


class MiniDBDDLCompiler(SQLiteDDLCompiler):
    def visit_create_index(self, create, include_schema=False, include_table_schema=True, **kw):
        index: Index = create.element
        opts = index.dialect_options["minidb"]
        if not opts.get("vector"):
            return super().visit_create_index(create, include_schema=include_schema,
                                              include_table_schema=include_table_schema, **kw)
        if len(index.expressions) != 1:
            raise ValueError("a vector index covers exactly one VECTOR column")
        preparer = self.preparer
        column = index.expressions[0]
        col = preparer.quote(column.name) if hasattr(column, "name") else self.sql_compiler.process(column)
        text = (f"CREATE VECTOR INDEX {preparer.format_index(index)} ON "
                f"{preparer.format_table(index.table)} ({col}) METRIC {opts.get('metric') or 'cosine'}")
        if opts.get("using"):
            text += f" USING {opts['using']}"
        return text


class _OneConnectionPool(pool.QueuePool):
    """minidb allows one connection per database file, so the pool keeps exactly one: other
    sessions wait for it."""

    def __init__(self, creator, **kw):
        kw.setdefault("pool_size", 1)
        kw.setdefault("max_overflow", 0)
        super().__init__(creator, **kw)


_ischema_names = dict(ischema_names)
_ischema_names["VECTOR"] = Vector

_shadow_functions = re.compile(r"no such function: (\w+)")


class MiniDBDialect(SQLiteDialect):
    name = "minidb"
    driver = "pyminidb"
    supports_statement_cache = True
    default_paramstyle = "qmark"
    ddl_compiler = MiniDBDDLCompiler
    ischema_names = _ischema_names

    insert_returning = False
    update_returning = False
    update_returning_multifrom = False
    delete_returning = False
    supports_server_side_cursors = False

    construct_arguments = SQLiteDialect.construct_arguments + [
        (Index, {"vector": False, "metric": "cosine", "using": None}),
    ]

    @classmethod
    def import_dbapi(cls):
        from pyminidb import dbapi

        return dbapi

    @classmethod
    def get_pool_class(cls, url):
        return _OneConnectionPool

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        # The SQLite dialect switches these on by SQLite version; minidb has no RETURNING.
        self.insert_returning = self.update_returning = self.delete_returning = False
        self.update_returning_multifrom = False

    def _get_server_version_info(self, connection):
        # minidb follows SQLite 3.45+; the SQLite dialect uses this to pick SQL and reflection paths.
        return self.dbapi.sqlite_version_info

    def create_connect_args(self, url):
        options: dict[str, Any] = {}
        for key in ("binary", "models", "branch"):
            if key in url.query:
                options[key] = url.query[key]
        if "timeout" in url.query:
            options["timeout"] = float(url.query["timeout"])
        database = url.database or None
        return [database], options

    # -- isolation: transactions (SERIALIZABLE, the only level) or AUTOCOMMIT
    def get_isolation_level_values(self, dbapi_connection):
        return ["SERIALIZABLE", "AUTOCOMMIT"]

    def set_isolation_level(self, dbapi_connection, level):
        if level == "AUTOCOMMIT":
            dbapi_connection.autocommit = True
        else:
            dbapi_connection.commit()
            dbapi_connection.autocommit = False

    def get_isolation_level(self, dbapi_connection):
        return "AUTOCOMMIT" if dbapi_connection.autocommit else "SERIALIZABLE"

    def get_default_isolation_level(self, dbapi_conn):
        return "SERIALIZABLE"

    def is_disconnect(self, e, connection, cursor):
        from pyminidb.errors import OperationalError

        return isinstance(e, OperationalError) and "minidb stopped" in str(e)

    # -- reflection: minidb_schema instead of sqlite_master and PRAGMA
    def _schema_rows(self, connection, type_: str | None = None):
        sql = "SELECT type, name, table_name, sql FROM minidb_schema"
        if type_:
            sql += f" WHERE type = '{type_}'"
        return connection.exec_driver_sql(sql).fetchall()

    def get_schema_names(self, connection, **kw):
        return ["main"]

    @reflection.cache
    def get_table_names(self, connection, schema=None, sqlite_include_internal=False, **kw):
        return sorted(r[1] for r in self._schema_rows(connection, "table"))

    @reflection.cache
    def get_view_names(self, connection, schema=None, sqlite_include_internal=False, **kw):
        return sorted(r[1] for r in self._schema_rows(connection, "view"))

    def get_temp_table_names(self, connection, **kw):
        return []

    def get_temp_view_names(self, connection, **kw):
        return []

    @reflection.cache
    def has_table(self, connection, table_name, schema=None, **kw):
        self._ensure_has_table_connection(connection)
        names = {r[1] for r in self._schema_rows(connection) if r[0] in ("table", "view")}
        return table_name in names

    @reflection.cache
    def get_view_definition(self, connection, view_name, schema=None, **kw):
        from sqlalchemy import exc

        for _type, name, _table, sql in self._schema_rows(connection, "view"):
            if name == view_name:
                return sql
        raise exc.NoSuchTableError(view_name)

    @reflection.cache
    def _get_table_sql(self, connection, table_name, schema=None, **kw):
        from sqlalchemy import exc

        for type_, name, _table, sql in self._schema_rows(connection):
            if name == table_name and type_ in ("table", "view"):
                return sql
        raise exc.NoSuchTableError(table_name)

    def _get_table_pragma(self, connection, pragma, table_name, schema=None):
        """Run a PRAGMA on an in-memory SQLite copy of the schema (tables and plain indexes)."""
        shadow = sqlite3.connect(":memory:")
        try:
            for type_, _name, _table, sql in self._schema_rows(connection):
                if type_ == "index" and sql.upper().startswith("CREATE VECTOR INDEX"):
                    continue
                _replay(shadow, sql)
            return shadow.execute(f"PRAGMA {pragma}({self.identifier_preparer.quote_identifier(table_name)})").fetchall()
        finally:
            shadow.close()

    @reflection.cache
    def get_indexes(self, connection, table_name, schema=None, **kw):
        indexes = list(super().get_indexes(connection, table_name, schema=schema, **kw))
        for _type, name, table, sql in self._schema_rows(connection, "index"):
            m = re.match(r"CREATE VECTOR INDEX\s+(\S+)\s+ON\s+(\S+)\s*\(\s*([^)]+?)\s*\)"
                         r"(?:\s+METRIC\s+(\w+))?(?:\s+USING\s+(\w+))?", sql, re.I)
            if m and table == table_name:
                indexes.append({
                    "name": name, "column_names": [m.group(3).strip('"`[]')], "unique": False,
                    "dialect_options": {"minidb_vector": True, "minidb_metric": (m.group(4) or "cosine").lower(),
                                        "minidb_using": m.group(5)},
                })
        indexes.sort(key=lambda d: d["name"] or "~")
        return indexes


def _replay(shadow: sqlite3.Connection, sql: str) -> None:
    """Create a table or index in the shadow database. Functions SQLite doesn't know (embed,
    vector, ...) are added as stand-ins, since only the definitions matter here."""
    for _ in range(20):
        try:
            shadow.execute(sql)
            return
        except sqlite3.OperationalError as e:
            m = _shadow_functions.search(str(e))
            if not m:
                raise
            shadow.create_function(m.group(1), -1, lambda *args: None, deterministic=True)
