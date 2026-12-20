"""Exceptions, following PEP 249. Errors from minidb keep its code, position and hint."""
from __future__ import annotations

from typing import Any


class Warning(Exception):  # noqa: A001 - name required by PEP 249
    pass


class Error(Exception):
    """Base class. For errors reported by minidb: `code`, `line`, `column` and `hint`."""

    code: str | None = None
    line: int | None = None
    column: int | None = None
    hint: str | None = None
    sql: str | None = None


class InterfaceError(Error):
    pass


class DatabaseError(Error):
    pass


class DataError(DatabaseError):
    pass


class OperationalError(DatabaseError):
    pass


class IntegrityError(DatabaseError):
    pass


class InternalError(DatabaseError):
    pass


class ProgrammingError(DatabaseError):
    pass


class NotSupportedError(DatabaseError):
    pass


_BY_CODE: dict[str, type[DatabaseError]] = {
    "not_null_violation": IntegrityError,
    "unique_violation": IntegrityError,
    "primary_key_violation": IntegrityError,
    "check_violation": IntegrityError,
    "syntax_error": ProgrammingError,
    "no_such_table": ProgrammingError,
    "no_such_column": ProgrammingError,
    "no_such_function": ProgrammingError,
    "no_such_index": ProgrammingError,
    "no_such_method": ProgrammingError,
    "ambiguous_column": ProgrammingError,
    "wrong_argument_count": ProgrammingError,
    "misuse_of_aggregate": ProgrammingError,
    "table_exists": ProgrammingError,
    "index_exists": ProgrammingError,
    "generated_column": ProgrammingError,
    "vector_dimension_mismatch": DataError,
    "transaction_error": OperationalError,
    "no_such_branch": OperationalError,
    "branch_exists": OperationalError,
    "no_such_model": OperationalError,
    "model_changed": OperationalError,
    "too_complex": OperationalError,
    "internal_error": InternalError,
}


def from_minidb(error: dict[str, Any], sql: str | None = None) -> DatabaseError:
    """The exception for one `{"ok": false, "error": {...}}` answer."""
    code = error.get("code") or "unknown"
    message = error.get("message") or code
    hint = error.get("hint")
    text = f"{message} [{code}]" + (f"\n  hint: {hint}" if hint else "")
    exc = _BY_CODE.get(code, DatabaseError)(text)
    exc.code, exc.hint = code, hint
    exc.line, exc.column = error.get("line"), error.get("column")
    exc.sql = sql
    return exc
