"""SQL text handling: Python values as SQL literals, parameter binding, statement checks.

minidb has no query parameters, so parameters are written into the SQL text here, quoted so
that no value can change the statement. minidb answers one line per statement; the checks below
make sure exactly one statement is sent at a time, so the answers can't get out of step.
"""
from __future__ import annotations

import datetime as _dt
import decimal
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import ProgrammingError


def literal(value: Any) -> str:
    """Return `value` as minidb SQL text."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProgrammingError("minidb has no NaN or infinity values")
        return repr(value)
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            raise ProgrammingError("minidb has no NaN or infinity values")
        if value == value.to_integral_value() and abs(value) < 2**63:
            return str(int(value))
        return repr(float(value))
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "X'" + bytes(value).hex() + "'"
    if isinstance(value, _dt.datetime):
        return "'" + value.isoformat(sep=" ") + "'"
    if isinstance(value, (_dt.date, _dt.time)):
        return "'" + value.isoformat() + "'"
    if isinstance(value, uuid.UUID):
        return "'" + str(value) + "'"
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):  # numpy arrays and scalars
        return literal(value.tolist())
    if isinstance(value, (list, tuple)):
        return vector_literal(value)
    raise ProgrammingError(f"can't pass a value of type {type(value).__name__} to minidb")


def vector_literal(values: Sequence[Any]) -> str:
    parts = []
    for x in values:
        f = float(x)
        if not math.isfinite(f):
            raise ProgrammingError("a vector can't hold NaN or infinity")
        parts.append(repr(f))
    return "vector('[" + ",".join(parts) + "]')"


# ---------------------------------------------------------------- scanning SQL text

class _Scan:
    """Walks SQL text and reports the positions that are code (not strings, names or comments)."""

    def __init__(self, sql: str):
        self.sql = sql

    def code_positions(self):
        s, i, n = self.sql, 0, len(self.sql)
        while i < n:
            c = s[i]
            if c in "'\"`":
                j = i + 1
                while True:
                    j = s.find(c, j)
                    if j < 0:
                        kind = "string" if c == "'" else "quoted name"
                        raise ProgrammingError(f"unterminated {kind} starting at character {i + 1}")
                    if j + 1 < n and s[j + 1] == c:  # doubled quote inside
                        j += 2
                        continue
                    break
                i = j + 1
            elif c == "[":
                j = s.find("]", i + 1)
                if j < 0:
                    raise ProgrammingError(f"unterminated [name] starting at character {i + 1}")
                i = j + 1
            elif c == "-" and s.startswith("--", i):
                j = s.find("\n", i)
                i = n if j < 0 else j + 1
            elif c == "/" and s.startswith("/*", i):
                j = s.find("*/", i + 2)
                if j < 0:
                    raise ProgrammingError(f"unterminated comment starting at character {i + 1}")
                i = j + 2
            else:
                yield i
                i += 1


_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def bind(sql: str, params: Any = None) -> str:
    """Fill in `?` (a sequence of parameters) or `:name` (a mapping) outside strings and comments."""
    if params is None:
        params = ()
    named = isinstance(params, Mapping)
    if not named and (isinstance(params, (str, bytes)) or not isinstance(params, Sequence)):
        raise ProgrammingError("parameters must be a sequence (for ?) or a mapping (for :name)")
    out, last, used = [], 0, 0
    for i in _Scan(sql).code_positions():
        c = sql[i]
        if c == "?" and not named:
            if used >= len(params):
                raise ProgrammingError(f"the statement has more ? than the {len(params)} parameters given")
            out.append(sql[last:i])
            out.append(literal(params[used]))
            used += 1
            last = i + 1
        elif c == ":" and named:
            m = _NAME.match(sql, i + 1)
            if m and (i == 0 or sql[i - 1] != ":"):
                key = m.group(0)
                if key not in params:
                    raise ProgrammingError(f"no value given for :{key}")
                out.append(sql[last:i])
                out.append(literal(params[key]))
                last = m.end()
        elif c == "?" and named:
            raise ProgrammingError("the statement uses ? but the parameters are a mapping")
    if not named and used != len(params):
        raise ProgrammingError(f"the statement has {used} ? but {len(params)} parameters were given")
    out.append(sql[last:])
    return "".join(out)


def single_statement(sql: str) -> str | None:
    """The statement without its final `;`, or None if it is empty (only spaces and comments).
    Raises ProgrammingError if the text holds more than one statement."""
    positions = list(_Scan(sql).code_positions())
    semi = next((i for i in positions if sql[i] == ";"), None)
    if semi is not None and any(not sql[i].isspace() and sql[i] != ";" for i in positions if i > semi):
        raise ProgrammingError("only one statement can be run at a time; use executescript() for several")
    if not any(not sql[i].isspace() for i in positions if semi is None or i < semi):
        return None
    return sql if semi is None else sql[:semi]


def split_script(script: str) -> list[str]:
    """Split a script into statements at `;` outside strings and comments."""
    parts, start = [], 0
    for i in _Scan(script).code_positions():
        if script[i] == ";":
            parts.append(script[start:i])
            start = i + 1
    parts.append(script[start:])
    return [p for p in parts if single_statement(p) is not None]


_LEADING = re.compile(r"^(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.S)


def first_word(sql: str) -> str:
    rest = sql[_LEADING.match(sql).end():]
    m = _NAME.match(rest)
    return m.group(0).upper() if m else ""


_INSERT = re.compile(
    r"^(?:\s+|--[^\n]*\n|/\*.*?\*/)*(?:INSERT|REPLACE)(?:\s+OR\s+[A-Za-z]+)?\s+INTO\s+"
    r"(\"(?:[^\"]|\"\")+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_]*)",
    re.I | re.S,
)


def insert_table(sql: str) -> str | None:
    """The table an INSERT writes to (as written, quoted if it was), or None."""
    m = _INSERT.match(sql)
    return m.group(1) if m else None


def values_group(sql: str) -> tuple[str, str] | None:
    """For `INSERT ... VALUES (...)` with exactly one row and nothing after it, return the text up
    to and including VALUES, and the row's `(...)`. Used to send many rows in one statement."""
    if insert_table(sql) is None:
        return None
    code = [i for i in _Scan(sql).code_positions()]
    upper = sql.upper()
    values_at = None
    depth = 0
    for i in code:
        c = sql[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif depth == 0 and upper.startswith("VALUES", i) and (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_")):
            after = i + 6
            if after >= len(sql) or not (sql[after].isalnum() or sql[after] == "_"):
                values_at = i
    if values_at is None:
        return None
    rest_code = [i for i in code if i >= values_at + 6 and not sql[i].isspace()]
    if not rest_code or sql[rest_code[0]] != "(":
        return None
    depth, close = 0, None
    for i in rest_code:
        if sql[i] == "(":
            depth += 1
        elif sql[i] == ")":
            depth -= 1
            if depth == 0:
                close = i
                break
    if close is None:
        return None
    if any(sql[i] != ";" for i in rest_code if i > close):
        return None
    return sql[:values_at + 6], sql[rest_code[0]:close + 1]
