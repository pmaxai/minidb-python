"""SQL text handling, without running minidb."""
import datetime as dt
import decimal
import uuid

import pytest

from pyminidb import ProgrammingError
from pyminidb import _sql


@pytest.mark.parametrize("value, text", [
    (None, "NULL"), (True, "1"), (False, "0"), (42, "42"), (-7, "-7"), (1.5, "1.5"), (1e-07, "1e-07"),
    ("it's", "'it''s'"), ("", "''"), ("a\nb", "'a\nb'"), (b"\x00\xff", "X'00ff'"),
    (decimal.Decimal("12.50"), "12.5"), (decimal.Decimal("3"), "3"),
    (dt.date(2026, 12, 20), "'2026-12-20'"), (dt.datetime(2026, 12, 20, 10, 5, 1), "'2026-12-20 10:05:01'"),
    (dt.time(10, 5), "'10:05:00'"), ([1, 0.5], "vector('[1.0,0.5]')"),
    (uuid.UUID(int=1), "'00000000-0000-0000-0000-000000000001'"),
])
def test_literal(value, text):
    assert _sql.literal(value) == text


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), [1.0, float("nan")], object()])
def test_literal_rejects(bad):
    with pytest.raises(ProgrammingError):
        _sql.literal(bad)


def test_bind_skips_strings_names_and_comments():
    sql = "SELECT ?, '?', \"?\", `?`, [?], ? -- ?\n/* ? */"
    assert _sql.bind(sql, [1, "x"]) == "SELECT 1, '?', \"?\", `?`, [?], 'x' -- ?\n/* ? */"


def test_bind_named():
    assert _sql.bind("SELECT :a, ':a', :b, :a", {"a": 1, "b": "x"}) == "SELECT 1, ':a', 'x', 1"
    with pytest.raises(ProgrammingError, match="no value given for :c"):
        _sql.bind("SELECT :c", {"a": 1})


@pytest.mark.parametrize("sql, params", [("SELECT ?", []), ("SELECT 1", [1]), ("SELECT ?, ?", [1]), ("SELECT ?", {"a": 1})])
def test_bind_count_mismatch(sql, params):
    with pytest.raises(ProgrammingError):
        _sql.bind(sql, params)


def test_bind_injection_is_quoted():
    assert _sql.bind("SELECT * FROM t WHERE name = ?", ["x'; DROP TABLE t; --"]) == \
        "SELECT * FROM t WHERE name = 'x''; DROP TABLE t; --'"


def test_single_statement():
    assert _sql.single_statement("SELECT 1;") == "SELECT 1"
    assert _sql.single_statement("SELECT 1;;  -- done") == "SELECT 1"
    assert _sql.single_statement("SELECT ';'") == "SELECT ';'"
    assert _sql.single_statement("  /* nothing */ -- here\n ") is None
    assert _sql.single_statement(";") is None
    with pytest.raises(ProgrammingError, match="one statement"):
        _sql.single_statement("SELECT 1; SELECT 2")
    for bad in ("SELECT 'x", 'SELECT "x', "SELECT 1 /* x", "SELECT [x"):
        with pytest.raises(ProgrammingError, match="unterminated"):
            _sql.single_statement(bad)


def test_split_script():
    script = "CREATE TABLE a (x);\n-- a comment; with a semicolon\nINSERT INTO a VALUES (';');\n  \n"
    assert [s.strip() for s in _sql.split_script(script)] == [
        "CREATE TABLE a (x)", "-- a comment; with a semicolon\nINSERT INTO a VALUES (';')"]


def test_insert_parsing():
    assert _sql.insert_table("insert into t (a) values (1)") == "t"
    assert _sql.insert_table('INSERT OR REPLACE INTO "my ""t""" VALUES (1)') == '"my ""t"""'
    assert _sql.insert_table("UPDATE t SET a = 1") is None
    assert _sql.values_group("INSERT INTO t (a, b) VALUES (?, ?)") == ("INSERT INTO t (a, b) VALUES", "(?, ?)")
    assert _sql.values_group("INSERT INTO t VALUES (?, (?))") == ("INSERT INTO t VALUES", "(?, (?))")
    assert _sql.values_group("INSERT INTO t VALUES (1), (2)") is None
    assert _sql.values_group("INSERT INTO t SELECT 1") is None
    assert _sql.values_group("INSERT INTO t (a) VALUES (?) ON CONFLICT DO NOTHING") is None
    assert _sql.values_group("INSERT INTO t (values_x) VALUES (?)") == ("INSERT INTO t (values_x) VALUES", "(?)")
