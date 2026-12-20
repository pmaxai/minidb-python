"""The PEP 249 driver against a real minidb."""
import datetime as dt

import pytest

import pyminidb
from pyminidb import dbapi

pytestmark = pytest.mark.needs_minidb


@pytest.fixture
def con():
    c = pyminidb.connect()
    yield c
    c.close()


def test_module_interface():
    assert dbapi.apilevel == "2.0" and dbapi.paramstyle == "qmark" and dbapi.threadsafety == 1
    assert issubclass(dbapi.IntegrityError, dbapi.DatabaseError) and issubclass(dbapi.DatabaseError, dbapi.Error)


def test_select_and_description(con):
    cur = con.execute("SELECT 1 AS a, 'x' AS b")
    assert [d[0] for d in cur.description] == ["a", "b"]
    assert cur.fetchall() == [(1, "x")]
    assert cur.rowcount == -1


def test_values_round_trip(con):
    con.execute("CREATE TABLE t (i INTEGER, r REAL, s TEXT, b BLOB, v VECTOR(3), n TEXT)")
    values = (2**62, 1.25, "it's \"quoted\"\n  ☃ ünïcode", b"\x00\x01\xff", [0.5, -1.0, 2.0], None)
    con.execute("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?)", values)
    assert con.execute("SELECT i, r, s, b, v, n FROM t").fetchone() == values


def test_named_parameters(con):
    assert con.execute("SELECT :a + :a, :b", {"a": 2, "b": "x"}).fetchone() == (4, "x")


def test_dates_are_stored_as_text(con):
    con.execute("CREATE TABLE d (x TEXT)")
    con.execute("INSERT INTO d VALUES (?)", [dt.datetime(2026, 12, 20, 9, 30)])
    assert con.execute("SELECT x FROM d").fetchone() == ("2026-12-20 09:30:00",)


def test_fetch_methods(con):
    con.execute("CREATE TABLE f (x INTEGER)")
    con.executemany("INSERT INTO f VALUES (?)", [[i] for i in range(10)])
    cur = con.execute("SELECT x FROM f ORDER BY x")
    assert cur.fetchone() == (0,)
    assert cur.fetchmany(3) == [(1,), (2,), (3,)]
    cur.arraysize = 2
    assert cur.fetchmany() == [(4,), (5,)]
    assert list(cur) == [(6,), (7,), (8,), (9,)]
    assert cur.fetchone() is None


def test_rowcount_and_lastrowid(con):
    con.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, name TEXT)")
    cur = con.execute("INSERT INTO u (name) VALUES ('a')")
    assert cur.rowcount == 1 and cur.lastrowid == 1
    cur2 = con.execute("INSERT INTO u (name) VALUES ('b'), ('c')")
    assert cur2.rowcount == 2 and cur2.lastrowid == 3
    # lastrowid stays right when another statement runs before it is read
    cur3 = con.execute("INSERT INTO u (name) VALUES ('d')")
    con.execute("INSERT INTO u (id, name) VALUES (100, 'x')")
    assert cur3.lastrowid == 4
    assert con.execute("UPDATE u SET name = 'z' WHERE id > 2").rowcount == 3
    assert con.execute("UPDATE u SET name = 'z' WHERE id > 2").lastrowid is None


def test_executemany_batches_inserts(con):
    con.execute("CREATE TABLE m (id INTEGER PRIMARY KEY, s TEXT)")
    cur = con.executemany("INSERT INTO m (s) VALUES (?)", [[f"row {i}"] for i in range(1234)])
    assert cur.rowcount == 1234 and cur.lastrowid == 1234
    assert con.execute("SELECT count(*), max(s) FROM m").fetchone() == (1234, "row 999")
    cur = con.executemany("UPDATE m SET s = ? WHERE id = ?", [["x", 1], ["y", 2], ["z", 99999]])
    assert cur.rowcount == 2


def test_implicit_transaction_commit_and_rollback(db_path):
    con = pyminidb.connect(db_path)
    con.execute("CREATE TABLE t (x INTEGER)")
    assert con.in_transaction
    con.commit()
    con.execute("INSERT INTO t VALUES (1)")
    con.rollback()
    con.execute("INSERT INTO t VALUES (2)")
    con.commit()
    con.execute("INSERT INTO t VALUES (3)")
    con.close()  # closing without commit rolls back
    con = pyminidb.connect(db_path)
    assert con.execute("SELECT x FROM t").fetchall() == [(2,)]
    con.close()


def test_reads_do_not_start_a_transaction(con):
    con.execute("SELECT 1")
    assert not con.in_transaction


def test_autocommit(db_path):
    con = pyminidb.connect(db_path, autocommit=True)
    con.execute("CREATE TABLE t (x INTEGER)")
    con.execute("INSERT INTO t VALUES (1)")
    assert not con.in_transaction
    con.close()
    con = pyminidb.connect(db_path)
    assert con.execute("SELECT count(*) FROM t").fetchone() == (1,)
    con.close()


def test_context_manager_commits_or_rolls_back(con):
    con.execute("CREATE TABLE t (x INTEGER)")
    with con:
        con.execute("INSERT INTO t VALUES (1)")
    with pytest.raises(ZeroDivisionError):
        with con:
            con.execute("INSERT INTO t VALUES (2)")
            raise ZeroDivisionError
    assert con.execute("SELECT x FROM t").fetchall() == [(1,)]


def test_errors_carry_code_position_and_hint(con):
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
    with pytest.raises(pyminidb.ProgrammingError) as e:
        con.execute("SELECT id,\n nmae FROM t")
    assert e.value.code == "no_such_column" and e.value.line == 2 and e.value.column == 2
    assert "name" in e.value.hint
    con.execute("INSERT INTO t VALUES (1, 'a')")
    with pytest.raises(pyminidb.IntegrityError) as e:
        con.execute("INSERT INTO t VALUES (2, 'a')")
    assert e.value.code == "unique_violation"


def test_one_statement_at_a_time(con):
    with pytest.raises(pyminidb.ProgrammingError, match="one statement"):
        con.execute("SELECT 1; SELECT 2")
    with pytest.raises(pyminidb.ProgrammingError, match="unterminated"):
        con.execute("SELECT 'x")
    assert con.execute("-- nothing\n").description is None
    assert con.execute("SELECT 'still in step'").fetchone() == ("still in step",)


def test_trailing_comment_does_not_hide_the_end(con):
    assert con.execute("SELECT 5 -- five").fetchone() == (5,)


def test_executescript(con):
    con.executescript("CREATE TABLE s (x TEXT); INSERT INTO s VALUES ('a;b'); -- done;\nINSERT INTO s VALUES ('c');")
    assert con.execute("SELECT x FROM s ORDER BY x").fetchall() == [("a;b",), ("c",)]


def test_closed(con):
    cur = con.cursor()
    cur.close()
    with pytest.raises(pyminidb.ProgrammingError):
        cur.execute("SELECT 1")
    con.close()
    with pytest.raises(pyminidb.ProgrammingError):
        con.cursor()


def test_one_connection_per_file(db_path):
    con = pyminidb.connect(db_path)
    with pytest.raises(pyminidb.OperationalError, match="already open"):
        pyminidb.connect(db_path)
    con.close()
    pyminidb.connect(db_path).close()  # free again after close


def test_missing_binary():
    with pytest.raises(pyminidb.InterfaceError, match="not found"):
        pyminidb.connect(binary="/nonexistent/minidb")


def test_start_on_branch(db_path):
    con = pyminidb.connect(db_path, autocommit=True)
    con.execute("CREATE TABLE t (x INTEGER)")
    con.execute("CREATE BRANCH trial")
    con.execute("USE BRANCH trial")
    con.execute("INSERT INTO t VALUES (1)")
    con.close()
    con = pyminidb.connect(db_path, branch="trial")
    assert con.execute("SELECT count(*) FROM t").fetchone() == (1,)
    con.close()
    con = pyminidb.connect(db_path)
    assert con.execute("SELECT count(*) FROM t").fetchone() == (0,)
    con.close()
