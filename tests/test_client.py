"""The pyminidb client (Database, Result, Row)."""
import pytest

import pyminidb

pytestmark = pytest.mark.needs_minidb


@pytest.fixture
def db():
    d = pyminidb.Database()
    yield d
    d.close()


def test_rows_and_results(db):
    db.execute("CREATE TABLE p (id INTEGER PRIMARY KEY, name TEXT)")
    r = db.executemany("INSERT INTO p (name) VALUES (?)", [["Anna"], ["Ben"]])
    assert r.changes == 2 and r.lastrowid == 2
    rows = db.query("SELECT id, name FROM p ORDER BY id")
    assert rows[0]["name"] == "Anna" and rows[0][1] == "Anna" and rows[1].asdict() == {"id": 2, "name": "Ben"}
    assert rows[0].keys() == ("id", "name")
    assert db.scalar("SELECT count(*) FROM p") == 2
    assert db.execute("SELECT name FROM p WHERE id = :i", {"i": 2}).one()["name"] == "Ben"
    assert db.execute("SELECT name FROM p WHERE id = 99").first() is None
    with pytest.raises(KeyError, match="no column 'nope'"):
        rows[0]["nope"]


def test_statements_commit_at_once(db_path):
    with pyminidb.Database(db_path) as db:
        db.execute("CREATE TABLE t (x INTEGER)")
        db.execute("INSERT INTO t VALUES (1)")
    with pyminidb.Database(db_path) as db:
        assert db.scalar("SELECT count(*) FROM t") == 1


def test_transaction_block(db):
    db.execute("CREATE TABLE t (x INTEGER)")
    with db.transaction():
        db.execute("INSERT INTO t VALUES (1)")
        with db.transaction():  # joins the outer one
            db.execute("INSERT INTO t VALUES (2)")
    with pytest.raises(RuntimeError):
        with db.transaction():
            db.execute("INSERT INTO t VALUES (3)")
            raise RuntimeError
    assert [r[0] for r in db.query("SELECT x FROM t ORDER BY x")] == [1, 2]


def test_schema_and_branches(db):
    db.execute("CREATE TABLE a (x INTEGER)")
    db.execute("CREATE INDEX a_x ON a (x)")
    assert db.tables() == ["a"]
    assert {(r["type"], r["name"]) for r in db.schema()} == {("table", "a"), ("index", "a_x")}
    db.create_branch("trial")
    db.use_branch("trial")
    db.execute("INSERT INTO a VALUES (1)")
    assert {r["name"] for r in db.branches()} == {"main", "trial"}
    db.use_branch("main")
    assert db.scalar("SELECT count(*) FROM a") == 0
    db.drop_branch("trial")
    db.drop_branch("trial", if_exists=True)
    with pytest.raises(pyminidb.ProgrammingError):
        db.create_branch("bad name; DROP")


def test_search_with_vectors(db):
    db.execute("CREATE TABLE v (id INTEGER PRIMARY KEY, cat INTEGER, emb VECTOR(3))")
    db.executemany("INSERT INTO v (cat, emb) VALUES (?, ?)", [[1, [1, 0, 0]], [1, [0, 1, 0]], [2, [0.9, 0.1, 0]]])
    rows = db.search("v", [1, 0, 0], k=2, columns="id")
    assert [r["id"] for r in rows] == [1, 3] and rows[0]["distance"] == pytest.approx(0, abs=1e-6)
    assert [r["id"] for r in db.search("v", [1, 0, 0], k=5, where="cat = ?", params=[1], metric="l2")] == [1, 2]


def test_embed_and_text_search(db, models):
    v = db.embed("hello world")
    assert len(v) == 384 and isinstance(v[0], float)
    assert [len(x) for x in db.embed(["a", "b", "c"], model="potion")] == [256, 256, 256]
    db.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT, "
               "emb VECTOR(384) GENERATED ALWAYS AS (embed(body)) STORED)")
    db.executemany("INSERT INTO docs (body) VALUES (?)",
                   [["my parcel never arrived"], ["the weather is sunny"], ["where is my package?"]])
    assert [r["id"] for r in db.search("docs", "lost parcel", k=2, columns="id")] == [1, 3]
    assert {r["name"] for r in db.models()} >= {"minilm", "potion"}
