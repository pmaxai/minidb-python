"""The minidb:// SQLAlchemy dialect."""
from datetime import datetime
from decimal import Decimal

import pytest

sa = pytest.importorskip("sqlalchemy")
from sqlalchemy import ForeignKey, MetaData, Numeric, String, Table, Text, create_engine, func, inspect, select, text  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship  # noqa: E402

from pyminidb.sqlalchemy import Vector, VectorIndex, embed, embedding_column  # noqa: E402

pytestmark = pytest.mark.needs_minidb


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(50), unique=True)
    active: Mapped[bool] = mapped_column(default=True)
    created: Mapped[datetime] = mapped_column(default=datetime(2026, 12, 20, 10, 0))
    balance: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=Decimal("0"))
    items: Mapped[list["Item"]] = relationship(back_populates="owner")


class Item(Base):
    __tablename__ = "items"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    label: Mapped[str] = mapped_column(Text)
    emb = mapped_column(Vector(3), nullable=True)
    owner: Mapped[User] = relationship(back_populates="items")
    __table_args__ = (VectorIndex("items_emb", "emb", metric="cosine"),)


@pytest.fixture
def engine(db_path):
    e = create_engine(f"minidb:///{db_path}")
    yield e
    e.dispose()


def test_orm_round_trip(engine):
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        anna = User(name="Anna", balance=Decimal("12.50"))
        anna.items = [Item(label="a", emb=[1, 0, 0]), Item(label="b", emb=[0, 1, 0])]
        s.add_all([anna, User(name="Ben")])
        s.commit()
        assert anna.id == 1 and [i.id for i in anna.items] == [1, 2]
        u = s.get(User, 1)
        assert (u.name, u.active, u.created, u.balance) == ("Anna", True, datetime(2026, 12, 20, 10, 0), Decimal("12.50"))
        assert u.items[1].emb == [0.0, 1.0, 0.0]
        nearest = s.scalars(select(Item).order_by(Item.emb.cosine_distance([0.1, 1, 0])).limit(1)).one()
        assert nearest.label == "b" and nearest.owner.name == "Anna"
        assert s.scalar(select(Item.emb.l2_distance([1, 0, 0])).where(Item.id == 1)) == pytest.approx(0)


def test_rollback_and_integrity_error(engine):
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add(User(name="Anna"))
        s.commit()
        s.add(User(name="Carl"))
        s.flush()
        s.rollback()
        assert s.scalar(select(func.count()).select_from(User)) == 1
        s.add(User(name="Anna"))
        with pytest.raises(sa.exc.IntegrityError):
            s.commit()


def test_core_and_text(engine):
    with engine.begin() as c:
        c.execute(text("CREATE TABLE t (id INTEGER PRIMARY KEY, x TEXT)"))
        c.execute(text("INSERT INTO t (x) VALUES (:x)"), [{"x": f"v{i}"} for i in range(700)])
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM t")).scalar() == 700
        assert c.execute(text("SELECT x FROM t WHERE id = :i"), {"i": 3}).scalar() == "v2"


def test_autocommit_isolation(engine):
    with engine.begin() as c:
        c.execute(text("CREATE TABLE t (x INTEGER)"))
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as c:
        c.execute(text("INSERT INTO t VALUES (1)"))
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM t")).scalar() == 1


def test_one_connection_pool(engine):
    assert engine.pool.size() == 1
    with engine.connect() as c1:
        c1.execute(text("SELECT 1"))
    with engine.connect() as c2:  # the same connection again
        c2.execute(text("SELECT 1"))


def test_reflection(engine):
    Base.metadata.create_all(engine)
    ins = inspect(engine)
    assert ins.get_table_names() == ["items", "users"]
    assert ins.has_table("users") and not ins.has_table("nope")
    cols = {c["name"]: c for c in ins.get_columns("users")}
    assert list(cols) == ["id", "name", "active", "created", "balance"]
    assert str(cols["name"]["type"]) == "VARCHAR(50)" and cols["name"]["nullable"] is False
    assert isinstance(ins.get_columns("items")[3]["type"], Vector)
    assert ins.get_pk_constraint("users")["constrained_columns"] == ["id"]
    assert ins.get_unique_constraints("users") == [{"name": None, "column_names": ["name"]}]
    vec_index = ins.get_indexes("items")[0]
    assert vec_index["name"] == "items_emb" and vec_index["column_names"] == ["emb"]
    assert vec_index["dialect_options"]["minidb_vector"] is True
    md = MetaData()
    items = Table("items", md, autoload_with=engine)
    assert isinstance(items.c.emb.type, Vector)
    assert ins.get_view_names() == []  # minidb has no views


def test_generated_embedding_column(engine, models):
    md = MetaData()
    docs = Table("docs", md, sa.Column("id", sa.Integer, primary_key=True), sa.Column("body", Text),
                 embedding_column("body", name="body_emb"))
    md.create_all(engine)
    with engine.begin() as c:
        c.execute(docs.insert(), [{"body": "my parcel never arrived"}, {"body": "the weather is sunny"},
                                  {"body": "where is my package?"}])
    with engine.connect() as c:
        q = select(docs.c.id).order_by(docs.c.body_emb.cosine_distance(embed("lost parcel"))).limit(2)
        assert c.execute(q).scalars().all() == [1, 3]
        q = select(docs.c.id).order_by(docs.c.body_emb.cosine_distance("lost parcel")).limit(1)
        assert c.execute(q).scalar() == 1
    col = inspect(engine).get_columns("docs")[2]
    assert col["computed"]["sqltext"].startswith("embed(body")


def test_vector_literal_compiles():
    md = MetaData()
    t = Table("v", md, sa.Column("e", Vector(2)))
    stmt = select(t.c.e.cosine_distance([1, 0]))
    from pyminidb.sqlalchemy import MiniDBDialect
    sql = str(stmt.compile(dialect=MiniDBDialect(), compile_kwargs={"literal_binds": True}))
    assert "vec_distance_cosine(v.e, vector('[1.0,0.0]'))" in sql


def test_url_options(db_path):
    import os
    binary = os.environ.get("MINIDB_BIN")
    if not binary:
        pytest.skip("needs MINIDB_BIN")
    e = create_engine(f"minidb:///{db_path}?binary={binary}&timeout=30")
    with e.connect() as c:
        assert c.execute(text("SELECT 1")).scalar() == 1
    e.dispose()
