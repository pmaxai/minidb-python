# pyminidb

Python for [minidb](https://github.com/pmaxai/minidb), the SQL database with built-in search by meaning:

- **its own client**: `pyminidb.Database`, with rows by column name, transactions, `embed()` and `search()`
- **a DB-API 2.0 driver** (PEP 249): `pyminidb.connect()`
- **a SQLAlchemy dialect**: `create_engine("minidb:///shop.db")`, ORM included, with a `Vector` type, `embed()`, vector indexes and reflection
- **LangChain**: a vector store and embeddings that use minidb's built-in text models (no API calls), and LangChain's `SQLDatabase` on the same engine

Status: alpha, not on PyPI yet.

## Install

pyminidb runs the minidb program, so build that first (needs `gcc` or `clang`):

```
git clone https://github.com/pmaxai/minidb && cd minidb && ./build.sh
export MINIDB_BIN=$PWD/minidb          # or put minidb on the PATH, or pass binary=...
pip install "pyminidb[sqlalchemy,langchain] @ git+https://github.com/pmaxai/minidb-python"
```

The text models are found in `models/` next to the program (they come with the minidb repository), or in the folder given by `models=...` / `MINIDB_MODELS`.

## The client

```python
import pyminidb

db = pyminidb.Database("shop.db")        # None or ":memory:" for an in-memory database
db.execute("""CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT,
              emb VECTOR(384) GENERATED ALWAYS AS (embed(body)) STORED)""")
db.executemany("INSERT INTO docs (body) VALUES (?)",
               [["my parcel never arrived"], ["the weather is sunny"], ["where is my package?"]])

for row in db.search("docs", "lost parcel", k=2, columns="id, body"):
    print(row["id"], row["body"], row["distance"])

db.query("SELECT body FROM docs WHERE id = :id", {"id": 3})[0]["body"]
db.scalar("SELECT count(*) FROM docs")

with db.transaction():                   # commit at the end, roll back on an exception
    db.execute("UPDATE docs SET body = ? WHERE id = ?", ["lost a parcel", 1])

db.embed("hello world")                  # 384 floats from the built-in minilm model
db.embed(["a", "b"], model="potion")     # several at once, another model

db.create_branch("trial"); db.use_branch("trial")   # minidb's copy-on-write branches
```

Every statement is committed at once unless it is inside `db.transaction()`. Errors raise the PEP 249 exceptions with minidb's `code`, `line`, `column` (counted within the statement) and `hint`:

```python
try:
    db.query("SELECT nmae FROM docs")
except pyminidb.ProgrammingError as e:
    print(e.code, e.hint)                # no_such_column  columns of docs: id, body, emb
```

## DB-API 2.0

```python
con = pyminidb.connect("shop.db")        # binary=, models=, branch=, autocommit=, timeout=
cur = con.cursor()
cur.execute("INSERT INTO docs (body) VALUES (?)", ["it's late"])
print(cur.lastrowid, cur.rowcount)
con.commit()
```

As in `sqlite3`, a transaction starts by itself before the first statement that changes something; `commit()` / `rollback()` end it, `autocommit=True` switches that off. Parameters: `?` with a sequence or `:name` with a mapping. minidb has no parameters of its own, so pyminidb writes them into the statement, quoted so that no value can change it. `executemany()` sends `INSERT ... VALUES` rows in batches of 500.

Values: `int`, `float`, `str`, `bytes`, `None`, `bool` (stored as 1/0), `Decimal`, dates and times (stored as ISO text), and lists or numpy arrays for VECTOR values. Vectors come back as lists of floats.

## SQLAlchemy

```python
from sqlalchemy import create_engine, select, Text, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session
from pyminidb.sqlalchemy import Vector, VectorIndex, embed, embedding_column

class Base(DeclarativeBase): pass

class Post(Base):
    __tablename__ = "posts"
    id: Mapped[int] = mapped_column(primary_key=True)
    body: Mapped[str] = mapped_column(Text)
    body_emb = embedding_column("body")                 # VECTOR(384), filled by minidb with embed(body)
    __table_args__ = (VectorIndex("posts_emb", "body_emb", metric="cosine"),)

engine = create_engine("minidb:///shop.db")             # ?binary=...&models=...&branch=...&timeout=...
Base.metadata.create_all(engine)

with Session(engine) as s:
    s.add_all([Post(body="my parcel never arrived"), Post(body="the weather is sunny")])
    s.commit()
    nearest = s.scalars(select(Post).order_by(Post.body_emb.cosine_distance(embed("lost parcel"))).limit(5)).all()
    same = s.scalars(select(Post).order_by(Post.body_emb.cosine_distance("lost parcel")).limit(5)).all()
```

- `Vector(dims)` columns hold lists of floats; `.cosine_distance(x)` and `.l2_distance(x)` take a vector, a text (embedded by minidb) or any SQL expression.
- `embed(text, model, purpose)` and `vector('[...]')` are SQL functions; `embedding_column("body", 256, model="potion")` makes a generated column.
- Reflection (`inspect(engine)`, `Table(..., autoload_with=engine)`) reads minidb's `minidb_schema`: tables, columns (VECTOR as `Vector`, generated columns), primary keys, unique and check constraints, indexes (vector indexes with `minidb_vector`, `minidb_metric`, `minidb_using`).
- `isolation_level="AUTOCOMMIT"` is supported.

## LangChain

```python
from pyminidb.langchain import MiniDBVectorStore, MiniDBEmbeddings

store = MiniDBVectorStore("rag.db", vector_index=True)      # minidb embeds the texts (minilm)
store.add_texts(["my parcel never arrived", "invoice for order 1234"],
                metadatas=[{"source": "mail", "year": 2026, "tags": ["shipping"]}, {"source": "erp", "year": 2025}])
store.similarity_search("lost parcel", k=3, filter={"year": {"$gte": 2025}, "tags": "shipping"})
retriever = store.as_retriever(search_kwargs={"k": 5})
```

- No embedding service needed: by default minidb turns texts into vectors itself, in a generated column. `model="potion"` picks another built-in model; `embedding=` takes any LangChain `Embeddings` instead.
- Filters: `{"key": value}`, `$eq $ne $gt $gte $lt $lte $in $nin $exists $and $or`; nested metadata as `"a.b"`; a list value matches any of its items. They run as indexed SQL, so `k` is exact under a filter.
- `similarity_search_with_score` (distance), `similarity_search_with_relevance_scores` (0–1), `max_marginal_relevance_search`, `add_documents`, `get_by_ids`, `delete`; adding an existing id replaces it.
- `MiniDBEmbeddings(model="minilm")` is a LangChain `Embeddings` backed by minidb's models.
- `db` can also be a SQLAlchemy engine: share one engine between the vector store and LangChain's `SQLDatabase` (SQL agents) on the same file.

## Example

[`examples/catalog.py`](examples/catalog.py) is a small product catalog you can search by meaning: minidb embeds name and description itself, filters like price and stock are plain SQL, and prices are stored as exact cents, shown straight from the database.

```
python examples/catalog.py init
python examples/catalog.py search "something to keep my coffee hot" --max-price 30 --in-stock
```

## Good to know

- **One connection per database file.** minidb doesn't lock its file; two programs writing the same file lose changes. pyminidb refuses a second connection to an open file within one Python process, and the SQLAlchemy pool keeps one connection per engine (other sessions wait for it). Share one `Database`, connection or engine.
- minidb follows SQLite's SQL, without: `RETURNING`, `SAVEPOINT` (no nested ORM transactions), views, JSON functions, `COLLATE`, and kept foreign keys (accepted in `CREATE TABLE`, not stored or enforced). New ids come from the highest rowid after an INSERT.

## Development

```
pip install -e ".[test]" langchain-community
MINIDB_BIN=/path/to/minidb/minidb pytest
```

Tests run against a real minidb; tests that need its text models are skipped without them. CI builds minidb from `pmaxai/minidb` (branch `main`, or the repository variable `MINIDB_REF`).

Planned: wheels that include the minidb program, downloading the models on first use, async support, hybrid (keyword + vector) search in the LangChain store, LlamaIndex.

## License

Apache 2.0
