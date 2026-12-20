"""The LangChain vector store and embeddings."""
import pytest

pytest.importorskip("langchain_core")
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

from pyminidb.langchain import MiniDBEmbeddings, MiniDBVectorStore  # noqa: E402

pytestmark = pytest.mark.needs_minidb

TEXTS = ["my parcel never arrived", "the weather is sunny today", "where is my package?",
         "invoice for order 1234", "it rained all day"]
METAS = [{"source": "mail", "year": 2026, "tags": ["shipping", "complaint"]}, {"source": "web", "year": 2024},
         {"source": "mail", "year": 2025, "tags": ["shipping"]}, {"source": "erp", "year": 2026, "team": {"name": "billing"}},
         {"source": "web", "year": 2023, "score": 0.5}]
IDS = ["a", "b", "c", "d", "e"]


@pytest.fixture
def fake_store():
    return MiniDBVectorStore(embedding=DeterministicFakeEmbedding(size=16), table="docs")


def ids_for(store, flt):
    return sorted(d.id for d in store.similarity_search("anything", k=10, filter=flt))


@pytest.mark.parametrize("flt, expected", [
    ({"source": "mail"}, ["a", "c"]),
    ({"source": {"$eq": "web"}}, ["b", "e"]),
    ({"source": {"$ne": "web"}}, ["a", "c", "d"]),
    ({"year": {"$gt": 2025}}, ["a", "d"]),
    ({"year": {"$gte": 2025}}, ["a", "c", "d"]),
    ({"year": {"$lt": 2024}}, ["e"]),
    ({"year": {"$lte": 2024}}, ["b", "e"]),
    ({"source": {"$in": ["erp", "web"]}}, ["b", "d", "e"]),
    ({"source": {"$nin": ["erp", "web"]}}, ["a", "c"]),
    ({"source": {"$in": []}}, []),
    ({"tags": "shipping"}, ["a", "c"]),
    ({"tags": {"$exists": False}}, ["b", "d", "e"]),
    ({"team.name": "billing"}, ["d"]),
    ({"score": {"$gte": 0.5}}, ["e"]),
    ({"source": "mail", "year": 2025}, ["c"]),
    ({"$or": [{"year": 2023}, {"source": "erp"}]}, ["d", "e"]),
    ({"$and": [{"source": "web"}, {"year": {"$gt": 2023}}]}, ["b"]),
    ({"year": {"$gt": "2000"}}, []),  # text never matches a number
])
def test_filters(fake_store, flt, expected):
    fake_store.add_texts(TEXTS, METAS, ids=IDS)
    assert ids_for(fake_store, flt) == expected


def test_external_embeddings(fake_store):
    fake_store.add_texts(TEXTS, METAS, ids=IDS)
    assert fake_store.similarity_search(TEXTS[3], k=1)[0].id == "d"  # the same text gives the same vector
    doc, score = fake_store.similarity_search_with_score(TEXTS[1], k=1)[0]
    assert doc.id == "b" and doc.metadata == METAS[1] and score == pytest.approx(0, abs=1e-5)
    vec = fake_store.embeddings.embed_query(TEXTS[2])
    assert fake_store.similarity_search_by_vector(vec, k=1)[0].id == "c"


def test_upsert_delete_get(fake_store):
    fake_store.add_texts(TEXTS, METAS, ids=IDS)
    fake_store.add_texts(["replaced"], [{"source": "new"}], ids=["a"])
    assert [(d.page_content, d.metadata) for d in fake_store.get_by_ids(["a"])] == [("replaced", {"source": "new"})]
    assert ids_for(fake_store, {"source": "mail"}) == ["c"]
    fake_store.delete(["b", "zzz"])
    assert sorted(d.id for d in fake_store.get_by_ids(IDS)) == ["a", "c", "d", "e"]
    with pytest.raises(ValueError):
        fake_store.delete()


def test_add_documents_and_retriever(fake_store):
    fake_store.add_documents([Document(page_content=t, metadata=m, id=i) for t, m, i in zip(TEXTS, METAS, IDS)])
    assert [d.id for d in fake_store.as_retriever(search_kwargs={"k": 1}).invoke(TEXTS[4])] == ["e"]


def test_mmr(fake_store):
    pytest.importorskip("numpy")
    fake_store.add_texts(TEXTS, METAS, ids=IDS)
    docs = fake_store.max_marginal_relevance_search(TEXTS[0], k=3, fetch_k=5)
    assert len(docs) == 3 and docs[0].id == "a"


def test_persisted_store_reopens(db_path):
    fake = DeterministicFakeEmbedding(size=8)
    store = MiniDBVectorStore(db_path, embedding=fake)
    store.add_texts(TEXTS[:2], ids=["x", "y"])
    store._exec.database.close()
    again = MiniDBVectorStore(db_path, embedding=fake)
    assert sorted(d.id for d in again.get_by_ids(["x", "y"])) == ["x", "y"]
    with pytest.raises(ValueError, match="external model"):
        MiniDBVectorStore(again._exec.database)


def test_builtin_embeddings_store(models):
    store = MiniDBVectorStore(vector_index=True)
    store.add_texts(TEXTS, METAS, ids=IDS)
    found = store.similarity_search_with_relevance_scores("lost parcel", k=2)
    assert [d.id for d, _ in found] == ["a", "c"] and 0 < found[1][1] < found[0][1] <= 1
    assert [d.id for d in store.similarity_search("lost parcel", k=5, filter={"year": 2025})] == ["c"]
    assert isinstance(store.embeddings, MiniDBEmbeddings)
    assert len(store.embeddings.embed_query("hello")) == 384


def test_minidb_embeddings(models):
    emb = MiniDBEmbeddings(model="potion")
    assert [len(v) for v in emb.embed_documents(["a", "b"])] == [256, 256]
    assert len(emb.embed_query("hello")) == 256


def test_from_texts_with_builtin_model(models):
    store = MiniDBVectorStore.from_texts(TEXTS, metadatas=METAS, ids=IDS, model="potion", table="kb")
    assert store.similarity_search("package", k=1)[0].id == "c"


def test_shared_engine_with_sql_database(db_path, models):
    sa = pytest.importorskip("sqlalchemy")
    engine = sa.create_engine(f"minidb:///{db_path}")
    with engine.begin() as c:
        c.exec_driver_sql("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, total REAL)")
        c.exec_driver_sql("INSERT INTO orders (customer, total) VALUES ('Anna', 12.5), ('Ben', 99.0)")
    store = MiniDBVectorStore(engine, table="kb")
    store.add_texts(TEXTS[:3], ids=IDS[:3])
    assert store.similarity_search("lost parcel", k=1)[0].id == "a"
    try:
        from langchain_community.utilities import SQLDatabase
    except ImportError:
        return
    sqldb = SQLDatabase(engine, ignore_tables=["kb", "kb_meta"])
    assert sqldb.get_usable_table_names() == ["orders"]
    assert "CREATE TABLE orders" in sqldb.get_table_info()
    assert "Ben" in sqldb.run("SELECT customer FROM orders ORDER BY total DESC LIMIT 1")
