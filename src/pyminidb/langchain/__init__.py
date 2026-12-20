"""LangChain integration: a vector store and embeddings backed by minidb.

    from pyminidb.langchain import MiniDBVectorStore

    store = MiniDBVectorStore("rag.db")                         # minidb embeds the texts itself
    store.add_texts(["my parcel never arrived"], metadatas=[{"source": "mail", "year": 2026}])
    store.similarity_search("lost parcel", k=3, filter={"year": {"$gte": 2025}})
    retriever = store.as_retriever()

By default the texts are turned into vectors inside minidb (its built-in models: no API calls,
no extra service). Pass `embedding=` to use any LangChain `Embeddings` instead.

`db` can be a file path, a `pyminidb.Database`, or a SQLAlchemy engine for `minidb://`.
Pass the same engine to LangChain's `SQLDatabase` to use one file for both: minidb allows one
connection per database file.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from .. import _sql
from ..client import Database

__all__ = ["MiniDBEmbeddings", "MiniDBVectorStore"]


# ---------------------------------------------------------------- running SQL on any kind of db

class _Executor:
    """Runs SQL on a pyminidb Database or a SQLAlchemy engine."""

    def __init__(self, db: Any, **options: Any):
        self.engine = None
        if db is None or isinstance(db, (str, os.PathLike)):
            self.database = Database(db, **options)
        elif isinstance(db, Database):
            self.database = db
        elif hasattr(db, "dialect") and getattr(db.dialect, "name", None) == "minidb":
            self.engine, self.database = db, None
        else:
            raise TypeError("db must be a path, a pyminidb.Database or a SQLAlchemy engine for minidb://")

    def query(self, sql: str, params: Any = None) -> list[tuple]:
        if self.engine is None:
            return [tuple(r) for r in self.database.query(sql, params)]
        with self.engine.connect() as con:
            return [tuple(r) for r in con.exec_driver_sql(sql, tuple(params or ())).fetchall()]

    @contextlib.contextmanager
    def transaction(self) -> Iterator[Callable[..., None]]:
        """Yields run(sql, params=None, many=False); everything inside is one transaction."""
        if self.engine is None:
            with self.database.transaction():
                def run(sql, params=None, many=False):
                    if many:
                        cur = self.database.connection.cursor()
                        cur.executemany(sql, params)
                    else:
                        self.database.execute(sql, params)
                yield run
        else:
            with self.engine.begin() as con:
                def run(sql, params=None, many=False):
                    if many:
                        params = [tuple(p) for p in params]
                        if params:
                            con.exec_driver_sql(sql, params)
                    else:
                        con.exec_driver_sql(sql, tuple(params or ()))
                yield run


# ---------------------------------------------------------------- embeddings

class MiniDBEmbeddings(Embeddings):
    """LangChain embeddings from minidb's built-in models (no API calls).

    `db` is optional: by default an in-memory minidb is used just for embedding."""

    def __init__(self, model: str = "minilm", db: Any = None, **options: Any):
        self.model = model
        self._exec = db if isinstance(db, _Executor) else _Executor(db, **options)

    def _embed(self, texts: Sequence[str], purpose: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 256):
            chunk = texts[i:i + 256]
            values = ", ".join(f"({_sql.literal(t)})" for t in chunk)
            rows = self._exec.query(f"SELECT embed(column1, {_sql.literal(self.model)}, '{purpose}') "
                                    f"FROM (VALUES {values})")
            out += [list(r[0]) for r in rows]
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(list(texts), "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


# ---------------------------------------------------------------- metadata filters

_RANGE = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}


def _flatten(metadata: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Metadata as (key, value) pairs: nested keys joined with '.', one pair per list item."""
    for key, value in metadata.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _flatten(value, name + ".")
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                if isinstance(item, (str, int, float, bool)):
                    yield name, item
        elif isinstance(value, (str, int, float, bool)):
            yield name, value


def _type_guard(value: Any) -> str:
    # minidb compares like SQLite (numbers sort before text), so range filters stay within one type
    return ("typeof(value) IN ('integer', 'real')" if isinstance(value, (int, float))
            else "typeof(value) = 'text'")


def _compile_filter(flt: dict[str, Any], meta: str) -> tuple[str, list[Any]]:
    parts, params = [], []
    for key, cond in flt.items():
        if key in ("$and", "$or"):
            subs = [_compile_filter(f, meta) for f in cond]
            if not subs:
                continue
            joiner = " AND " if key == "$and" else " OR "
            parts.append("(" + joiner.join(s for s, _ in subs) + ")")
            for _, p in subs:
                params += p
            continue
        if key.startswith("$"):
            raise ValueError(f"unknown filter operator {key}")
        ops = cond if isinstance(cond, dict) and all(k.startswith("$") for k in cond) else {"$eq": cond}
        for op, value in ops.items():
            sub = f"SELECT doc_id FROM {meta} WHERE key = ?"
            if op == "$eq":
                parts.append(f"id IN ({sub} AND value = ?)")
                params += [key, value]
            elif op == "$ne":
                parts.append(f"id IN ({sub} AND value <> ?)")
                params += [key, value]
            elif op in _RANGE:
                parts.append(f"id IN ({sub} AND value {_RANGE[op]} ? AND {_type_guard(value)})")
                params += [key, value]
            elif op in ("$in", "$nin"):
                values = list(value)
                if not values:
                    parts.append("0" if op == "$in" else "1")
                    continue
                marks = ", ".join("?" * len(values))
                parts.append(f"id {'NOT ' if op == '$nin' else ''}IN ({sub} AND value IN ({marks}))")
                params += [key, *values]
            elif op == "$exists":
                parts.append(f"id {'' if value else 'NOT '}IN ({sub})")
                params.append(key)
            else:
                raise ValueError(f"unknown filter operator {op}")
    return (" AND ".join(parts) or "1"), params


# ---------------------------------------------------------------- the vector store

def _name(name: str) -> str:
    if not name.replace("_", "").isalnum() or name[0].isdigit():
        raise ValueError(f"not a valid table name: {name!r}")
    return name


class MiniDBVectorStore(VectorStore):
    """A LangChain vector store in a minidb table.

    db: a path (None: in memory), a `pyminidb.Database`, or a SQLAlchemy engine for minidb://.
    table: table name (a second table `<table>_meta` holds the metadata for filtering).
    embedding: a LangChain `Embeddings`; None lets minidb embed the texts with `model`.
    metric: "cosine" or "l2". vector_index: create a vector index (minidb's default method).
    Other keyword arguments go to `pyminidb.Database` when `db` is a path."""

    def __init__(self, db: Any = None, *, table: str = "langchain_documents", embedding: Embeddings | None = None,
                 model: str = "minilm", metric: str = "cosine", vector_index: bool = False, **options: Any):
        if metric not in ("cosine", "l2"):
            raise ValueError("metric must be 'cosine' or 'l2'")
        self._exec = _Executor(db, **options)
        self.table, self.meta_table = _name(table), _name(table) + "_meta"
        self.metric, self.model = metric, model
        self._external = embedding
        self._internal = MiniDBEmbeddings(model, db=self._exec)
        self._dims: int | None = None
        self._ready = False
        self._vector_index = vector_index
        self._prepare_existing()

    # -- setup
    def _prepare_existing(self) -> None:
        rows = self._exec.query("SELECT sql FROM minidb_schema WHERE type = 'table' AND name = ?", [self.table])
        if not rows:
            if self._external is None:
                dims = self._exec.query("SELECT dims FROM minidb_models WHERE name = ?", [self.model])
                if not dims:
                    raise ValueError(f"minidb has no model named {self.model!r}")
                self._create(dims[0][0])
            return
        generated = re.search(r"GENERATED\s+ALWAYS\s+AS\s*\(\s*embed\s*\(", rows[0][0], re.I) is not None
        if generated and self._external is not None:
            raise ValueError(f"table {self.table} embeds its texts inside minidb; don't pass embedding=")
        if not generated and self._external is None:
            raise ValueError(f"table {self.table} holds vectors from an external model; pass embedding=")
        self._ready = True

    def _create(self, dims: int) -> None:
        if self._external is None:
            emb = (f"embedding VECTOR({dims}) GENERATED ALWAYS AS "
                   f"(embed(text, {_sql.literal(self.model)}, 'document')) STORED")
        else:
            emb = f"embedding VECTOR({dims})"
        with self._exec.transaction() as run:
            run(f"CREATE TABLE IF NOT EXISTS {self.table} (id TEXT PRIMARY KEY, text TEXT, metadata TEXT, {emb})")
            run(f"CREATE TABLE IF NOT EXISTS {self.meta_table} (doc_id TEXT NOT NULL, key TEXT NOT NULL, value)")
            run(f"CREATE INDEX IF NOT EXISTS {self.meta_table}_kv ON {self.meta_table} (key, value)")
            run(f"CREATE INDEX IF NOT EXISTS {self.meta_table}_doc ON {self.meta_table} (doc_id)")
        if self._vector_index:
            self.create_vector_index()
        self._ready = True

    def create_vector_index(self, using: str | None = None) -> None:
        """Create the vector index (if it doesn't exist yet). `using` picks minidb's method."""
        name = f"{self.table}_embedding"
        if self._exec.query("SELECT 1 FROM minidb_schema WHERE type = 'index' AND name = ?", [name]):
            return
        with self._exec.transaction() as run:
            run(f"CREATE VECTOR INDEX {name} ON {self.table} (embedding) METRIC {self.metric}"
                + (f" USING {using}" if using else ""))

    @property
    def embeddings(self) -> Embeddings:
        return self._external if self._external is not None else self._internal

    # -- writing
    def add_texts(self, texts: Iterable[str], metadatas: list[dict] | None = None, *,
                  ids: list[str] | None = None, **kwargs: Any) -> list[str]:
        texts = list(texts)
        if not texts:
            return []
        metadatas = metadatas or [{} for _ in texts]
        ids = [str(i) if i is not None else str(uuid.uuid4()) for i in (ids or [None] * len(texts))]
        if not (len(metadatas) == len(ids) == len(texts)):
            raise ValueError("texts, metadatas and ids must have the same length")
        vectors = self._external.embed_documents(texts) if self._external is not None else None
        if not self._ready:
            self._create(len(vectors[0]))
        rows: list[tuple] = []
        for i, (doc_id, text, meta) in enumerate(zip(ids, texts, metadatas)):
            row = (doc_id, text, json.dumps(meta or {}, ensure_ascii=False, default=str))
            rows.append(row + ((vectors[i],) if vectors is not None else ()))
        meta_rows = [(doc_id, k, v) for doc_id, meta in zip(ids, metadatas) for k, v in _flatten(meta or {})]
        cols = "id, text, metadata" + (", embedding" if vectors is not None else "")
        marks = "?, ?, ?" + (", ?" if vectors is not None else "")
        with self._exec.transaction() as run:
            self._delete_in(run, ids)  # adding an existing id replaces it
            run(f"INSERT INTO {self.table} ({cols}) VALUES ({marks})", rows, many=True)
            if meta_rows:
                run(f"INSERT INTO {self.meta_table} (doc_id, key, value) VALUES (?, ?, ?)", meta_rows, many=True)
        return ids

    def _delete_in(self, run, ids: Sequence[str]) -> None:
        for i in range(0, len(ids), 500):
            chunk = list(ids[i:i + 500])
            marks = ", ".join("?" * len(chunk))
            run(f"DELETE FROM {self.table} WHERE id IN ({marks})", chunk)
            run(f"DELETE FROM {self.meta_table} WHERE doc_id IN ({marks})", chunk)

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool:
        if ids is None:
            raise ValueError("pass the ids to delete")
        if self._ready and ids:
            with self._exec.transaction() as run:
                self._delete_in(run, [str(i) for i in ids])
        return True

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        if not self._ready or not ids:
            return []
        marks = ", ".join("?" * len(ids))
        rows = self._exec.query(f"SELECT id, text, metadata FROM {self.table} WHERE id IN ({marks})",
                                [str(i) for i in ids])
        return [Document(id=r[0], page_content=r[1], metadata=json.loads(r[2] or "{}")) for r in rows]

    # -- searching
    def _target(self, query: str | Sequence[float]) -> tuple[str, list[Any]]:
        if isinstance(query, str):
            if self._external is None:
                return f"embed(?, {_sql.literal(self.model)}, 'query')", [query]
            query = self._external.embed_query(query)
        return "?", [list(query)]

    def _search(self, query: str | Sequence[float], k: int, flt: dict | None, with_vectors: bool = False):
        if not self._ready:
            return []
        target, params = self._target(query)
        where, wparams = _compile_filter(flt, self.meta_table) if flt else ("1", [])
        sql = (f"SELECT id, text, metadata, vec_distance_{self.metric}(embedding, {target}) AS distance"
               + (", embedding" if with_vectors else "")
               + f" FROM {self.table} WHERE {where} ORDER BY distance LIMIT {int(k)}")
        return self._exec.query(sql, params + wparams)

    def similarity_search_with_score(self, query: str, k: int = 4, filter: dict | None = None,  # noqa: A002
                                     **kwargs: Any) -> list[tuple[Document, float]]:
        """Documents with their distance (lower is closer)."""
        return [(self._doc(r), float(r[3])) for r in self._search(query, k, filter)]

    def similarity_search(self, query: str, k: int = 4, filter: dict | None = None,  # noqa: A002
                          **kwargs: Any) -> list[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k, filter)]

    def similarity_search_by_vector(self, embedding: list[float], k: int = 4, filter: dict | None = None,  # noqa: A002
                                    **kwargs: Any) -> list[Document]:
        return [self._doc(r) for r in self._search(embedding, k, filter)]

    def similarity_search_with_score_by_vector(self, embedding: list[float], k: int = 4,
                                               filter: dict | None = None,  # noqa: A002
                                               **kwargs: Any) -> list[tuple[Document, float]]:
        return [(self._doc(r), float(r[3])) for r in self._search(embedding, k, filter)]

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        return self._cosine_relevance_score_fn if self.metric == "cosine" else self._euclidean_relevance_score_fn

    def max_marginal_relevance_search(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5,
                                      filter: dict | None = None, **kwargs: Any) -> list[Document]:  # noqa: A002
        vector = self.embeddings.embed_query(query)
        return self.max_marginal_relevance_search_by_vector(vector, k, fetch_k, lambda_mult, filter, **kwargs)

    def max_marginal_relevance_search_by_vector(self, embedding: list[float], k: int = 4, fetch_k: int = 20,
                                                lambda_mult: float = 0.5, filter: dict | None = None,  # noqa: A002
                                                **kwargs: Any) -> list[Document]:
        import numpy as np
        from langchain_core.vectorstores.utils import maximal_marginal_relevance

        rows = self._search(embedding, fetch_k, filter, with_vectors=True)
        if not rows:
            return []
        picked = maximal_marginal_relevance(np.array(embedding, dtype=np.float32),
                                            [np.array(r[4], dtype=np.float32) for r in rows],
                                            k=min(k, len(rows)), lambda_mult=lambda_mult)
        return [self._doc(rows[i]) for i in picked]

    @staticmethod
    def _doc(row: tuple) -> Document:
        return Document(id=row[0], page_content=row[1], metadata=json.loads(row[2] or "{}"))

    @classmethod
    def from_texts(cls, texts: list[str], embedding: Embeddings | None = None, metadatas: list[dict] | None = None,
                   *, ids: list[str] | None = None, db: Any = None, **kwargs: Any) -> MiniDBVectorStore:
        store = cls(db, embedding=embedding, **kwargs)
        store.add_texts(texts, metadatas, ids=ids)
        return store
