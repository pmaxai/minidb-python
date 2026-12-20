"""SQLAlchemy types and SQL functions for minidb's vectors and text models."""
from __future__ import annotations

from typing import Any

from sqlalchemy import Column, Computed, Float, Index, func
from sqlalchemy.sql import functions
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.types import UserDefinedType

from .._sql import vector_literal


class Vector(UserDefinedType):
    """A VECTOR column. Values are lists of floats (numpy arrays are accepted when writing).

        emb = Column(Vector(384))
        select(Doc).order_by(Doc.emb.cosine_distance(embed("lost parcel"))).limit(5)
    """

    cache_ok = True

    def __init__(self, dims: int | None = None):
        self.dims = dims

    def get_col_spec(self, **kw: Any) -> str:
        return f"VECTOR({self.dims})" if self.dims else "VECTOR"

    def bind_processor(self, dialect):
        def process(value):
            if value is None:
                return None
            if hasattr(value, "tolist"):
                value = value.tolist()
            return [float(x) for x in value]

        return process

    def literal_processor(self, dialect):
        return lambda value: vector_literal(value.tolist() if hasattr(value, "tolist") else value)

    def result_processor(self, dialect, coltype):
        return None  # the driver already returns lists of floats

    @property
    def python_type(self):
        return list

    class comparator_factory(UserDefinedType.Comparator):  # noqa: N801 - SQLAlchemy's name
        def cosine_distance(self, other: Any) -> ColumnElement[float]:
            """1 − cosine similarity: 0 for the same direction."""
            return func.vec_distance_cosine(self.expr, _vector_arg(other, self.type), type_=Float)

        def l2_distance(self, other: Any) -> ColumnElement[float]:
            """Euclidean distance."""
            return func.vec_distance_l2(self.expr, _vector_arg(other, self.type), type_=Float)


def _vector_arg(value: Any, type_: Vector):
    if isinstance(value, ColumnElement) or hasattr(value, "__clause_element__"):
        return value
    if isinstance(value, str):  # a text: compare with its embedding
        return embed(value)
    from sqlalchemy import bindparam
    return bindparam(None, value, type_=type_ if isinstance(type_, Vector) else Vector())


class embed(functions.GenericFunction):  # noqa: N801 - a SQL function, used like func.embed
    """`embed(text [, model [, purpose]])`: the text's vector from minidb's built-in models."""

    type = Vector()
    inherit_cache = True
    name = "embed"


class vector(functions.GenericFunction):  # noqa: N801
    """`vector('[0.1, 0.2]')`: a vector from its text form."""

    type = Vector()
    inherit_cache = True
    name = "vector"


def embedding_column(source: str, dims: int = 384, model: str | None = None, **kw: Any) -> Column:
    """A VECTOR column that minidb fills from another column with `embed()` (a generated column).

        body = Column(Text)
        body_emb = embedding_column("body")             # minilm, 384 dimensions
        title_emb = embedding_column("title", 256, model="potion")
    """
    expr = f"embed({source}" + (f", '{model}')" if model else ")")
    return Column(Vector(dims), Computed(expr, persisted=True), **kw)


def VectorIndex(name: str, column: Any, metric: str = "cosine", using: str | None = None) -> Index:  # noqa: N802
    """`CREATE VECTOR INDEX name ON table (column) METRIC cosine|l2 [USING method]`."""
    if metric not in ("cosine", "l2"):
        raise ValueError("metric must be 'cosine' or 'l2'")
    return Index(name, column, minidb_vector=True, minidb_metric=metric, minidb_using=using)
