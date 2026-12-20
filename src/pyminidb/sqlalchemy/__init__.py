"""SQLAlchemy support: the `minidb://` dialect plus vector types and functions.

    from sqlalchemy import create_engine, select
    from pyminidb.sqlalchemy import Vector, VectorIndex, embed, embedding_column

    engine = create_engine("minidb:///shop.db")
"""
from .dialect import MiniDBDialect
from .types import Vector, VectorIndex, embed, embedding_column, vector

__all__ = ["MiniDBDialect", "Vector", "VectorIndex", "embed", "embedding_column", "vector"]
