"""Python client, DB-API driver, SQLAlchemy dialect and LangChain integration for minidb.

    import pyminidb
    db = pyminidb.Database("shop.db")            # the pyminidb client
    con = pyminidb.connect("shop.db")            # PEP 249 connection
    # SQLAlchemy: create_engine("minidb:///shop.db")
    # LangChain:  from pyminidb.langchain import MiniDBVectorStore
"""
from .client import Database, Result, Row
from .dbapi import Connection, Cursor, connect
from .errors import (
    DatabaseError,
    DataError,
    Error,
    IntegrityError,
    InterfaceError,
    InternalError,
    NotSupportedError,
    OperationalError,
    ProgrammingError,
    Warning,
)

__version__ = "0.1.0"

__all__ = [
    "Connection", "Cursor", "DataError", "Database", "DatabaseError", "Error", "IntegrityError",
    "InterfaceError", "InternalError", "NotSupportedError", "OperationalError", "ProgrammingError",
    "Result", "Row", "Warning", "connect",
]
