"""Tests run against a real minidb program: set MINIDB_BIN (or put `minidb` on the PATH).
Tests that need the text models are skipped when minidb has none."""
import os
import shutil

import pytest

BINARY = os.environ.get("MINIDB_BIN") or shutil.which("minidb")


def pytest_collection_modifyitems(config, items):
    if BINARY is None:
        skip = pytest.mark.skip(reason="minidb program not found: set MINIDB_BIN")
        for item in items:
            if "needs_minidb" in item.keywords or "needs_models" in item.keywords:
                item.add_marker(skip)


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_minidb: runs the minidb program")
    config.addinivalue_line("markers", "needs_models: needs minidb's text models")


_models = None


def have_models() -> bool:
    global _models
    if _models is None:
        import pyminidb

        with pyminidb.Database() as db:
            _models = bool(db.query("SELECT name FROM minidb_models"))
    return _models


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def models():
    if not have_models():
        pytest.skip("minidb has no text models (models/ next to the program, or MINIDB_MODELS)")
