"""The examples keep working: run them as a user would."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

pytestmark = pytest.mark.needs_minidb


def run(*args, db):
    r = subprocess.run([sys.executable, str(EXAMPLES / "catalog.py"), "--db", str(db), *args],
                       capture_output=True, text=True, env=dict(os.environ), timeout=120)
    return r.returncode, r.stdout + r.stderr


def test_catalog(tmp_path, models):
    db = tmp_path / "catalog.db"
    assert run("init", db=db) == (0, "created the catalog with 36 products\n")
    code, out = run("search", "something to keep my coffee hot", db=db)
    assert code == 0 and "Thermos flask" in out and "€24.90" in out
    code, out = run("search", "gift for a gardener", "--max-price", "20", "--in-stock", db=db)
    assert code == 0 and "Seed starter kit" in out and "Pruning shears" not in out  # €22.50 is filtered out
    assert "KT-1001" in run("search", "kt-1001", db=db)[1]
    assert run("add", "OF-2009", "Desk lamp", "LED lamp with dimmer", "office", "34.90", db=db)[0] == 0
    assert run("price", "OF-2009", "29,90", db=db) == (0, "OF-2009 now costs €29.90\n")
    assert "(2990 cents)" in run("show", "of-2009", db=db)[1]
    code, out = run("add", "OF-2009", "x", "y", "office", "1", db=db)
    assert code == 1 and "unique_violation" in out
    code, out = run("sql", "SELECT count(*) AS n FROM products", db=db)
    assert code == 0 and "37" in out
