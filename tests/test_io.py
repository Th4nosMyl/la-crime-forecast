import duckdb
import pytest

from src.common.io import open_warehouse_connection


def test_read_only_default_rejects_write(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "warehouse.duckdb"
    duckdb.connect(str(db_path)).close()  # create the file
    monkeypatch.setattr("src.common.io.REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "src.common.io.load_config", lambda name: {"warehouse_path": "warehouse.duckdb"}
    )

    conn = open_warehouse_connection()
    with pytest.raises(duckdb.Error):
        conn.execute("CREATE TABLE t (x INTEGER)")
    conn.close()


def test_read_only_false_allows_write(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("src.common.io.REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "src.common.io.load_config", lambda name: {"warehouse_path": "warehouse.duckdb"}
    )

    conn = open_warehouse_connection(read_only=False)
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.close()


def test_mismatched_read_only_connections_raise(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("src.common.io.REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "src.common.io.load_config", lambda name: {"warehouse_path": "warehouse.duckdb"}
    )

    writer = open_warehouse_connection(read_only=False)
    try:
        with pytest.raises(duckdb.Error):
            open_warehouse_connection(read_only=True)
    finally:
        writer.close()
