"""DuckDB connection helper for data/warehouse.duckdb."""

from __future__ import annotations

import duckdb

from src.common.config import REPO_ROOT, load_config


def open_warehouse_connection(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Opens data/warehouse.duckdb (path from conf/base.yml's warehouse_path).

    read_only=True (default): the only mode usable when another
    read_only=False connection to the same file is already open in this
    process — DuckDB raises ConnectionException on a read_only mismatch
    between simultaneous connections to the same file (verified during
    Phase 3 planning review, round 16). Every read-only caller in
    src/features/ (asof.py, lags.py, rolling.py, kring.py, static_cell.py)
    never opens its own connection at all — see read_only=False below.

    read_only=False: the single writer. Only src/features/build.py calls
    this, exactly once, and passes the resulting connection into every
    sub-function it calls as their `conn` parameter. No sub-function opens
    a second connection to the same file while build.py's write connection
    is open — that combination is the one that raises the exception above.

    Every connection also gets conf/base.yml's `duckdb_memory_limit` pragma
    applied (round 17) — a clean duckdb.OutOfMemoryException
    on the DuckDB-managed side instead of an OS OOM-kill. `.get()`, not
    `[...]`: optional so tests that monkeypatch a partial config (e.g.
    tests/test_io.py) keep working without needing the key.

    `threads=2` and `preserve_insertion_order=false` (round 17, empirically
    required, not just defensive): build.py's final feature assembly join
    (dim_h3_cell x dim_date CROSS JOIN, LEFT JOIN 4 category tables +
    fourier + static) OOM'd at the default thread count even with
    memory_limit set — DuckDB's hash join builds one hash table partition
    per thread, so more threads means more peak memory for the same join,
    not just more speed. Reproduced clean on a scratch copy of the real
    warehouse: default threads -> duckdb.OutOfMemoryException on that join;
    threads=2 -> completes (peak ~6GB RSS, 82MB swap, ~170s wall clock).
    preserve_insertion_order=false is DuckDB's other standard suggestion for
    the same symptom; row order in features_cell_day was never a
    correctness requirement (no caller relies on physical row order — every
    consumer joins or filters on h3_cell/date), so disabling it is free.
    Both are fixed here, not conf/base.yml options: they are query-engine
    tuning learned from one incident, not a business parameter — YAGNI.
    """
    config = load_config("base")
    path = REPO_ROOT / config["warehouse_path"]
    conn = duckdb.connect(str(path), read_only=read_only)
    memory_limit = config.get("duckdb_memory_limit")
    if memory_limit:
        conn.execute(f"SET memory_limit='{memory_limit}'")
    conn.execute("SET threads=2")
    conn.execute("SET preserve_insertion_order=false")
    return conn
