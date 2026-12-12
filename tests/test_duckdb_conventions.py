"""Executable checks of the DuckDB conventions documented in docs/02 §3.

These tests pin the behaviour of the installed DuckDB so that an upgrade which
changes it fails loudly here, before Phase 3 storage code depends on it.

Convention under test:
    con.execute(sql, params).fetchall()   # one fully-consumed result per statement
    parameterised SQL only; money as BIGINT kobo; timestamps as TIMESTAMPTZ (UTC)
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from utils.config import PROJECT_ROOT


def test_installed_version_matches_pin() -> None:
    pin = re.search(r"^duckdb==(\S+)", (PROJECT_ROOT / "requirements.txt").read_text(), re.M)
    assert pin is not None
    assert duckdb.__version__ == pin.group(1)


def test_execute_fetchall_is_the_supported_pattern() -> None:
    con = duckdb.connect(":memory:")
    assert con.execute("SELECT 1 + 1").fetchall() == [(2,)]


def test_relations_no_longer_have_fetchone() -> None:
    """DuckDB 2.0 change: relation objects do not keep results, so no fetchone()."""
    with pytest.raises(AttributeError):
        duckdb.sql("SELECT 1").fetchone()  # type: ignore[attr-defined]


def test_unfinished_result_blocks_register_executemany_and_sql() -> None:
    """DuckDB 2.0: an unconsumed result makes register/executemany/sql raise."""
    for action in (
        lambda c: c.register("t", pd.DataFrame({"a": [1]})),
        lambda c: c.executemany("CREATE TABLE IF NOT EXISTS x (a INTEGER)", []),
        lambda c: c.sql("SELECT 1").fetchall(),  # relations are lazy: raises when fetched
    ):
        con = duckdb.connect(":memory:")
        con.execute("SELECT * FROM range(3)")  # result left unconsumed
        with pytest.raises(duckdb.Error):
            action(con)


def test_new_execute_silently_discards_unfinished_result() -> None:
    """DuckDB 2.0 hazard: a second execute() drops the first result WITHOUT an error.

    This is the strongest reason for the convention: a forgotten fetch would
    lose rows silently, which the project rules forbid.
    """
    con = duckdb.connect(":memory:")
    first = con.execute("SELECT * FROM range(3)")
    assert con.execute("SELECT 42").fetchall() == [(42,)]
    assert first.fetchall() == []  # the three rows are gone, no exception


def test_convention_never_hits_either_behaviour() -> None:
    con2 = duckdb.connect(":memory:")
    assert con2.execute("SELECT * FROM range(3)").fetchall() == [(0,), (1,), (2,)]
    assert con2.execute("SELECT 42").fetchall() == [(42,)]


def test_parameterised_queries() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE t (ref VARCHAR, amount_kobo BIGINT)").fetchall()
    con.executemany("INSERT INTO t VALUES (?, ?)", [("012345678901", 995_000), ("O'BRIEN; DROP", 5)])
    rows = con.execute("SELECT amount_kobo FROM t WHERE ref = ?", ["012345678901"]).fetchall()
    assert rows == [(995_000,)]
    assert con.execute("SELECT count(*) FROM t").fetchall() == [(2,)]  # table survived the hostile string


def test_bigint_kobo_is_exact_beyond_32_bits() -> None:
    con = duckdb.connect(":memory:")
    big = 9_000_000_000_000_00  # NGN 9 trillion in kobo: far beyond 2**31
    con.register("amounts", pd.DataFrame({"amount_kobo": pd.array([big, 1, 2], dtype="int64")}))
    total, typ = con.execute("SELECT sum(amount_kobo)::BIGINT, typeof(sum(amount_kobo)::BIGINT) FROM amounts").fetchall()[0]
    assert (total, typ) == (big + 3, "BIGINT")


def test_timestamptz_round_trip_in_utc() -> None:
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC'").fetchall()
    wat = timezone(timedelta(hours=1))
    local = datetime(2026, 7, 1, 11, 55, 5, tzinfo=wat)
    con.execute("CREATE TABLE ts (t TIMESTAMPTZ)").fetchall()
    con.execute("INSERT INTO ts VALUES (?)", [local]).fetchall()
    (back,) = con.execute("SELECT t FROM ts").fetchall()[0]
    assert back == local  # same instant
    assert back.utcoffset() == timedelta(0)  # returned in session zone UTC


def test_separate_database_files_are_isolated(tmp_path: Path) -> None:
    a = duckdb.connect(str(tmp_path / "session_a.duckdb"))
    b = duckdb.connect(str(tmp_path / "session_b.duckdb"))
    a.execute("CREATE TABLE secret (x INTEGER)").fetchall()
    tables_b = b.execute("SELECT table_name FROM information_schema.tables").fetchall()
    assert ("secret",) not in tables_b
    a.close()
    b.close()
