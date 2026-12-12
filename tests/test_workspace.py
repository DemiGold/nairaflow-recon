"""Workspace lifecycle, isolation, multi-process behaviour and log privacy (etl/workspace.py)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pytest

from etl.workspace import (
    DB_FILE_NAME, InvalidWorkspaceId, WorkspaceCorrupt, WorkspaceInUse, WorkspaceManager, WorkspaceNotFound,
    new_workspace_id,
)
from tests.etl_helpers import BANK_HEADER, POS_HEADER, SALES_HEADER, csv_bytes
from utils.config import PROJECT_ROOT
from utils.logging_setup import JsonFormatter

TS = "2026-07-01T10:00:00+01:00"
SALES_A = csv_bytes(SALES_HEADER, f"A1,{TS},Ikeja,C1,Cash,1500.00,,,", f"A2,{TS},Ikeja,C1,Cash,2500.50,,,")
SALES_B = csv_bytes(SALES_HEADER, f"B1,{TS},Yaba,C9,Transfer,99999.99,,,")


def run_child(code: str, *args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code), *args], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, timeout=timeout)


# --------------------------------------------------------------------------- ids + create/reopen
def test_ids_are_unique_random_and_well_formed() -> None:
    ids = {new_workspace_id() for _ in range(1000)}
    assert len(ids) == 1000
    assert all(len(i) == 35 and i.startswith("ws_") for i in ids)


@pytest.mark.parametrize("bad", ["../etc", "ws_" + "g" * 32, "ws_" + "A" * 32, "ws_abc", "ws_" + "a" * 33,
                                 "", "ws_" + "a" * 31 + "/", "..\\ws_" + "a" * 32])
def test_invalid_ids_rejected_before_touching_disk(manager: WorkspaceManager, bad: str) -> None:
    for action in (manager.open, manager.delete, manager.db_path):
        with pytest.raises(InvalidWorkspaceId):
            action(bad)


def test_create_close_reopen_after_restart(manager: WorkspaceManager, tmp_path: Path) -> None:
    ws = manager.create()
    wid = ws.workspace_id
    assert (manager.root / wid / DB_FILE_NAME).is_file()
    ws.ingest(SALES_A, "sales_a.csv", "sales", "sales_standard")
    ws.close()
    assert not manager.is_open(wid)

    fresh = WorkspaceManager(manager.root)  # a new process/session would build a new manager
    assert fresh.list_ids() == [wid]
    with fresh.open(wid) as again:
        rec = again.records("sales")
        assert list(rec["sale_id"]) == ["A1", "A2"]
        assert list(rec["expected_amount_kobo"]) == [150000, 250050]
        assert len(again.attempts()) == 1
        assert again.verify_integrity().ok


def test_open_unknown_workspace(manager: WorkspaceManager) -> None:
    with pytest.raises(WorkspaceNotFound):
        manager.open(new_workspace_id())


def test_second_handle_in_same_process_refused(manager: WorkspaceManager) -> None:
    ws = manager.create()
    with pytest.raises(WorkspaceInUse):
        manager.open(ws.workspace_id)
    ws.close()
    manager.open(ws.workspace_id).close()  # fine once closed


def test_failed_creation_leaves_no_directory(manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch) -> None:
    import etl.workspace as wsmod

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(wsmod, "open_connection", boom)
    with pytest.raises(RuntimeError):
        manager.create()
    assert list(manager.root.iterdir()) == []


def test_connection_is_hardened(manager: WorkspaceManager) -> None:
    with manager.create() as ws:
        assert ws._q("SELECT current_setting('TimeZone')") == [("UTC",)]
        assert ws._q("SELECT current_setting('enable_external_access')") == [(False,)]
        with pytest.raises(duckdb.Error):
            ws._q("SET enable_external_access = true")  # locked
        with pytest.raises(duckdb.Error):
            ws._q("SET TimeZone = 'Africa/Lagos'")


# --------------------------------------------------------------------------- isolation
def test_two_workspaces_hold_different_records(manager: WorkspaceManager) -> None:
    a, b = manager.create(), manager.create()
    assert a.workspace_id != b.workspace_id and a.path != b.path
    a.ingest(SALES_A, "a.csv", "sales", "sales_standard")
    b.ingest(SALES_B, "b.csv", "sales", "sales_standard")
    assert list(a.records("sales")["sale_id"]) == ["A1", "A2"]
    assert list(b.records("sales")["sale_id"]) == ["B1"]
    assert a.summary()["sales_expected_kobo"] == 400050
    assert b.summary()["sales_expected_kobo"] == 9999999
    for ws in (a, b):  # no trace of the other workspace anywhere
        assert len(ws.source_rows()) == ws.summary()["source_rows"]
        assert ws.summary()["files_completed"] == 1


def test_idempotency_is_per_workspace(manager: WorkspaceManager) -> None:
    a, b = manager.create(), manager.create()
    assert a.ingest(SALES_A, "a.csv", "sales", "sales_standard").status == "COMPLETED"
    assert b.ingest(SALES_A, "a.csv", "sales", "sales_standard").status == "COMPLETED"  # not ALREADY_INGESTED
    assert a.ingest(SALES_A, "a.csv", "sales", "sales_standard").status == "ALREADY_INGESTED"


def test_sql_in_one_workspace_cannot_reach_another(manager: WorkspaceManager) -> None:
    a, b = manager.create(), manager.create()
    b.ingest(SALES_B, "b.csv", "sales", "sales_standard")
    b.close()  # closed, so any refusal below comes from the sandbox, not from a file-handle conflict
    b_path = str(b.path).replace("'", "''")
    for sql in (f"ATTACH '{b_path}' AS other (READ_ONLY)",
                f"SELECT * FROM read_csv('{b_path}')",
                f"SELECT * FROM read_text('{b_path}')",
                f"COPY sales_records TO '{b_path}.csv'"):
        with pytest.raises(duckdb.Error) as exc:
            a._q(sql)
        assert "disabled" in str(exc.value).lower() or "permission" in type(exc.value).__name__.lower()


def test_file_moved_between_workspaces_is_detected(manager: WorkspaceManager) -> None:
    a = manager.create()
    a_id = a.workspace_id
    a.close()
    impostor = new_workspace_id()
    (manager.root / impostor).mkdir()
    shutil.copy(manager.db_path(a_id), manager.db_path(impostor))
    with pytest.raises(WorkspaceCorrupt):
        manager.open(impostor)


def test_garbage_file_is_corrupt_not_crash(manager: WorkspaceManager) -> None:
    wid = new_workspace_id()
    (manager.root / wid).mkdir()
    manager.db_path(wid).write_bytes(b"this is not a database" * 100)
    with pytest.raises(WorkspaceCorrupt):
        manager.open(wid)


def test_newer_schema_refused(manager: WorkspaceManager) -> None:
    ws = manager.create()
    wid = ws.workspace_id
    ws.close()
    con = duckdb.connect(str(manager.db_path(wid)))
    con.execute("INSERT INTO schema_migrations VALUES (99, 'from the future', now())").fetchall()
    con.close()
    with pytest.raises(WorkspaceCorrupt, match="newer"):
        manager.open(wid)


# --------------------------------------------------------------------------- deletion + purge
def test_delete_removes_everything(manager: WorkspaceManager) -> None:
    ws = manager.create()
    wid = ws.workspace_id
    ws.ingest(SALES_A, "a.csv", "sales", "sales_standard")
    with pytest.raises(WorkspaceInUse):
        manager.delete(wid)  # still open
    ws.close()
    manager.delete(wid)
    assert not (manager.root / wid).exists()
    assert manager.list_ids() == []
    with pytest.raises(WorkspaceNotFound):
        manager.delete(wid)
    with pytest.raises(WorkspaceNotFound):
        manager.open(wid)


def test_delete_leaves_other_workspaces_intact(manager: WorkspaceManager) -> None:
    a, b = manager.create(), manager.create()
    b.ingest(SALES_B, "b.csv", "sales", "sales_standard")
    b_id = b.workspace_id
    a.close()
    b.close()
    manager.delete(a.workspace_id)
    with manager.open(b_id) as again:
        assert list(again.records("sales")["sale_id"]) == ["B1"]


def test_purge_expired(manager: WorkspaceManager) -> None:
    old, busy, fresh = manager.create(), manager.create(), manager.create()
    old_id, fresh_id = old.workspace_id, fresh.workspace_id
    old.close()
    fresh.close()
    later = datetime.now(timezone.utc) + timedelta(hours=48)
    report = manager.purge_expired(ttl=timedelta(hours=24), now=later)
    assert old_id in report.deleted and fresh_id in report.deleted
    assert report.in_use == [busy.workspace_id]  # open workspaces are never purged
    report2 = manager.purge_expired(ttl=timedelta(hours=24))
    assert report2.deleted == [] and report2.in_use == [busy.workspace_id]
    busy.close()
    report3 = manager.purge_expired(ttl=timedelta(hours=24))
    assert report3.kept == [busy.workspace_id]


# --------------------------------------------------------------------------- other processes
LOCK_HOLDER = """
    import sys
    from pathlib import Path
    from etl.workspace import WorkspaceManager
    m = WorkspaceManager(Path(sys.argv[1]))
    ws = m.open(sys.argv[2])
    print("READY", flush=True)
    sys.stdin.readline()
    ws.close()
"""


def test_other_process_cannot_open_or_delete_while_held(manager: WorkspaceManager) -> None:
    ws = manager.create()
    wid = ws.workspace_id
    ws.close()
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent(LOCK_HOLDER), str(manager.root), wid],
                              cwd=PROJECT_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "READY"
        with pytest.raises(WorkspaceInUse):
            manager.open(wid)
        with pytest.raises(WorkspaceInUse):
            manager.delete(wid)
        assert manager.purge_expired(ttl=timedelta(0)).in_use == [wid]
        with pytest.raises(duckdb.IOException):  # even read-only access is blocked by the writer
            duckdb.connect(str(manager.db_path(wid)), read_only=True)
    finally:
        assert holder.stdin is not None
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.wait(timeout=30)
    with manager.open(wid) as ws2:  # released when the other process closed it
        assert ws2.summary()["attempts"] == 0


def test_two_readonly_processes_after_writer_closes(manager: WorkspaceManager) -> None:
    ws = manager.create()
    ws.ingest(SALES_A, "a.csv", "sales", "sales_standard")
    path = str(ws.path)
    ws.close()
    reader = ("import duckdb, sys, time\nc = duckdb.connect(sys.argv[1], read_only=True)\ntime.sleep(1.5)\n"
              "print(c.execute('select count(*) from sales_records').fetchall()[0][0])")
    procs = [subprocess.Popen([sys.executable, "-c", reader, path], stdout=subprocess.PIPE, text=True)
             for _ in range(2)]
    assert [p.communicate(timeout=60)[0].strip() for p in procs] == ["2", "2"]


# --------------------------------------------------------------------------- privacy
def test_logs_contain_no_ids_names_or_account_numbers(manager: WorkspaceManager,
                                                      caplog: pytest.LogCaptureFixture) -> None:
    secret_account = "0123456789"
    customer = "CHIAMAKA NWOSU-EZE"
    bank = csv_bytes(BANK_HEADER,
                     f'R1,2026-07-01,TRF FROM {customer},"15,000.00",,"115,000.00",DEMO BANK,{secret_account}')
    file_name = "statement_for_chiamaka_0123456789.csv"
    caplog.set_level(logging.DEBUG, logger="nairaflow")
    ws = manager.create()
    ws.ingest(bank, file_name, "bank", "bank_standard")
    ws.ingest(csv_bytes(POS_HEADER, "bad,row"), "pos_for_chiamaka.csv", "pos", "pos_standard")
    wid = ws.workspace_id
    ws.close()
    manager.delete(wid)
    text = "\n".join(JsonFormatter().format(r) for r in caplog.records)
    assert caplog.records, "expected log output"
    for secret in (wid, secret_account, customer, "chiamaka", file_name):
        assert secret.lower() not in text.lower(), secret


def test_full_account_number_never_stored(manager: WorkspaceManager) -> None:
    bank = csv_bytes(BANK_HEADER, 'R1,2026-07-01,TRF IN,"15,000.00",,"115,000.00",DEMO BANK,0123456789',
                     'R2,2026-07-01,BAD,,,"115,000.00",DEMO BANK,0123456789')  # R2 rejected, raw kept
    with manager.create() as ws:
        ws.ingest(bank, "s.csv", "bank", "bank_standard")
        dump = " ".join(str(v) for t in ("source_rows", "bank_lines", "ingestion_issues", "ingestion_outcomes")
                        for row in ws._q(f"SELECT * FROM {t}") for v in row)
        assert "0123456789" not in dump and "******6789" in dump
        assert len(ws.rejected_rows()) == 1
