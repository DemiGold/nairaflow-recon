"""Analytical storage (etl/database.py, etl/storage_schema.py): persistence, integrity, duplicates."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from datetime import date, datetime, timedelta, timezone

import duckdb
import numpy as np
import pandas as pd
import pytest

import etl.database as dbmod
from etl.database import IngestionFailed, Workspace, content_fingerprint
from etl.pipeline import IngestOptions, ingest_file
from etl.profiles import load_profile_by_name
from etl.storage_schema import ALL_TABLES, STORAGE_ONLY_COLUMNS, TYPED_TABLES
from etl.validation import all_record_columns
from etl.workspace import WorkspaceManager
from tests.conftest import SampleData
from tests.etl_helpers import BANK_HEADER, POS_HEADER, SALES_HEADER, csv_bytes
from utils.config import PROJECT_ROOT
from utils.money import naira_to_kobo

TS = "2026-07-01T10:00:00+01:00"
SALES = csv_bytes(SALES_HEADER, f"S1,{TS},Ikeja,C1,Cash,1500.00,,,", f"S2,{TS},Ikeja,C1,POS,2500.50,,123456789012,T1")
ACCT = "DEMO BANK,******4821"


def sample_bytes(sample: SampleData, key: str) -> bytes:
    return sample.result.files[key].read_bytes()


def python_value(v):
    """Comparable plain-Python form of a pandas cell."""
    if v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if isinstance(v, np.integer):
        return int(v)
    return v


# --------------------------------------------------------------------------- schema
def test_typed_tables_cover_exactly_the_pipeline_columns() -> None:
    for source, table in TYPED_TABLES.items():
        stored = [c for c in table.column_names if c not in STORAGE_ONLY_COLUMNS]
        assert stored == all_record_columns(source), source


def test_money_columns_are_bigint_and_time_columns_tz_aware() -> None:
    for table in ALL_TABLES:
        for col in table.columns:
            if col.name.endswith("_kobo"):
                assert col.sql_type == "BIGINT", (table.name, col.name)
            if col.name.endswith(("_utc", "_at")):
                assert col.sql_type == "TIMESTAMPTZ", (table.name, col.name)


def test_empty_workspace(manager: WorkspaceManager) -> None:
    with manager.create() as ws:
        s = ws.summary()
        assert s["attempts"] == 0 and s["source_rows"] == 0 and s["sales_expected_kobo"] == 0
        for source, table in TYPED_TABLES.items():
            df = ws.records(source)
            assert df.empty and set(table.column_names) <= set(df.columns)
        assert ws.rejected_rows().empty and ws.issues().empty and ws.duplicate_candidates().empty
        rep = ws.verify_integrity()
        assert rep.ok and rep.rows_checked == 0 and rep.incomplete_attempts == []


def test_header_only_file(manager: WorkspaceManager) -> None:
    with manager.create() as ws:
        stored = ws.ingest(csv_bytes(SALES_HEADER), "empty.csv", "sales", "sales_standard")
        assert stored.status in ("COMPLETED", "FILE_REJECTED")
        assert ws.summary()["source_rows"] == 0
        assert ws.attempts()["status"].tolist() == [stored.status]
        assert ws.verify_integrity().ok


# --------------------------------------------------------------------------- round trips
def test_sample_files_round_trip_exactly(manager: WorkspaceManager, sample: SampleData) -> None:
    """Every canonical value read back equals what the pipeline produced (all three sources)."""
    with manager.create() as ws:
        for source, key in (("sales", "store_sales"), ("pos", "pos_logs"), ("bank", "bank_statement")):
            stored = ws.ingest(sample_bytes(sample, key), f"{key}.csv", source, f"{source}_standard")
            assert stored.status == "COMPLETED"
            expected = stored.result.accepted.reset_index(drop=True)
            got = ws.records(source).reset_index(drop=True)
            assert len(got) == len(expected) == stored.result.record.rows_accepted
            for col in ["record_uid", "source_row", "source_line", *all_record_columns(source), "row_status",
                        "duplicate_status"]:
                a = [python_value(v) for v in expected[col]]
                b = [python_value(v) for v in got[col]]
                assert a == b, (source, col)
        s = ws.summary()
        assert s["sales_expected_kobo"] == sum(naira_to_kobo(x) for x in sample.sales["expected_amount_ngn"])
        assert s["bank_credit_kobo"] == sum(naira_to_kobo(x) for x in sample.bank["credit_amount_ngn"] if x)
        assert s["bank_debit_kobo"] == sum(naira_to_kobo(x) for x in sample.bank["debit_amount_ngn"] if x)


def test_money_extremes_exact(manager: WorkspaceManager) -> None:
    amounts = ["0.01", "0.10", "1.00", "9999999.99", '"1,000,000,000.07"', "92233720368547.75"]
    data = csv_bytes(SALES_HEADER, *(f"M{i},{TS},Ikeja,C1,Cash,{a},,," for i, a in enumerate(amounts)))
    with manager.create() as ws:
        ws.ingest(data, "m.csv", "sales", "sales_standard")
        got = [int(v) for v in ws.records("sales")["expected_amount_kobo"]]
        assert got == [1, 10, 100, 999999999, 100000000007, 9223372036854775]
        assert ws.summary()["sales_expected_kobo"] == sum(got)  # SUM stays exact (no float)
        assert ws._q("SELECT typeof(expected_amount_kobo) FROM sales_records LIMIT 1") == [("BIGINT",)]


def test_timestamps_and_business_dates_round_trip(manager: WorkspaceManager) -> None:
    data = csv_bytes(
        SALES_HEADER,
        "T1,2026-07-01T23:30:00+01:00,Ikeja,C1,Cash,100,,,",     # late evening WAT
        "T2,2026-07-01T23:30:00Z,Ikeja,C1,Cash,100,,,",          # 00:30 on 2 July in Lagos
        "T3,2026-07-01 23:30:00,Ikeja,C1,Cash,100,,,",           # naive -> profile timezone (Lagos)
        "T4,2026-07-01T10:15:30.123456+01:00,Ikeja,C1,Cash,100,,,",  # microseconds
    )
    with manager.create() as ws:
        stored = ws.ingest(data, "t.csv", "sales", "sales_standard")
        got = ws.records("sales").set_index("sale_id")
        exp = stored.result.accepted.set_index("sale_id")
        assert str(got["transaction_timestamp_utc"].dt.tz) == "UTC"
        for sid in ("T1", "T2", "T3", "T4"):
            assert got.loc[sid, "transaction_timestamp_utc"] == exp.loc[sid, "transaction_timestamp_utc"]
            assert got.loc[sid, "transaction_timestamp_raw"] == exp.loc[sid, "transaction_timestamp_raw"]
            assert got.loc[sid, "transaction_timestamp_tz_source"] == exp.loc[sid, "transaction_timestamp_tz_source"]
        assert got.loc["T1", "transaction_timestamp_utc"] == datetime(2026, 7, 1, 22, 30, tzinfo=timezone.utc)
        assert got.loc["T2", "business_date"] == date(2026, 7, 2)
        assert got.loc["T1", "business_date"] == date(2026, 7, 1)
        assert got.loc["T4", "transaction_timestamp_utc"].microsecond == 123456
        # the stored instant does not depend on the reader's session timezone
        assert ws._q("SELECT epoch_us(transaction_timestamp_utc) FROM sales_records s JOIN source_rows r"
                     " USING (record_uid) WHERE sale_id = 'T1'") == [(1782945000000000,)]


def test_pos_with_null_optional_fields_round_trips(manager: WorkspaceManager) -> None:
    data = csv_bytes(POS_HEADER,
                     ",2HLKK001,000000000001,2026-07-01 23:30:00,,2000.00,,,approved,HARMATTANPAY",
                     "TX9,2SSUR001,,2026-07-01T10:00:00+01:00,2026-07-02T10:00:00+01:00,3300.00,0.00,3300.00,Paid,SAVANNAPOS")
    with manager.create() as ws:
        ws.ingest(data, "p.csv", "pos", "pos_standard")
        got = ws.records("pos")
        assert got["fee_deducted_kobo"].isna().tolist() == [True, False]
        assert got["fee_deducted_kobo"].iloc[1] == 0
        assert got["settlement_time_utc"].isna().tolist() == [True, False]
        assert got["status"].tolist() == ["APPROVED", "SETTLED"]
        assert got["transaction_type"].tolist() == ["PAYMENT", "PAYMENT"]
        assert ws.verify_integrity().ok


# --------------------------------------------------------------------------- rejected rows + traceability
def test_rejected_rows_kept_with_original_text(manager: WorkspaceManager) -> None:
    data = csv_bytes(SALES_HEADER, f"S1,{TS},Ikeja,C1,Cash,1500.00,,,",
                     f"S2,{TS},Ikeja,C1,Cash,(500.00),refund,,",       # refund -> rejected in Phase 2
                     "S3,31/02/2026,Ikeja,C1,Cash,100,,,")              # impossible date
    with manager.create() as ws:
        stored = ws.ingest(data, "mixed.csv", "sales", "sales_standard")
        rec = stored.result.record
        assert (rec.rows_read, rec.rows_accepted, rec.rows_rejected) == (3, 1, 2)
        rej = ws.rejected_rows()
        assert rej["source_row"].tolist() == [2, 3] and set(rej["file_name"]) == {"mixed.csv"}
        assert len(ws.source_rows()) == 3 and len(ws.records("sales")) == 1
        t = ws.trace(rej["record_uid"].iloc[0])
        assert t["raw"]["expected_amount_ngn"] == "(500.00)" and t["row_status"] == "INVALID"
        assert "E_AMOUNT_NONPOSITIVE" in {i["code"] for i in t["issues"]}
        assert t["file_name"] == "mixed.csv" and t["source_line"] == 3
        att = ws.attempts().iloc[0]
        assert (att["rows_read"], att["rows_accepted"], att["rows_rejected"]) == (3, 1, 2)


def test_non_completed_outcomes_recorded_without_rows(manager: WorkspaceManager) -> None:
    ambiguous = csv_bytes(BANK_HEADER, f"R1,01/02/2026,X,100.00,,,{ACCT}", f"R2,03/04/2026,Y,100.00,,,{ACCT}")
    with manager.create() as ws:
        a = ws.ingest(ambiguous, "amb.csv", "bank", "bank_standard")  # date_order = auto -> ask
        b = ws.ingest(b"%PDF-1.4 not a csv", "statement.pdf", "bank", "bank_standard")
        assert (a.status, b.status) == ("NEEDS_CLARIFICATION", "FILE_REJECTED")
        assert ws.summary()["source_rows"] == 0 and ws.summary()["files_completed"] == 0
        assert ws.attempts()["status"].tolist() == ["NEEDS_CLARIFICATION", "FILE_REJECTED"]
        clar, rej = ws._q("SELECT clarifications_json, record_json FROM ingestion_outcomes ORDER BY attempt_id")
        assert "C_DATE_ORDER_AMBIGUOUS" in clar[0] and "F_UNSUPPORTED_TYPE" in rej[1]
        # answering the question is not blocked by idempotency (the file never completed)
        again = ws.ingest(ambiguous, "amb.csv", "bank", "bank_standard",
                          options=IngestOptions(date_orders={"value_date": "DMY"}))
        assert again.status == "COMPLETED"
        assert ws.records("bank")["value_date"].tolist() == [date(2026, 2, 1), date(2026, 4, 3)]


# --------------------------------------------------------------------------- idempotency + overwrite prevention
def test_persistent_idempotency_survives_restart(manager: WorkspaceManager) -> None:
    ws = manager.create()
    wid = ws.workspace_id
    first = ws.ingest(SALES, "day1.csv", "sales", "sales_standard")
    ws.close()
    with WorkspaceManager(manager.root).open(wid) as again:
        dup = again.ingest(SALES, "renamed_copy.csv", "sales", "sales_standard")  # same bytes, new name
        assert dup.status == "ALREADY_INGESTED" and dup.result.records.empty
        assert f"attempt {first.attempt_id}" in dup.result.record.file_warnings[0]["message"]
        assert again.summary()["sales_records"] == 2 and again.summary()["files_completed"] == 1
        assert again.attempts()["status"].tolist() == ["COMPLETED", "ALREADY_INGESTED"]
        assert again.attempts()["file_name"].tolist() == ["day1.csv", "renamed_copy.csv"]


def test_database_rejects_overwrites_and_orphans(manager: WorkspaceManager) -> None:
    with manager.create() as ws:
        ws.ingest(SALES, "s.csv", "sales", "sales_standard")
        uid = ws.records("sales")["record_uid"].iloc[0]
        before = ws._q("SELECT * FROM sales_records ORDER BY record_uid")
        with pytest.raises(duckdb.ConstraintException):  # same primary key -> refused, not replaced
            ws._q("INSERT INTO sales_records SELECT * FROM sales_records WHERE record_uid = ?", [uid])
        with pytest.raises(duckdb.ConstraintException):  # completed file cannot complete twice
            ws._q("INSERT INTO completed_ingestions SELECT source_file_id, 99, now() FROM completed_ingestions")
        with pytest.raises(duckdb.ConstraintException):  # a typed row needs its source row
            ws._q("INSERT INTO sales_records SELECT * REPLACE ('sales:000000000000:1' AS record_uid)"
                  " FROM sales_records LIMIT 1")
        with pytest.raises(duckdb.ConstraintException):  # referenced source rows cannot be deleted
            ws._q("DELETE FROM source_rows WHERE record_uid = ?", [uid])
        with pytest.raises(duckdb.ConstraintException):  # negative money refused
            ws._q("INSERT INTO source_files VALUES ('sales:' || repeat('a', 64), 'sales', repeat('a', 64), -1,"
                  " 'x', now())")
        assert ws._q("SELECT * FROM sales_records ORDER BY record_uid") == before


def test_api_has_no_mutation_operations() -> None:
    public = {n for n in dir(Workspace) if not n.startswith("_")}
    assert not {n for n in public if n.startswith(("update", "delete", "replace", "remove", "edit", "set"))}


def test_out_of_band_tampering_is_detected(manager: WorkspaceManager) -> None:
    with manager.create() as ws:
        ws.ingest(SALES, "s.csv", "sales", "sales_standard")
        assert ws.verify_integrity().ok
        # DuckDB has no triggers, so raw SQL CAN change a non-key column ...
        ws._q("UPDATE sales_records SET expected_amount_kobo = expected_amount_kobo + 100 WHERE sale_id = 'S1'")
        ws._q("DELETE FROM ingestion_issues")
        rep = ws.verify_integrity()
        # ... but the change is detected by recomputing the content fingerprint
        assert not rep.ok and any("fingerprint" in p for p in rep.problems)


def test_fingerprint_is_canonical_not_textual() -> None:
    base = {"sale_id_norm": "S1", "transaction_timestamp_utc": pd.Timestamp("2026-07-01 09:00", tz="UTC"),
            "branch_name": "Ikeja", "cashier_id": "C1", "payment_method": "CASH", "expected_amount_kobo": 500000,
            "reference_note": "", "payment_reference_norm": "", "terminal_id_norm": ""}
    same_instant = dict(base, transaction_timestamp_utc=datetime(2026, 7, 1, 10, 0,
                                                                 tzinfo=timezone(timedelta(hours=1))))
    assert content_fingerprint("sales", base) == content_fingerprint("sales", same_instant)
    assert content_fingerprint("sales", base) != content_fingerprint("sales", dict(base, expected_amount_kobo=500001))
    assert content_fingerprint("sales", base) != content_fingerprint("pos", base)


# --------------------------------------------------------------------------- failures + interruption
def test_failure_mid_persist_leaves_nothing(manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = manager.create()

    def boom(self, source_type, df):
        raise RuntimeError("simulated disk error after source rows were inserted")

    monkeypatch.setattr(Workspace, "_insert_typed", boom)
    with pytest.raises(IngestionFailed) as exc:
        ws.ingest(SALES, "s.csv", "sales", "sales_standard")
    assert exc.value.error_class == "RuntimeError"
    s = ws.summary()
    assert (s["source_rows"], s["sales_records"], s["files_completed"]) == (0, 0, 0)
    att = ws.attempts()
    assert att["status"].tolist() == ["FAILED"] and att["error_class"].tolist() == ["RuntimeError"]
    assert ws.issues().empty
    monkeypatch.undo()
    retry = ws.ingest(SALES, "s.csv", "sales", "sales_standard")  # a failure never poisons idempotency
    assert retry.status == "COMPLETED" and ws.summary()["sales_records"] == 2
    assert ws.verify_integrity().ok
    ws.close()


def test_pipeline_crash_recorded_as_failed(manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*a, **k):
        raise AssertionError("read != accepted + rejected")

    monkeypatch.setattr(dbmod, "ingest_file", broken)
    with manager.create() as ws:
        with pytest.raises(IngestionFailed):
            ws.ingest(SALES, "s.csv", "sales", "sales_standard")
        assert ws.attempts()["error_class"].tolist() == ["AssertionError"]
        assert ws.summary()["source_rows"] == 0


CRASHER = """
    import os, sys
    from pathlib import Path
    from etl.database import Workspace
    from etl.workspace import WorkspaceManager
    def die(self, source_type, df):
        os._exit(3)  # power cut: no rollback, no cleanup, no outcome
    Workspace._insert_typed = die
    ws = WorkspaceManager(Path(sys.argv[1])).open(sys.argv[2])
    ws.ingest(Path(sys.argv[3]).read_bytes(), "s.csv", "sales", "sales_standard")
"""


def test_process_crash_mid_transaction(manager: WorkspaceManager, tmp_path) -> None:
    ws = manager.create()
    wid = ws.workspace_id
    ws.close()
    f = tmp_path / "s.csv"
    f.write_bytes(SALES)
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(CRASHER), str(manager.root), wid, str(f)],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 3, proc.stderr
    with manager.open(wid) as ws2:
        s = ws2.summary()
        assert (s["source_rows"], s["sales_records"], s["files_completed"]) == (0, 0, 0)
        assert ws2.attempts()["status"].tolist() == ["INCOMPLETE"]  # the attempt row was committed first
        rep = ws2.verify_integrity()
        assert rep.ok and rep.incomplete_attempts == [1]
        assert ws2.ingest(SALES, "s.csv", "sales", "sales_standard").status == "COMPLETED"


def test_concurrent_completion_resolves_to_already_ingested(manager: WorkspaceManager,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """If another writer completes the same file between our check and our commit, we do not duplicate it."""
    ws = manager.create()
    state = {"inner": False}

    def racing_ingest(*args, **kwargs):
        result = ingest_file(*args, **kwargs)  # our pipeline run saw "not yet ingested"
        if not state["inner"]:
            state["inner"] = True
            ws.ingest(SALES, "other_writer.csv", "sales", "sales_standard")  # someone else wins the race
        return result

    monkeypatch.setattr(dbmod, "ingest_file", racing_ingest)
    stored = ws.ingest(SALES, "s.csv", "sales", "sales_standard")
    assert stored.status == "ALREADY_INGESTED"
    assert ws.summary()["sales_records"] == 2 and ws.summary()["files_completed"] == 1
    assert ws.attempts()["status"].tolist() == ["ALREADY_INGESTED", "COMPLETED"] or \
        sorted(ws.attempts()["status"].tolist()) == ["ALREADY_INGESTED", "COMPLETED"]
    assert ws.verify_integrity().ok
    ws.close()


def test_threads_share_one_handle_safely(manager: WorkspaceManager) -> None:
    from concurrent.futures import ThreadPoolExecutor

    files = [csv_bytes(SALES_HEADER, f"TH{i},{TS},Ikeja,C1,Cash,{100 + i}.00,,,") for i in range(6)]
    with manager.create() as ws, ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda b: ws.ingest(b, "t.csv", "sales", "sales_standard").status, files))
        reads = list(pool.map(lambda _: len(ws.records("sales")) >= 0, range(6)))
        assert results == ["COMPLETED"] * 6 and all(reads)
        assert ws.summary()["sales_expected_kobo"] == sum((100 + i) * 100 for i in range(6))


# --------------------------------------------------------------------------- cross-file duplicates
def split_csv(raw: bytes, first: range, second: range) -> tuple[bytes, bytes, list[str]]:
    lines = raw.decode("utf-8").splitlines()
    header, body = lines[0], lines[1:]
    part = lambda r: ("\n".join([header, *(body[i] for i in r)]) + "\n").encode()  # noqa: E731
    return part(first), part(second), body


def test_overlapping_exports_flag_exactly_the_overlap(manager: WorkspaceManager, sample: SampleData) -> None:
    raw = sample_bytes(sample, "pos_logs")
    a, b, body = split_csv(raw, range(0, 1200), range(1000, 2225))
    with manager.create() as ws:
        ws.ingest(a, "pos_jul_aug.csv", "pos", "pos_standard")
        stored = ws.ingest(b, "pos_aug_oct.csv", "pos", "pos_standard")
        cross = ws.duplicate_candidates("CROSS_FILE")
        flagged_b_rows = {int(u.rsplit(":", 1)[1]) for u in cross["record_uid"]}
        # independent oracle: B rows whose exact text also appears in file A
        a_lines = set(body[0:1200])
        expected = {i + 1 for i, line in enumerate(body[1000:2225]) if line in a_lines}
        assert flagged_b_rows == expected and len(expected) >= 200
        assert set(cross["code"]) == {"D_EXACT_ROW_CROSS_FILE"}
        assert stored.duplicates_cross_file == len(expected)
        # flagged, never deleted: both copies remain, and each points at a row of file A
        assert len(ws.records("pos")) == 1200 + 1225
        first_file = ws.attempts()["source_file_id"].iloc[0].split(":")[1][:12]
        assert all(u.split(":")[1] == first_file for u in cross["duplicate_of_uid"])
        t = ws.trace(cross["record_uid"].iloc[0])
        assert t["file_name"] == "pos_aug_oct.csv" and t["duplicate_of"][0]["scope"] == "CROSS_FILE"
        orig = ws.trace(t["duplicate_of"][0]["duplicate_of_uid"])
        assert orig["file_name"] == "pos_jul_aug.csv" and orig["raw"] == t["raw"]
        # the outcome counts reconcile alongside
        att = ws.attempts().iloc[1]
        assert att["duplicates_cross_file"] == len(expected) and att["rows_read"] == 1225


def test_status_update_between_exports_is_strong_key_candidate(manager: WorkspaceManager) -> None:
    approved = csv_bytes(POS_HEADER, "TX1,2SSUR001,629114296963,2026-07-01T10:02:00+01:00,,3300.00,,,Successful,SAVANNAPOS")
    settled = csv_bytes(POS_HEADER, "TX1,2SSUR001,629114296963,2026-07-01T10:02:00+01:00,"
                                    "2026-07-02T11:19:00+01:00,3300.00,19.80,3280.20,Paid,SAVANNAPOS")
    with manager.create() as ws:
        ws.ingest(approved, "monday.csv", "pos", "pos_standard")
        stored = ws.ingest(settled, "tuesday.csv", "pos", "pos_standard")
        cand = ws.duplicate_candidates()
        assert cand["code"].tolist() == ["D_STRONG_KEY_CROSS_FILE"]
        assert cand["evidence"].tolist() == ["same provider + terminal + RRN"]
        assert stored.duplicates_cross_file == 1
        assert ws.records("pos")["status"].tolist() == ["APPROVED", "SETTLED"]  # both kept for review


def test_lookalikes_across_files_are_not_duplicates(manager: WorkspaceManager, sample: SampleData) -> None:
    """Two genuine ₦5,000 payments on one terminal seconds apart, different RRNs: never flagged."""
    p1 = csv_bytes(POS_HEADER, "TXA,2SSUR001,111111111111,2026-07-01T10:02:00+01:00,,5000.00,,,Successful,SAVANNAPOS")
    p2 = csv_bytes(POS_HEADER, "TXB,2SSUR001,222222222222,2026-07-01T10:02:40+01:00,,5000.00,,,Successful,SAVANNAPOS")
    s1 = csv_bytes(SALES_HEADER, f"S1,{TS},Ikeja,C1,Cash,5000.00,,,")
    s2 = csv_bytes(SALES_HEADER, f"S2,{TS},Ikeja,C1,Cash,5000.00,,,")
    fee = csv_bytes(BANK_HEADER, f"FT1,2026-07-01,TRANSFER FEE,,50.00,,{ACCT}")
    vat = csv_bytes(BANK_HEADER, f"FT1,2026-07-01,VAT ON TRANSFER FEE,,3.75,,{ACCT}")  # same ref, different amount
    with manager.create() as ws:
        for data, src in ((p1, "pos"), (p2, "pos"), (s1, "sales"), (s2, "sales"), (fee, "bank"), (vat, "bank")):
            ws.ingest(data, f"{src}.csv", src, f"{src}_standard")
        s = ws.summary()  # every row accepted, so the duplicate check genuinely ran on them
        assert (s["pos_records"], s["sales_records"], s["bank_lines"], s["rejected_rows"]) == (2, 2, 2, 0)
        assert ws.duplicate_candidates().empty

    # the generator's legitimate near-duplicate twins, split across two files
    twins = sample.anomalies.query("category == 'LEGITIMATE_NEAR_DUPLICATE'")
    sale_pos = sample.links.query("link_type == 'sale_pos'").set_index("sale_id")["pos_row"].astype(int)
    _, _, body = split_csv(sample_bytes(sample, "pos_logs"), range(0), range(0))
    header = sample_bytes(sample, "pos_logs").decode().splitlines()[0]
    first = [body[sale_pos[s] - 1] for s in twins["sale_id"]]
    second = [body[sale_pos[s] - 1] for s in twins["related"]]
    with manager.create() as ws:
        ws.ingest(("\n".join([header, *first]) + "\n").encode(), "a.csv", "pos", "pos_standard")
        ws.ingest(("\n".join([header, *second]) + "\n").encode(), "b.csv", "pos", "pos_standard")
        assert len(twins) > 0 and ws.summary()["pos_records"] == 2 * len(twins)  # all accepted
        assert ws.duplicate_candidates().empty


def test_sales_id_reuse_and_bank_strong_key_across_files(manager: WorkspaceManager) -> None:
    with manager.create() as ws:
        ws.ingest(csv_bytes(SALES_HEADER, f"S1,{TS},Ikeja,C1,Cash,5000.00,,,"), "a.csv", "sales", "sales_standard")
        ws.ingest(csv_bytes(SALES_HEADER, f"S1,{TS},Ikeja,C1,Cash,5500.00,corrected,,"), "b.csv", "sales",
                  "sales_standard")
        ws.ingest(csv_bytes(BANK_HEADER, f"R1,2026-07-01,NIP TRF FROM ADA OKAFOR,\"15,000.00\",,,{ACCT}"),
                  "bank_a.csv", "bank", "bank_standard")
        ws.ingest(csv_bytes(BANK_HEADER, f"R1,2026-07-01,NIP TRF FROM ADA OKA,\"15,000.00\",,,{ACCT}"),
                  "bank_b.csv", "bank", "bank_standard")  # narration truncated differently
        assert ws.duplicate_candidates()["code"].tolist() == ["D_ID_REUSED_CROSS_FILE", "D_STRONG_KEY_CROSS_FILE"]


def test_within_file_candidates_persisted(manager: WorkspaceManager, sample: SampleData) -> None:
    with manager.create() as ws:
        ws.ingest(sample_bytes(sample, "pos_logs"), "pos.csv", "pos", "pos_standard")
        within = ws.duplicate_candidates("WITHIN_FILE")
        truth = set(sample.pos_labels.query("origin == 'duplicate_export_row'")["pos_row"].astype(int))
        assert {int(u.rsplit(":", 1)[1]) for u in within["record_uid"]} == truth
        assert set(within["code"]) == {"D_EXACT_ROW"}
        assert ws.duplicate_candidates("CROSS_FILE").empty


# --------------------------------------------------------------------------- scale
@pytest.mark.slow
def test_large_dataset(manager: WorkspaceManager) -> None:
    n = 60_000
    rng = np.random.default_rng(7)
    kobo = rng.integers(100, 50_000_000, size=n)
    start = datetime(2026, 7, 1, 8, 0, tzinfo=timezone(timedelta(hours=1)))
    lines = [POS_HEADER] + [
        f"TX{i},2SSUR{i % 40:03d},{100000000000 + i},{(start + timedelta(seconds=37 * i)).isoformat()},,"
        f"{k // 100}.{k % 100:02d},,,Successful,SAVANNAPOS" for i, k in enumerate(kobo)]
    data = ("\n".join(lines) + "\n").encode()
    with manager.create() as ws:
        t0 = time.perf_counter()
        stored = ws.ingest(data, "big.csv", "pos", "pos_standard")
        elapsed = time.perf_counter() - t0
        assert stored.status == "COMPLETED" and stored.result.record.rows_accepted == n
        assert ws.summary()["pos_gross_kobo"] == int(kobo.sum())
        t1 = time.perf_counter()
        assert len(ws.records("pos")) == n
        read_s = time.perf_counter() - t1
        rep = ws.verify_integrity()
        assert rep.ok and rep.rows_checked == n
        print(f"\n60k POS rows: ingest+persist {elapsed:.1f}s, read back {read_s:.2f}s")
        assert elapsed < 300
