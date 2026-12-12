"""End-to-end ingestion (etl/pipeline.py): statuses, accounting, traceability, privacy."""

from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd
import pytest

from etl.issues import CATALOGUE
from etl.normalization import business_date
from etl.pipeline import IngestionRegistry, IngestionStatus, IngestOptions, ingest_path
from etl.profiles import load_profile_by_name
from tests.conftest import SampleData
from tests.etl_helpers import BANK_HEADER, SALES_HEADER, codes_for_row, csv_bytes, run, xlsx_bytes
from utils.config import PROJECT_ROOT
from utils.money import naira_to_kobo

MESSY_BANK = csv_bytes(
    "EXAMPLE DEMO BANK - ACCOUNT STATEMENT,,,,,",
    "Account Number: 0000001234,,,,,",
    "Period: 01/07/2026 to 31/07/2026,,,,,",
    ",,,,,",
    "Tran ID,Value Date,Narration,Amount,DR/CR,Balance",
    'T1,01/07/2026,NIP TRF FROM ADA OKAFOR,"50,000.00",CR,"150,000.00"',   # row 1 valid
    'T2,02/07/2026,POS STL,"(1,500.00)",DR,"148,500.00"',                  # row 2 valid (parentheses + DR)
    ",,,,,",                                                               # row 3 interior blank
    "T3,03/07/2026,UNQUOTED AMOUNT,15,000.00,CR,163500.00",                # row 4 unquoted comma -> too long
    'T4,13/07/2026,SMS ALERT CHARGES,4.00,DR,"148,496.00"',                # row 5 valid
    "T5,31/02/2026,IMPOSSIBLE DATE,100.00,CR,148596.00",                   # row 6 invalid date
    ",,,,,",
    ",,,,,",
)


# --------------------------------------------------------------------------- messy real-world layout
def test_messy_bank_statement_full_accounting() -> None:
    r = run(MESSY_BANK, "bank", "bank_signed_dmy_example", file_name="july_statement.csv")
    rec = r.record
    assert r.status is IngestionStatus.COMPLETED
    assert (rec.header_line, rec.preamble_rows) == (5, 4)
    assert (rec.rows_read, rec.rows_accepted, rec.rows_rejected) == (6, 3, 3)
    assert rec.rows_read == rec.rows_accepted + rec.rows_rejected
    assert codes_for_row(r, 3) == {"E_EMPTY_ROW"}
    assert codes_for_row(r, 4) == {"E_ROW_TOO_LONG"}
    assert codes_for_row(r, 6) == {"E_DATE_FORMAT"}
    assert {w["code"] for w in rec.file_warnings} == {"W_PREAMBLE_SKIPPED", "W_TRAILING_EMPTY_ROWS"}
    acc = r.accepted.set_index("source_row")
    assert acc.loc[1, "credit_amount_kobo"] == 5_000_000
    assert acc.loc[2, "debit_amount_kobo"] == 150_000
    assert acc.loc[5, "value_date"] == date(2026, 7, 13)
    assert rec.balance_order == "ascending" and "W_BALANCE_BREAK" not in rec.issue_counts
    assert rec.constants_applied == ["account_identifier", "bank_name"]
    # traceability: source_row -> physical line in the uploaded file
    assert r.records.set_index("source_row")["source_line"].to_dict() == {1: 6, 2: 7, 3: 8, 4: 9, 5: 10, 6: 11}


def test_rejected_rows_table_preserves_original_text() -> None:
    r = run(MESSY_BANK, "bank", "bank_signed_dmy_example")
    rej = r.rejected.set_index("source_row")
    assert list(rej.index) == [3, 4, 6]
    assert rej.loc[6, "Value Date"] == "31/02/2026" and rej.loc[6, "error_codes"] == "E_DATE_FORMAT"
    assert json.loads(rej.loc[4, "_extra_fields"]) == ["163500.00"]  # the overflow cell, verbatim
    assert rej.loc[4, "Amount"] == "15"  # what the unquoted comma did to the amount


def test_partial_failure_keeps_good_rows_and_reconciles() -> None:
    r = run(csv_bytes(
        SALES_HEADER,
        "S1,2026-07-01T10:00:00+01:00,Ikeja,C1,POS,\"₦15,000.00\",,,2LIKJ001",
        "S2,2026-07-01T10:05:00+01:00,Ikeja,C1,POS,\"₦15,000.005\",,,",
        "S3,2026-07-01T10:06:00+01:00,Ikeja,C1,Transfer,USD 20,,,",
        "S4,2026-07-01T10:07:00+01:00,Ikeja,C1,Cash,800,,,",
        "S5,2026-07-01T10:08:00+01:00,Ikeja",                       # short row -> missing required fields
    ), "sales")
    rec = r.record
    assert (rec.rows_read, rec.rows_accepted, rec.rows_rejected) == (5, 2, 3)
    assert rec.rejected_rows_by_code == {"E_AMOUNT_CURRENCY": 1, "E_AMOUNT_PRECISION": 1, "E_REQUIRED": 1}
    assert codes_for_row(r, 5) >= {"W_SHORT_ROW", "E_REQUIRED"}
    assert r.rejected.set_index("source_row").loc[2, "expected_amount_ngn"] == "₦15,000.005"
    assert r.accepted["expected_amount_kobo"].sum() == 1_500_000 + 80_000


def test_ingestion_counts_definitions() -> None:
    """warnings and duplicates overlap; accepted = clean + flagged exactly."""
    dup = "S9,2026-07-01T10:00:00+01:00,Ikeja,C1,Transfer,500,,1.23457E+11,"
    r = run(csv_bytes(SALES_HEADER, "S1,2026-07-01T10:00:00+01:00,Ikeja,C1,Cash,500,,,", dup, dup,
                      "S2,2026-07-01T10:00:00+01:00,Ikeja,C1,Cash,abc,,,"), "sales")
    rec = r.record
    assert (rec.rows_read, rec.rows_accepted, rec.rows_rejected) == (4, 3, 1)
    assert (rec.rows_with_warnings, rec.duplicate_candidates, rec.rows_flagged, rec.rows_accepted_clean) == (2, 1, 2, 1)
    assert rec.issue_counts == {"D_EXACT_ROW": 1, "E_AMOUNT_FORMAT": 1, "W_REFERENCE_SCIENTIFIC": 2}


# --------------------------------------------------------------------------- clarifications
def test_ambiguous_dates_pause_then_resume_with_answer() -> None:
    data = csv_bytes(BANK_HEADER, "R1,04/07/2026,A,100.00,,100.00,Atlantic,0123454821",
                     "R2,05/07/2026,B,100.00,,200.00,Atlantic,0123454821")
    first = run(data, "bank")
    assert first.status is IngestionStatus.NEEDS_CLARIFICATION
    assert [c.code for c in first.clarifications] == ["C_DATE_ORDER_AMBIGUOUS"]
    assert first.records.empty and first.record.rows_read == 0  # nothing ingested while unresolved
    second = run(data, "bank", options=IngestOptions(date_orders={"value_date": "DMY"}))
    assert second.status is IngestionStatus.COMPLETED
    assert list(second.records["value_date"]) == [date(2026, 7, 4), date(2026, 7, 5)]
    assert second.record.date_order_decisions["value_date"].startswith("DMY (configured")


def test_inferred_date_order_is_recorded_as_warning() -> None:
    data = csv_bytes(BANK_HEADER, "R1,04/07/2026,A,100.00,,100.00,Atlantic,0123454821",
                     "R2,13/07/2026,B,100.00,,200.00,Atlantic,0123454821")
    r = run(data, "bank")
    assert r.status is IngestionStatus.COMPLETED and r.records["value_date"].iloc[0] == date(2026, 7, 4)
    assert any(w["code"] == "W_DATE_ORDER_INFERRED" for w in r.record.file_warnings)


def test_missing_column_pauses_then_user_maps_it() -> None:
    header = SALES_HEADER.replace("payment_method", "Tender Type")
    data = csv_bytes(header, "S1,2026-07-01T10:00:00+01:00,Ikeja,C1,POS,500,,,")
    first = run(data, "sales")
    assert first.status is IngestionStatus.NEEDS_CLARIFICATION
    assert first.clarifications[0].evidence["missing"] == ["payment_method"]
    second = run(data, "sales", options=IngestOptions(column_overrides={"payment_method": "Tender Type"}))
    assert second.status is IngestionStatus.COMPLETED and second.record.column_map["payment_method"] == "Tender Type"


def test_unreadable_file_is_rejected_whole() -> None:
    r = run(b"\xd0\xcf\x11\xe0legacy", "bank", file_name="statement.xls")
    assert r.status is IngestionStatus.FILE_REJECTED
    assert r.record.file_rejection["code"] == "F_UNSUPPORTED_TYPE" and r.record.rows_read == 0


def test_idempotent_reupload() -> None:
    reg = IngestionRegistry()
    data = csv_bytes(SALES_HEADER, "S1,2026-07-01T10:00:00+01:00,Ikeja,C1,Cash,500,,,")
    assert run(data, "sales", registry=reg).status is IngestionStatus.COMPLETED
    again = run(data, "sales", file_name="renamed_copy.csv", registry=reg)
    assert again.status is IngestionStatus.ALREADY_INGESTED and again.records.empty
    changed = data + b"S2,2026-07-01T11:00:00+01:00,Ikeja,C1,Cash,700,,,\n"
    assert run(changed, "sales", registry=reg).status is IngestionStatus.COMPLETED


def test_needs_clarification_is_not_remembered_as_ingested() -> None:
    reg = IngestionRegistry()
    data = csv_bytes(BANK_HEADER, "R1,04/07/2026,A,100.00,,100.00,Atlantic,0123454821")
    assert run(data, "bank", registry=reg).status is IngestionStatus.NEEDS_CLARIFICATION
    assert run(data, "bank", registry=reg, options=IngestOptions(date_orders={"value_date": "DMY"})).status \
        is IngestionStatus.COMPLETED


# --------------------------------------------------------------------------- XLSX end to end
def test_xlsx_pos_report_with_title_rows_and_excel_types() -> None:
    data = xlsx_bytes([
        ["HarmattanPay merchant report"], [],
        ["Terminal ID", "RRN", "Transaction Time", "Amount", "Status", "Provider"],
        ["2HLKK001", 12345678901, datetime(2026, 7, 1, 23, 30), 2000, "approved", "HARMATTANPAY"],
        ["2HLKK001", "012345678902", datetime(2026, 7, 2, 8, 0), 3500.5, "approved", "HARMATTANPAY"],
    ])
    r = run(data, "pos", file_name="report.xlsx")
    assert r.status is IngestionStatus.COMPLETED and (r.record.header_line, r.record.preamble_rows) == (3, 2)
    recs = r.records.set_index("source_row")
    assert codes_for_row(r, 1) == {"W_NUMERIC_IDENTIFIER", "W_RRN_FORMAT"}  # 11 digits: a zero was lost
    assert codes_for_row(r, 2) == set() and recs.loc[2, "gross_amount_kobo"] == 350_050
    # Excel datetimes are naive; HarmattanPay's configured zone (UTC) is applied and recorded
    assert recs.loc[1, "transaction_time_tz_source"] == "assumed:UTC"
    assert recs.loc[1, "business_date"] == date(2026, 7, 2)


# --------------------------------------------------------------------------- privacy & determinism
def test_full_account_number_never_appears_in_any_output() -> None:
    data = csv_bytes(BANK_HEADER, "R1,2026-07-01,A,100.00,,100.00,Atlantic,0123454821",
                     "R2,2026-07-01,B,abc,,200.00,Atlantic,0123454821")
    r = run(data, "bank")
    blobs = [r.records.to_csv(), r.raw_rows.to_csv(), r.rejected.to_csv(), r.issues.to_csv(),
             json.dumps(r.record.to_dict(), default=str)]
    assert all("0123454821" not in b for b in blobs)
    assert set(r.raw_rows["account_identifier"]) == {"******4821"}
    msgs = run(MESSY_BANK, "bank", "bank_signed_dmy_example")
    assert "0000001234" not in json.dumps(msgs.record.to_dict(), default=str) + msgs.raw_rows.to_csv()


def test_ingestion_is_deterministic() -> None:
    a = run(MESSY_BANK, "bank", "bank_signed_dmy_example")
    b = run(MESSY_BANK, "bank", "bank_signed_dmy_example")
    pd.testing.assert_frame_equal(a.records, b.records)
    da, db = a.record.to_dict(), b.record.to_dict()
    da.pop("processing_ms"), db.pop("processing_ms")
    assert da == db


def test_record_is_json_serialisable() -> None:
    json.dumps(run(MESSY_BANK, "bank", "bank_signed_dmy_example").record.to_dict())


# --------------------------------------------------------------------------- generated sample data
@pytest.fixture(scope="module")
def ingested(sample: SampleData):
    out = sample.result.output_dir
    return {src: ingest_path(out / f, src, load_profile_by_name(f"{src}_standard"))
            for src, f in (("sales", "store_sales.csv"), ("pos", "pos_logs.csv"), ("bank", "bank_statement.csv"))}


def test_sample_files_load_with_zero_rejections_or_warnings(ingested) -> None:
    for src, r in ingested.items():
        assert r.status is IngestionStatus.COMPLETED, src
        assert r.record.rows_rejected == 0, (src, r.record.rejected_rows_by_code)
        assert r.record.rows_with_warnings == 0, (src, r.record.issue_counts)
        assert r.record.file_warnings == [], src


def test_sample_row_counts_match_files(ingested, sample: SampleData) -> None:
    assert ingested["sales"].record.rows_read == len(sample.sales)
    assert ingested["pos"].record.rows_read == len(sample.pos)
    assert ingested["bank"].record.rows_read == len(sample.bank)


def test_sample_duplicates_flagged_exactly_match_ground_truth(ingested, sample: SampleData) -> None:
    truth = set(sample.pos_labels.query("origin == 'duplicate_export_row'")["pos_row"].astype(int))
    flagged = set(ingested["pos"].records.query("duplicate_status == 'SUSPECTED'")["source_row"])
    assert flagged == truth and len(truth) == sample.config.n_duplicate_pos_rows
    assert ingested["sales"].record.duplicate_candidates == 0
    assert ingested["bank"].record.duplicate_candidates == 0


def test_sample_legitimate_near_duplicates_untouched(ingested, sample: SampleData) -> None:
    twins = sample.anomalies.query("category == 'LEGITIMATE_NEAR_DUPLICATE'")
    sales = ingested["sales"].records.set_index("sale_id")
    for sid in list(twins["sale_id"]) + list(twins["related"]):
        assert sales.loc[sid, "row_status"] == "VALID" and sales.loc[sid, "duplicate_status"] == "NONE"


def test_sample_amounts_preserved_exactly(ingested, sample: SampleData) -> None:
    expected = sum(naira_to_kobo(x) for x in sample.sales["expected_amount_ngn"])
    assert int(ingested["sales"].records["expected_amount_kobo"].sum()) == expected
    credits = sum(naira_to_kobo(x) for x in sample.bank["credit_amount_ngn"] if x)
    assert int(ingested["bank"].records["credit_amount_kobo"].sum()) == credits


def test_sample_timezones_converted_and_audited(ingested, sample: SampleData) -> None:
    pos = ingested["pos"].records
    harm = pos[pos["payment_provider"] == "HARMATTANPAY"]
    assert set(harm["transaction_time_tz_source"]) == {"explicit:+00:00"}
    for _, r in harm.head(200).iterrows():
        src = datetime.fromisoformat(r["transaction_time_raw"])
        assert r["transaction_time_utc"] == pd.Timestamp(src)
        assert r["business_date"] == business_date(src, "Africa/Lagos")
    assert set(pos.loc[pos["payment_provider"] != "HARMATTANPAY", "transaction_time_tz_source"]) == {"explicit:+01:00"}


def test_sample_statuses_mapped_to_internal_vocabulary(ingested) -> None:
    assert set(ingested["pos"].records["status"]) <= {"APPROVED", "FAILED", "REVERSED", "SETTLED", "PENDING"}


# --------------------------------------------------------------------------- documentation consistency
def test_every_issue_code_is_documented() -> None:
    doc = (PROJECT_ROOT / "docs" / "04_DATA_ENGINEERING_SPEC.md").read_text(encoding="utf-8")
    missing = [code for code in CATALOGUE if f"`{code}`" not in doc]
    assert missing == []
