"""Row validation rules (etl/validation.py), exercised through small realistic files."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd
import pytest

from etl.pipeline import IngestionStatus
from etl.profiles import load_profile_by_name
from etl.validation import check_balance_continuity
from tests.etl_helpers import BANK_HEADER, POS_HEADER, SALES_HEADER, codes_for_row, csv_bytes, run

UTC = timezone.utc
TS = "2026-07-01T10:00:00+01:00"


def row(result, n: int) -> pd.Series:
    return result.records.set_index("source_row").loc[n]


# --------------------------------------------------------------------------- sales
def test_sales_rules() -> None:
    r = run(csv_bytes(
        SALES_HEADER,
        f"S1,{TS},Ikeja,C1,POS,\"15,000.00\",,,",          # 1 valid
        f"S2,{TS},Ikeja,C1,card,5000,,,",                  # 2 alias 'card' -> POS
        f"S3,{TS},Ikeja,C1,POS,(500.00),refund,,",         # 3 negative sale -> rejected
        f"S4,{TS},Ikeja,C1,POS,0,,,",                      # 4 zero -> rejected
        f"S5,{TS},Ikeja,C1,Crypto,500,,,",                 # 5 unknown method
        f",{TS},,C1,Cash,500,,,",                          # 6 missing sale_id and branch
        f"S7,{TS},Ikeja,C1,Cash,1.5E+04,,,",               # 7 Excel-mangled amount
        f"S8,yesterday,Ikeja,C1,Cash,500,,,",              # 8 bad timestamp
        f"S9,{TS},Ikeja,C1,Transfer,500,,1.23457E+11,",    # 9 scientific reference -> warning only
    ), "sales")
    assert r.status is IngestionStatus.COMPLETED
    assert codes_for_row(r, 1) == set() and row(r, 1)["expected_amount_kobo"] == 1_500_000
    assert row(r, 2)["payment_method"] == "POS" and row(r, 2)["payment_method_raw"] == "card"
    assert codes_for_row(r, 3) == {"E_AMOUNT_NONPOSITIVE"}
    assert codes_for_row(r, 4) == {"E_AMOUNT_NONPOSITIVE"}
    assert codes_for_row(r, 5) == {"E_METHOD_UNKNOWN"}
    assert codes_for_row(r, 6) == {"E_REQUIRED"}
    assert len(r.issues.query("source_row == 6")) == 2  # both fields named separately
    assert codes_for_row(r, 7) == {"E_AMOUNT_SCIENTIFIC"}
    assert codes_for_row(r, 8) == {"E_TS_FORMAT"}
    assert codes_for_row(r, 9) == {"W_REFERENCE_SCIENTIFIC"} and row(r, 9)["row_status"] == "VALID_WITH_WARNINGS"
    assert r.record.rows_rejected == 6 and r.record.rows_accepted == 3


def test_sales_timestamp_audit_columns_and_business_date() -> None:
    r = run(csv_bytes(SALES_HEADER, "S1,2026-07-01 23:30:00,Ikeja,C1,Cash,500,,,"), "sales")
    rec = row(r, 1)
    assert rec["transaction_timestamp_raw"] == "2026-07-01 23:30:00"
    assert rec["transaction_timestamp_utc"] == pd.Timestamp("2026-07-01 22:30:00", tz="UTC")
    assert rec["transaction_timestamp_tz_source"] == "assumed:Africa/Lagos"
    assert rec["business_date"] == date(2026, 7, 1)


# --------------------------------------------------------------------------- POS
def test_pos_rules() -> None:
    r = run(csv_bytes(
        POS_HEADER,
        # 1 HarmattanPay naive time is UTC per provider config: 23:30 UTC -> 2 July in Lagos
        ",2HLKK001,000000000001,2026-07-01 23:30:00,,2000.00,,,approved,HARMATTANPAY",
        # 2 settled, fee shown negative by the provider -> magnitude + warning
        "LGP1,2LIKJ001,000000000002,2026-07-01T10:00:00+01:00,2026-07-01T10:30:00+01:00,15000.00,-75.00,14925.00,SETTLED,LAGOONPAY",
        # 3 net does not equal gross - fee -> suspicious, kept
        "LGP2,2LIKJ001,000000000003,2026-07-01T10:00:00+01:00,2026-07-01T10:30:00+01:00,15000.00,75.00,14900.00,SETTLED,LAGOONPAY",
        # 4 status label not in that provider's vocabulary ('Paid' is SavannaPOS's word)
        "LGP3,2LIKJ001,000000000004,2026-07-01T10:00:00+01:00,,15000.00,,,Paid,LAGOONPAY",
        # 5 unknown provider
        "X1,T1,000000000005,2026-07-01T10:00:00+01:00,,100.00,,,APPROVED,OtherPay",
        # 6 neither RRN nor transaction id
        ",2LIKJ001,,2026-07-01T10:00:00+01:00,,100.00,,,APPROVED,LAGOONPAY",
        # 7 settled before it happened, settled without fee, short RRN
        "LGP4,2LIKJ001,123,2026-07-01T10:00:00+01:00,2026-07-01T09:00:00+01:00,100.00,,,SETTLED,LAGOONPAY",
    ), "pos")
    one = row(r, 1)
    assert one["transaction_time_utc"] == pd.Timestamp("2026-07-01 23:30", tz="UTC")
    assert one["transaction_time_tz_source"] == "assumed:UTC" and one["business_date"] == date(2026, 7, 2)
    assert one["status"] == "APPROVED" and one["rrn"] == "000000000001"  # leading zeros intact
    assert codes_for_row(r, 2) == {"W_NEGATIVE_SIGN_NORMALISED"} and row(r, 2)["fee_deducted_kobo"] == 7_500
    assert codes_for_row(r, 3) == {"W_NET_MISMATCH"} and row(r, 3)["row_status"] == "VALID_WITH_WARNINGS"
    assert codes_for_row(r, 4) == {"E_STATUS_UNMAPPED"}
    assert "E_PROVIDER_UNKNOWN" in codes_for_row(r, 5)
    assert codes_for_row(r, 6) == {"E_REQUIRED_ONE_OF"}
    assert codes_for_row(r, 7) == {"W_TS_ORDER", "W_SETTLED_INCOMPLETE", "W_RRN_FORMAT"}


# --------------------------------------------------------------------------- bank, separate columns
def test_bank_separate_columns() -> None:
    acct = "Atlantic,0123454821"
    r = run(csv_bytes(
        BANK_HEADER,
        f"R1,2026-07-01,TRF IN,\"15,000.00\",0.00,\"115,000.00\",{acct}",   # 1 credit; '0.00' debit = empty
        f"R2,2026-07-01,CHARGE,,-50.00,\"114,950.00\",{acct}",             # 2 negative debit -> magnitude
        f"R3,2026-07-01,ODD,-500.00,,\"114,450.00\",{acct}",               # 3 negative credit -> conflict
        f"R4,2026-07-01,BOTH,100.00,100.00,\"114,450.00\",{acct}",         # 4 both
        f"R5,2026-07-01,NONE,,,\"114,450.00\",{acct}",                     # 5 neither
        f"R6,2026-07-01,FEE,,100.00 CR,\"114,350.00\",{acct}",             # 6 CR in debit column
    ), "bank")
    assert codes_for_row(r, 1) == set() and row(r, 1)["credit_amount_kobo"] == 1_500_000
    assert pd.isna(row(r, 1)["debit_amount_kobo"])
    assert codes_for_row(r, 2) == {"W_NEGATIVE_SIGN_NORMALISED"} and row(r, 2)["debit_amount_kobo"] == 5_000
    assert codes_for_row(r, 3) == {"E_AMOUNT_SIGN_CONFLICT"}
    assert codes_for_row(r, 4) == {"E_DRCR_BOTH"}
    assert codes_for_row(r, 5) == {"E_DRCR_NONE"}
    assert codes_for_row(r, 6) == {"E_AMOUNT_SIGN_CONFLICT"}
    assert set(r.records["account_masked"]) == {"******4821"}


# --------------------------------------------------------------------------- bank, signed + DR/CR
SIGNED = load_profile_by_name("bank_signed_dmy_example")


@pytest.mark.parametrize(("amount", "drcr", "credit", "debit", "codes"), [
    ('"15,000.00"', "CR", 1_500_000, None, set()),
    ('"15,000.00"', "DR", None, 1_500_000, set()),
    ('"(15,000.00)"', "DR", None, 1_500_000, set()),      # parentheses + DR agree
    ('"-15,000.00"', "", None, 1_500_000, set()),          # sign alone decides
    ('"15,000.00 DR"', "", None, 1_500_000, set()),        # marker in the cell
    ('"15,000.00"', "D", None, 1_500_000, set()),          # single-letter indicator
    ('"-15,000.00"', "CR", None, None, {"E_AMOUNT_SIGN_CONFLICT"}),
    ('"15,000.00 DR"', "CR", None, None, {"E_AMOUNT_SIGN_CONFLICT"}),
    ('"15,000.00"', "XX", None, None, {"E_AMOUNT_SIGN_CONFLICT"}),
])
def test_bank_signed_amounts(amount, drcr, credit, debit, codes) -> None:
    r = run(csv_bytes("Tran ID,Value Date,Narration,Amount,DR/CR,Balance", f"T1,04/07/2026,X,{amount},{drcr},"),
            "bank", SIGNED)
    rec = row(r, 1)
    assert codes_for_row(r, 1) == codes
    if not codes:
        assert (None if pd.isna(rec["credit_amount_kobo"]) else rec["credit_amount_kobo"]) == credit
        assert (None if pd.isna(rec["debit_amount_kobo"]) else rec["debit_amount_kobo"]) == debit
        assert rec["value_date"] == date(2026, 7, 4)  # DMY configured: 4 July, not April 7


# --------------------------------------------------------------------------- balance continuity
def test_balance_continuity_ascending_with_one_break() -> None:
    rows = [(1, "A", 1_000, None, 101_000), (2, "A", None, 500, 100_500), (3, "A", 2_000, None, 999_999)]
    issues, order = check_balance_continuity(rows)
    assert order == "ascending" and [(i.code, i.source_row) for i in issues] == [("W_BALANCE_BREAK", 3)]


def test_balance_continuity_detects_newest_first() -> None:
    # newest first: 102,500 (after +2,000) ; 100,500 (after -500) ; 101,000 (after +1,000)
    rows = [(1, "A", 2_000, None, 102_500), (2, "A", None, 500, 100_500), (3, "A", 1_000, None, 101_000)]
    issues, order = check_balance_continuity(rows)
    assert order == "descending" and issues == []


def test_balance_continuity_per_account_and_missing_balances() -> None:
    rows = [(1, "A", 100, None, 100), (2, "B", 50, None, 50), (3, "A", 100, None, 200), (4, "B", 50, None, None)]
    assert check_balance_continuity(rows) == ([], "ascending")


def test_period_warning() -> None:
    from etl.pipeline import IngestOptions
    r = run(csv_bytes(SALES_HEADER, f"S1,{TS},Ikeja,C1,Cash,500,,,", "S2,2026-09-01T10:00:00+01:00,Ikeja,C1,Cash,500,,,"),
            "sales", options=IngestOptions(period=(date(2026, 7, 1), date(2026, 7, 31))))
    assert codes_for_row(r, 1) == set() and codes_for_row(r, 2) == {"W_OUT_OF_PERIOD"}
