"""Duplicate-candidate detection: strong evidence flags, look-alikes do not."""

from __future__ import annotations

from tests.etl_helpers import BANK_HEADER, POS_HEADER, SALES_HEADER, csv_bytes, run

T = "2026-07-01T12:00:{:02d}+01:00"


def statuses(result) -> dict[int, tuple[str, object]]:
    return {int(r.source_row): (r.duplicate_status, None if r.duplicate_of_row is None or str(r.duplicate_of_row) == "<NA>"
                                else int(r.duplicate_of_row)) for r in result.records.itertuples()}


def test_exact_reexported_row_is_flagged_not_deleted() -> None:
    line = f"LGP1,2LIKJ001,000000000001,{T.format(0)},,5000.00,,,APPROVED,LAGOONPAY"
    r = run(csv_bytes(POS_HEADER, line, line), "pos")
    assert r.record.rows_read == r.record.rows_accepted == 2  # both kept
    assert statuses(r) == {1: ("NONE", None), 2: ("SUSPECTED", 1)}
    assert set(r.issues["code"]) == {"D_EXACT_ROW"}


def test_two_genuine_identical_purchases_seconds_apart_are_not_flagged() -> None:
    """Same terminal, same ₦5,000, 40 s apart, DIFFERENT RRNs: two real customers."""
    r = run(csv_bytes(POS_HEADER,
                      f"LGP1,2LIKJ001,000000000001,{T.format(0)},,5000.00,,,APPROVED,LAGOONPAY",
                      f"LGP2,2LIKJ001,000000000002,{T.format(40)},,5000.00,,,APPROVED,LAGOONPAY"), "pos")
    assert statuses(r) == {1: ("NONE", None), 2: ("NONE", None)} and r.issues.empty


def test_same_rrn_same_terminal_different_details_is_strong_key_duplicate() -> None:
    r = run(csv_bytes(POS_HEADER,
                      f"LGP1,2LIKJ001,000000000001,{T.format(0)},,5000.00,,,APPROVED,LAGOONPAY",
                      f"LGP1,2LIKJ001,000000000001,{T.format(0)},2026-07-01T12:30:00+01:00,5000.00,25.00,4975.00,SETTLED,LAGOONPAY"),
            "pos")
    assert statuses(r)[2] == ("SUSPECTED", 1) and "D_STRONG_KEY" in set(r.issues["code"])


def test_same_rrn_on_different_terminals_is_not_a_duplicate() -> None:
    r = run(csv_bytes(POS_HEADER,
                      f",2HLKK001,000000000001,{T.format(0)},,5000.00,,,approved,HARMATTANPAY",
                      f",2HYAB001,000000000001,{T.format(5)},,7000.00,,,approved,HARMATTANPAY"), "pos")
    assert r.record.duplicate_candidates == 0


def test_sales_double_entry_with_new_ids_is_not_flagged_at_ingestion() -> None:
    """A cashier keying a sale twice gets a NEW sale_id: only Phase 6 (no payment counterpart) can tell."""
    r = run(csv_bytes(SALES_HEADER, f"S1,{T.format(0)},Ikeja,C1,POS,5000,,,", f"S2,{T.format(50)},Ikeja,C1,POS,5000,,,"),
            "sales")
    assert r.record.duplicate_candidates == 0


def test_reused_sale_id_with_different_content() -> None:
    r = run(csv_bytes(SALES_HEADER, f"S1,{T.format(0)},Ikeja,C1,POS,5000,,,", f"S1,{T.format(9)},Ikeja,C2,Cash,800,,,"),
            "sales")
    assert statuses(r)[2] == ("SUSPECTED", 1) and set(r.issues["code"]) == {"D_ID_REUSED"}


def test_rejected_rows_are_not_evaluated_for_duplicates() -> None:
    bad = f"S1,{T.format(0)},Ikeja,C1,POS,abc,,,"
    r = run(csv_bytes(SALES_HEADER, bad, bad), "sales")
    assert set(r.records["duplicate_status"]) == {"NOT_EVALUATED"} and r.record.duplicate_candidates == 0


def test_bank_reference_reuse_is_a_warning_not_a_duplicate() -> None:
    acct = "Atlantic,0123454821"
    r = run(csv_bytes(BANK_HEADER, f"FT1,2026-07-01,MAINTENANCE FEE,,1000.00,99000.00,{acct}",
                      f"FT1,2026-07-01,VAT ON FEE,,75.00,98925.00,{acct}"), "bank")
    assert r.record.duplicate_candidates == 0
    assert set(r.issues["code"]) == {"W_BANK_REF_REUSED"}
