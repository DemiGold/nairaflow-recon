"""File intake and extraction (etl/ingest.py): readable vs unreadable files."""

from __future__ import annotations

from datetime import datetime

import pytest

from etl.ingest import ExtractLimits, read_table, safe_file_name, sniff_delimiter
from etl.issues import ClarificationNeeded, FileRejected
from tests.etl_helpers import add_zip_member, csv_bytes, xlsx_bytes


def rejected_code(data: bytes, name: str, **kw) -> str:
    with pytest.raises(FileRejected) as exc:
        read_table(data, name, **kw)
    return exc.value.code


# --------------------------------------------------------------------------- unreadable / unsafe
@pytest.mark.parametrize(("data", "name", "code"), [
    (b"", "a.csv", "F_EMPTY_FILE"),
    (b"\n\n,,,\n", "a.csv", "F_EMPTY_FILE"),                      # only blank rows
    (b"a,b\n1,2\n", "a.txt", "F_UNSUPPORTED_TYPE"),
    (b"a,b\n1,2\n", "statement.xlsm", "F_UNSUPPORTED_TYPE"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest", "old.csv", "F_UNSUPPORTED_TYPE"),  # legacy .xls renamed
    (b"%PDF-1.7 ...", "statement.csv", "F_UNSUPPORTED_TYPE"),
    (b"a,b\n1,2\n", "statement.xlsx", "F_TYPE_MISMATCH"),         # CSV renamed to .xlsx
    (b"a,b\x00,c\n", "a.csv", "F_NOT_TEXT"),
    (b"PK\x03\x04garbage", "book.xlsx", "F_CORRUPT_WORKBOOK"),
])
def test_unreadable_files_rejected_with_specific_code(data: bytes, name: str, code: str) -> None:
    assert rejected_code(data, name) == code


def test_zip_named_csv_is_type_mismatch() -> None:
    assert rejected_code(xlsx_bytes([["a"]]), "data.csv") == "F_TYPE_MISMATCH"


def test_size_limit_checked_before_parsing() -> None:
    assert rejected_code(b"a,b\n" + b"1,2\n" * 100, "a.csv", limits=ExtractLimits(max_bytes=50)) == "F_TOO_LARGE"


def test_row_limit() -> None:
    data = csv_bytes("a,b", *["1,2"] * 20)
    assert rejected_code(data, "a.csv", limits=ExtractLimits(max_rows=10)) == "F_TOO_MANY_ROWS"


def test_macro_workbook_refused() -> None:
    evil = add_zip_member(xlsx_bytes([["a", "b"]]), "xl/vbaProject.bin", b"\x00fake-macro")
    assert rejected_code(evil, "book.xlsx") == "F_MACRO_WORKBOOK"


def test_zip_bomb_guard() -> None:
    big = add_zip_member(xlsx_bytes([["a"]]), "xl/media/padding.bin", b"\x00" * 2_000_000)  # compresses tiny
    assert len(big) < 100_000
    assert rejected_code(big, "book.xlsx", limits=ExtractLimits(max_uncompressed_bytes=1_000_000)) == \
        "F_ARCHIVE_TOO_LARGE"


def test_missing_sheet() -> None:
    assert rejected_code(xlsx_bytes([["a"]]), "b.xlsx", sheet_name="Nope") == "F_SHEET_NOT_FOUND"


# --------------------------------------------------------------------------- encodings & delimiters
def test_utf8_bom_and_naira_sign() -> None:
    t = read_table("\ufeffamount,note\n\"₦15,000.00\",ok\n".encode("utf-8"), "a.csv")
    assert t.rows[0] == ["amount", "note"] and t.rows[1][0] == "₦15,000.00" and t.encoding == "utf-8-sig"


def test_cp1252_fallback_is_recorded() -> None:
    t = read_table("name,amount\nCafé Ìyá,500\n".encode("cp1252"), "a.csv")
    assert t.rows[1][0] == "Café Ìyá" and t.encoding == "cp1252"
    assert [w.code for w in t.warnings] == ["W_ENCODING_FALLBACK"]


def test_utf16_excel_unicode_text() -> None:
    t = read_table("a\tb\n1\t2\n".encode("utf-16"), "a.csv")
    assert t.rows == [["a", "b"], ["1", "2"]] and t.delimiter == "\t"


@pytest.mark.parametrize(("text", "delim"), [
    ("Date;Narration;Amount\n01/07/2026;POS STL;15,000.00\n02/07/2026;TRF;2,000.00\n", ";"),
    ("a\tb\tc\n1\t2\t3\n", "\t"),
    ("a|b\n1|2\n", "|"),
    ('a,b,c\n1,"15,000.00",x\n', ","),
])
def test_delimiter_sniffing(text: str, delim: str) -> None:
    assert sniff_delimiter(text) == delim


def test_ambiguous_delimiter_asks() -> None:
    with pytest.raises(ClarificationNeeded) as exc:
        sniff_delimiter("a,b;c\n1,2;3\n")
    assert exc.value.clarifications[0].code == "C_DELIMITER_AMBIGUOUS"


def test_explicit_delimiter_overrides_sniffing() -> None:
    assert read_table(b"a,b;c\n1,2;3\n", "a.csv", delimiter=";").rows[1] == ["1,2", "3"]


# --------------------------------------------------------------------------- traceability
def test_physical_line_numbers_survive_multiline_quotes() -> None:
    data = b'h1,h2\n1,"line one\nline two"\n2,x\n'
    t = read_table(data, "a.csv")
    assert t.lines == [1, 2, 4]  # the quoted record spans physical lines 2-3
    assert t.rows[1][1] == "line one\nline two"


def test_trailing_empty_rows_trimmed_and_reported_interior_kept() -> None:
    t = read_table(b"a,b\n1,2\n,\n3,4\n,\n\n", "a.csv")
    assert t.rows == [["a", "b"], ["1", "2"], ["", ""], ["3", "4"]]  # interior blank kept for the pipeline
    assert [w.code for w in t.warnings] == ["W_TRAILING_EMPTY_ROWS"]


def test_values_are_never_type_converted_in_csv() -> None:
    t = read_table(b"rrn,amount\n012345678901,1.50\n", "a.csv")
    assert t.rows[1] == ["012345678901", "1.50"]


def test_xlsx_cells_become_lossless_text() -> None:
    data = xlsx_bytes([["rrn", "amount", "when", "flag"],
                       [12345678901, 15000.5, datetime(2026, 7, 1, 9, 20, 28), True],
                       ["012345678901", 2500, None, None]], extra_sheets=1)
    t = read_table(data, "b.xlsx")
    assert t.rows[1] == ["12345678901", "15000.5", "2026-07-01 09:20:28", "TRUE"]
    assert t.cell_types[1] == ["number", "number", "datetime", "bool"]
    assert t.rows[2][:2] == ["012345678901", "2500"]  # text cell keeps its zeros; integral float -> '2500'
    assert t.sheet_name == "Statement" and [w.code for w in t.warnings] == ["W_MULTIPLE_SHEETS"]
    assert t.lines == [1, 2, 3]


def test_cell_converter_keeps_exact_double() -> None:
    """Excel can store 0.1+0.2 with all 17 significant digits; the converter must not hide that."""
    from etl.ingest import _cell_to_text
    assert _cell_to_text(0.1 + 0.2) == ("0.30000000000000004", "number")
    assert _cell_to_text(1e16) == ("1e+16", "number")  # later rejected as scientific by the amount parser


def test_safe_file_name_drops_client_paths() -> None:
    assert safe_file_name(r"C:\Users\ada\Desktop\statement.csv") == "statement.csv"
    assert safe_file_name("/home/ada/stmt.xlsx") == "stmt.xlsx"
