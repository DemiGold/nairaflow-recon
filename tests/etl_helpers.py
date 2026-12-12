"""Builders for small, hand-readable ETL test files (CSV/XLSX bytes in memory)."""

from __future__ import annotations

import io
import zipfile
from typing import Any

import openpyxl

from etl.pipeline import IngestOptions, IngestionResult, ingest_file
from etl.profiles import MappingProfile, load_profile_by_name

SALES_HEADER = "sale_id,transaction_timestamp,branch_name,cashier_id,payment_method,expected_amount_ngn,reference_note,payment_reference,terminal_id"
POS_HEADER = "transaction_id,terminal_id,rrn,transaction_time,settlement_time,gross_amount_ngn,fee_deducted_ngn,net_settled_ngn,status,payment_provider"
BANK_HEADER = "bank_ref,value_date,narration,credit_amount_ngn,debit_amount_ngn,balance_ngn,bank_name,account_identifier"


def csv_bytes(*lines: str, encoding: str = "utf-8") -> bytes:
    return ("\n".join(lines) + "\n").encode(encoding)


def xlsx_bytes(rows: list[list[Any]], *, extra_sheets: int = 0) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Statement"
    for r in rows:
        ws.append(r)
    for n in range(extra_sheets):
        wb.create_sheet(f"Other{n}")
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def add_zip_member(xlsx: bytes, name: str, content: bytes) -> bytes:
    """Return a copy of an XLSX with an extra archive member (e.g. a fake vbaProject.bin)."""
    src = zipfile.ZipFile(io.BytesIO(xlsx))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr(name, content)
    return out.getvalue()


def run(data: bytes, source: str, profile: str | MappingProfile = "", file_name: str = "",
        options: IngestOptions | None = None, **kw: Any) -> IngestionResult:
    prof = profile if isinstance(profile, MappingProfile) else load_profile_by_name(profile or f"{source}_standard")
    name = file_name or f"{source}.csv"
    return ingest_file(data, name, source, prof, options=options, **kw)


def codes_for_row(result: IngestionResult, source_row: int) -> set[str]:
    return set(result.issues.loc[result.issues["source_row"] == source_row, "code"])
