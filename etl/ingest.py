"""File intake and extraction: bytes -> grid of text cells, or a refusal.

This module decides only whether a file is *readable and safe*. It knows
nothing about sales, POS or bank semantics. Its output keeps every physical
row (preamble, header, data) with its original line/row number, so any value
can be traced back to the exact place in the uploaded file.

Safety rules (docs/09): parse as data only; never evaluate formulas or macros;
check size before parsing; check XLSX uncompressed size (zip-bomb guard);
identify type by content, not just by extension.
"""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import PurePath

from etl.issues import Clarification, ClarificationNeeded, FileRejected, Issue

ALLOWED_EXTENSIONS = (".csv", ".xlsx")
CSV_DELIMITERS = (",", ";", "\t", "|")
_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0"  # legacy .xls / .doc
_PDF_MAGIC = b"%PDF"


@dataclass(frozen=True)
class ExtractLimits:
    max_bytes: int = 25 * 1024 * 1024
    max_uncompressed_bytes: int = 200 * 1024 * 1024
    max_rows: int = 500_000


@dataclass
class ExtractedTable:
    """All physical rows of a file as text, plus how they were read."""

    rows: list[list[str]]
    lines: list[int]  # physical line (CSV) or worksheet row (XLSX) number of each row
    cell_types: list[list[str]]  # 'text' | 'number' | 'datetime' | 'bool' | 'empty'
    file_format: str
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    warnings: list[Issue] = field(default_factory=list)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_file_name(name: str) -> str:
    """Base name only: never keep client directory paths (privacy)."""
    return PurePath(name.replace("\\", "/")).name or "upload"


def detect_format(data: bytes, file_name: str) -> str:
    """Return 'csv' or 'xlsx' from extension AND content; raise FileRejected otherwise."""
    ext = PurePath(file_name.lower()).suffix
    if ext not in ALLOWED_EXTENSIONS:
        raise FileRejected("F_UNSUPPORTED_TYPE", f"Unsupported file type '{ext or 'none'}'; upload CSV or XLSX")
    head = data[:8]
    if head.startswith(_OLE_MAGIC) or head.startswith(_PDF_MAGIC):
        raise FileRejected("F_UNSUPPORTED_TYPE", "Content is a legacy Excel (.xls) or PDF file; save as XLSX or CSV")
    is_zip = head.startswith(_ZIP_MAGIC)
    if ext == ".xlsx" and not is_zip:
        raise FileRejected("F_TYPE_MISMATCH", "File is named .xlsx but is not an Excel workbook")
    if ext == ".csv" and is_zip:
        raise FileRejected("F_TYPE_MISMATCH", "File is named .csv but is a ZIP/Excel container")
    return "xlsx" if is_zip else "csv"


def read_table(data: bytes, file_name: str, *, limits: ExtractLimits = ExtractLimits(),
               delimiter: str | None = None, sheet_name: str | None = None) -> ExtractedTable:
    """Read an uploaded file into an ExtractedTable.

    Raises:
        FileRejected: the file is unreadable or unsafe (F_* code).
        ClarificationNeeded: the CSV delimiter cannot be determined reliably.
    """
    if len(data) == 0:
        raise FileRejected("F_EMPTY_FILE", "The file is empty")
    if len(data) > limits.max_bytes:
        raise FileRejected("F_TOO_LARGE", f"File exceeds the {limits.max_bytes // (1024 * 1024)} MB limit")
    fmt = detect_format(data, file_name)
    table = _read_csv(data, delimiter, limits) if fmt == "csv" else _read_xlsx(data, sheet_name, limits)
    _trim_trailing_empty(table)
    if not table.rows:
        raise FileRejected("F_EMPTY_FILE", "The file contains no rows")
    return table


# --------------------------------------------------------------------------- CSV
def _decode(data: bytes) -> tuple[str, str]:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeDecodeError as exc:
            raise FileRejected("F_ENCODING", "File is marked UTF-16 but cannot be decoded") from exc
    if b"\x00" in data:
        raise FileRejected("F_NOT_TEXT", "File contains binary data and is not a text CSV")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise FileRejected("F_ENCODING", "Text encoding not recognised (expected UTF-8 or Windows-1252)")


def sniff_delimiter(text: str) -> str:
    """Choose the delimiter that splits the first lines most consistently.

    For each candidate d, split the first 60 non-blank lines and find the
    modal field count k_d and the share c_d of lines having exactly k_d
    fields. Pick the candidate maximising (c_d, k_d), requiring k_d >= 2.
    An exact tie between two candidates is ambiguous -> ask the user.

    Example: a header 'Date;Narration;Amount' with rows like
    '01/07/2026;POS STL;15,000.00' gives ';' -> c=1.0, k=3 while ',' gives
    k=2 on data rows but 1 on the header -> lower consistency. ';' wins.
    """
    lines = [ln for ln in text.splitlines()[:200] if ln.strip()][:60]
    scores: dict[str, tuple[float, int]] = {}
    for d in CSV_DELIMITERS:
        counts = [len(r) for r in csv.reader(lines, delimiter=d)]
        if not counts:
            continue
        modal, freq = Counter(counts).most_common(1)[0]
        if modal >= 2:
            scores[d] = (freq / len(counts), modal)
    if not scores:
        return ","  # single-column file; mapping will report the missing columns
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        raise ClarificationNeeded([Clarification(
            "C_DELIMITER_AMBIGUOUS",
            f"The delimiter could be {ranked[0][0]!r} or {ranked[1][0]!r}. Which separates the columns?",
            options=tuple(d for d, _ in ranked[:2]))])
    return ranked[0][0]


def _read_csv(data: bytes, delimiter: str | None, limits: ExtractLimits) -> ExtractedTable:
    text, encoding = _decode(data)
    warnings: list[Issue] = []
    if encoding == "cp1252":
        warnings.append(Issue("W_ENCODING_FALLBACK", "Decoded as Windows-1252 (not UTF-8)"))
    delim = delimiter or sniff_delimiter(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    rows: list[list[str]] = []
    lines: list[int] = []
    start_line = 1
    try:
        for row in reader:
            rows.append(row)
            lines.append(start_line)
            start_line = reader.line_num + 1
            if len(rows) > limits.max_rows:
                raise FileRejected("F_TOO_MANY_ROWS", f"More than {limits.max_rows:,} rows")
    except csv.Error as exc:
        raise FileRejected("F_ENCODING", f"CSV structure could not be parsed near line {start_line}") from exc
    types = [["text" if c.strip() else "empty" for c in r] for r in rows]
    return ExtractedTable(rows, lines, types, "csv", encoding=encoding, delimiter=delim, warnings=warnings)


# --------------------------------------------------------------------------- XLSX
def _read_xlsx(data: bytes, sheet_name: str | None, limits: ExtractLimits) -> ExtractedTable:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        names = zf.namelist()
        infos = zf.infolist()
    except zipfile.BadZipFile as exc:
        raise FileRejected("F_CORRUPT_WORKBOOK", "The workbook is damaged or not a valid XLSX") from exc
    if "xl/workbook.xml" not in names:
        raise FileRejected("F_CORRUPT_WORKBOOK", "ZIP file is not an Excel workbook")
    if any(n.lower().endswith("vbaproject.bin") for n in names):
        raise FileRejected("F_MACRO_WORKBOOK", "Workbook contains macros; save it as a plain .xlsx without macros")
    if sum(i.file_size for i in infos) > limits.max_uncompressed_bytes:
        raise FileRejected("F_ARCHIVE_TOO_LARGE", "Workbook expands beyond the safe size limit")

    import openpyxl  # local import: only needed for XLSX

    warnings: list[Issue] = []
    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:  # openpyxl raises many types for malformed files
        raise FileRejected("F_CORRUPT_WORKBOOK", "The workbook could not be opened") from exc
    try:
        sheets = wb.sheetnames
        if sheet_name is None:
            chosen = sheets[0]
            if len(sheets) > 1:
                warnings.append(Issue("W_MULTIPLE_SHEETS", f"{len(sheets)} sheets found; used the first"))
        elif sheet_name in sheets:
            chosen = sheet_name
        else:
            raise FileRejected("F_SHEET_NOT_FOUND", "The requested worksheet does not exist")
        ws = wb[chosen]
        rows: list[list[str]] = []
        types: list[list[str]] = []
        lines: list[int] = []
        for idx, values in enumerate(ws.iter_rows(values_only=True), start=1):
            if idx > limits.max_rows + 1:
                raise FileRejected("F_TOO_MANY_ROWS", f"More than {limits.max_rows:,} rows")
            cells = [_cell_to_text(v) for v in values]
            rows.append([c for c, _ in cells])
            types.append([t for _, t in cells])
            lines.append(idx)
    finally:
        wb.close()
    return ExtractedTable(rows, lines, types, "xlsx", sheet_name=chosen, warnings=warnings)


def _cell_to_text(value: object) -> tuple[str, str]:
    """Convert an Excel cell value to text WITHOUT losing information.

    Floats use Python's shortest round-trip repr (15000.5 -> '15000.5'), so the
    exact binary value Excel stored is preserved for the amount parser to judge.
    Dates become ISO strings, which are unambiguous (no day/month question).
    """
    if value is None:
        return "", "empty"
    if isinstance(value, bool):
        return ("TRUE" if value else "FALSE"), "bool"
    if isinstance(value, int):
        return str(value), "number"
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value)), "number"
        return repr(value), "number"
    if isinstance(value, datetime):
        return value.isoformat(sep=" "), "datetime"
    if isinstance(value, (date, time)):
        return value.isoformat(), "datetime"
    return str(value), "text"


def _trim_trailing_empty(table: ExtractedTable) -> None:
    """Drop all-empty rows at the END only, recording how many (never silent)."""
    n = 0
    while table.rows and not any(c.strip() for c in table.rows[-1]):
        table.rows.pop()
        table.lines.pop()
        table.cell_types.pop()
        n += 1
    if n:
        table.warnings.append(Issue("W_TRAILING_EMPTY_ROWS", f"{n} empty row(s) at the end of the file ignored"))
