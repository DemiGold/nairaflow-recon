"""Catalogue of ingestion outcomes: file rejections, clarifications, row issues.

Every problem the ETL can report has exactly one code here. Codes are stable
identifiers used in the rejected-rows table, the ingestion record, tests and
docs/04 §5 (a test checks the doc lists every code).

Outcome levels, from most to least severe:

    FILE      the file cannot be read at all (unreadable, unsafe, unsupported)   -> F_*
    CLARIFY   the file is readable but a human decision is needed first          -> C_*
    ERROR     one row cannot be trusted; it is REJECTED (kept, never deleted)    -> E_*
    WARNING   row accepted but suspicious or auto-normalised; review advised     -> W_*
    DUPLICATE row accepted but is a duplicate CANDIDATE; never auto-deleted      -> D_*
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field  # attribute named "field" would shadow it
from enum import Enum


class Severity(str, Enum):
    FILE = "file"
    CLARIFY = "clarify"
    ERROR = "error"
    WARNING = "warning"
    DUPLICATE = "duplicate"


CATALOGUE: dict[str, tuple[Severity, str]] = {
    # ---- file rejected (unreadable / unsafe) -------------------------------
    "F_EMPTY_FILE": (Severity.FILE, "File contains no bytes or no rows"),
    "F_TOO_LARGE": (Severity.FILE, "File exceeds the configured upload size limit"),
    "F_UNSUPPORTED_TYPE": (Severity.FILE, "Extension or content is not CSV or XLSX (e.g. .xls, .xlsm, PDF)"),
    "F_TYPE_MISMATCH": (Severity.FILE, "Extension does not match the file's actual content"),
    "F_NOT_TEXT": (Severity.FILE, "CSV contains binary data (NUL bytes)"),
    "F_ENCODING": (Severity.FILE, "Text encoding could not be decoded"),
    "F_MACRO_WORKBOOK": (Severity.FILE, "Workbook contains macros (VBA); refused for safety"),
    "F_ARCHIVE_TOO_LARGE": (Severity.FILE, "XLSX expands beyond the safe uncompressed size (possible zip bomb)"),
    "F_CORRUPT_WORKBOOK": (Severity.FILE, "XLSX could not be opened as a workbook"),
    "F_SHEET_NOT_FOUND": (Severity.FILE, "Requested worksheet does not exist"),
    "F_TOO_MANY_ROWS": (Severity.FILE, "File exceeds the configured row limit"),
    # ---- clarification needed (readable, but a human must decide) ----------
    "C_HEADER_NOT_FOUND": (Severity.CLARIFY, "No row in the search window looks like a header for this profile"),
    "C_MISSING_COLUMNS": (Severity.CLARIFY, "Required canonical fields are not mapped to any column"),
    "C_DUPLICATE_COLUMN_MAPPING": (Severity.CLARIFY, "Two columns map to the same canonical field"),
    "C_DELIMITER_AMBIGUOUS": (Severity.CLARIFY, "CSV delimiter cannot be determined reliably"),
    "C_DATE_ORDER_AMBIGUOUS": (Severity.CLARIFY, "Dates are valid as both day-first and month-first"),
    "C_DATE_ORDER_CONFLICT": (Severity.CLARIFY, "Some dates are only valid day-first, others only month-first"),
    # ---- row errors: row rejected ------------------------------------------
    "E_EMPTY_ROW": (Severity.ERROR, "Row has no values (interior blank row)"),
    "E_ROW_TOO_LONG": (Severity.ERROR, "Row has more non-empty fields than the header (misaligned; often an unquoted comma in an amount)"),
    "E_REQUIRED": (Severity.ERROR, "Required field is empty"),
    "E_REQUIRED_ONE_OF": (Severity.ERROR, "At least one of a group of identifier fields is required"),
    "E_AMOUNT_FORMAT": (Severity.ERROR, "Amount is not a recognisable NGN amount"),
    "E_AMOUNT_PRECISION": (Severity.ERROR, "Amount has more than two decimal places"),
    "E_AMOUNT_SCIENTIFIC": (Severity.ERROR, "Amount in scientific notation (often Excel corruption)"),
    "E_AMOUNT_CURRENCY": (Severity.ERROR, "Amount is marked with a non-NGN currency"),
    "E_AMOUNT_SIGN_CONFLICT": (Severity.ERROR, "Sign markers contradict each other or the column (e.g. CR with a minus, negative credit)"),
    "E_AMOUNT_NONPOSITIVE": (Severity.ERROR, "Amount must be greater than zero for this field"),
    "E_TS_FORMAT": (Severity.ERROR, "Timestamp is not a valid recognisable date/time"),
    "E_DATE_FORMAT": (Severity.ERROR, "Date is not a valid recognisable date"),
    "E_TS_TIMEZONE_UNKNOWN": (Severity.ERROR, "Timestamp has no offset and no timezone is configured for its source"),
    "E_METHOD_UNKNOWN": (Severity.ERROR, "Payment method not recognised (configure an alias)"),
    "E_STATUS_UNMAPPED": (Severity.ERROR, "POS status label not in the provider's status map"),
    "E_PROVIDER_UNKNOWN": (Severity.ERROR, "Payment provider not configured"),
    "E_DRCR_BOTH": (Severity.ERROR, "Bank line has both a credit and a debit amount"),
    "E_DRCR_NONE": (Severity.ERROR, "Bank line has neither a credit nor a debit amount"),
    # ---- row warnings: accepted, suspicious or normalised ------------------
    "W_SHORT_ROW": (Severity.WARNING, "Row has fewer fields than the header; missing cells treated as empty"),
    "W_EXCEL_FLOAT_ROUNDED": (Severity.WARNING, "Excel numeric cell carried binary-float noise; rounded to the kobo"),
    "W_NEGATIVE_SIGN_NORMALISED": (Severity.WARNING, "Negative sign on a debit/fee column interpreted as a magnitude"),
    "W_NUMERIC_IDENTIFIER": (Severity.WARNING, "Identifier stored as a number in Excel; leading zeros may have been lost"),
    "W_REFERENCE_SCIENTIFIC": (Severity.WARNING, "Identifier looks like scientific notation; digits were probably lost"),
    "W_RRN_FORMAT": (Severity.WARNING, "RRN is not 12 digits"),
    "W_NET_MISMATCH": (Severity.WARNING, "gross - fee != net"),
    "W_SETTLED_INCOMPLETE": (Severity.WARNING, "Status SETTLED but settlement time, fee or net is missing"),
    "W_TS_ORDER": (Severity.WARNING, "Settlement time is before transaction time"),
    "W_TS_DATE_ONLY": (Severity.WARNING, "Timestamp has no time of day; midnight assumed"),
    "W_TWO_DIGIT_YEAR": (Severity.WARNING, "Two-digit year interpreted as 20YY"),
    "W_BALANCE_BREAK": (Severity.WARNING, "Running balance does not follow from the previous line"),
    "W_OUT_OF_PERIOD": (Severity.WARNING, "Record date is outside the declared reporting period"),
    "W_BANK_REF_REUSED": (Severity.WARNING, "Bank reference reused on a different line in the same account"),
    # file-level warnings (attached to no row)
    "W_ENCODING_FALLBACK": (Severity.WARNING, "File was not UTF-8; decoded with a fallback encoding"),
    "W_PREAMBLE_SKIPPED": (Severity.WARNING, "Rows above the detected header were skipped as preamble"),
    "W_TRAILING_EMPTY_ROWS": (Severity.WARNING, "Empty rows at the end of the file were ignored"),
    "W_MULTIPLE_SHEETS": (Severity.WARNING, "Workbook has several sheets; the first was used"),
    "W_UNMAPPED_COLUMNS": (Severity.WARNING, "Some columns are not mapped; preserved in raw rows only"),
    "W_DATE_ORDER_INFERRED": (Severity.WARNING, "Day/month order inferred from values that are only valid one way"),
    "W_BALANCE_ORDER_DESCENDING": (Severity.WARNING, "Statement appears to be newest-first; continuity checked in that order"),
    # ---- duplicate candidates: accepted, flagged, never deleted ------------
    "D_EXACT_ROW": (Severity.DUPLICATE, "Row identical to an earlier row in the same file"),
    "D_STRONG_KEY": (Severity.DUPLICATE, "Same strong identifier as an earlier row (e.g. provider + terminal + RRN)"),
    "D_ID_REUSED": (Severity.DUPLICATE, "Same sale_id as an earlier row but different content"),
    # ---- cross-file duplicate candidates (storage layer, etl/database.py) ----
    "D_EXACT_ROW_CROSS_FILE": (Severity.DUPLICATE, "Same canonical content as an accepted row from an earlier file in this workspace (overlapping export)"),
    "D_STRONG_KEY_CROSS_FILE": (Severity.DUPLICATE, "Same strong identifier as a row from an earlier file, different content (e.g. status updated between exports)"),
    "D_ID_REUSED_CROSS_FILE": (Severity.DUPLICATE, "Same sale_id as a row from an earlier file but different content"),
}


def severity_of(code: str) -> Severity:
    """Severity for a known code (KeyError for unknown codes is intentional)."""
    return CATALOGUE[code][0]


@dataclass(frozen=True)
class Issue:
    """One finding about one row (or the whole file when source_row is None).

    ``message`` must never contain sensitive values; ``raw_value`` carries the
    offending text separately (account identifiers are masked before this).
    """

    code: str
    message: str
    source_row: int | None = None
    field: str | None = None
    raw_value: str = ""
    related_row: int | None = None

    def __post_init__(self) -> None:
        if self.code not in CATALOGUE:
            raise ValueError(f"Unknown issue code {self.code!r}")

    @property
    def severity(self) -> Severity:
        return severity_of(self.code)


@dataclass(frozen=True)
class Clarification:
    """A question the user must answer before the file can be processed."""

    code: str
    question: str
    field: str | None = None
    options: tuple[str, ...] = ()
    evidence: dict[str, object] = dc_field(default_factory=dict)

    def __post_init__(self) -> None:
        if severity_of(self.code) is not Severity.CLARIFY:
            raise ValueError(f"{self.code} is not a clarification code")


class FileRejected(Exception):
    """The file cannot be read safely. Carries an F_* code."""

    def __init__(self, code: str, message: str) -> None:
        if severity_of(code) is not Severity.FILE:
            raise ValueError(f"{code} is not a file-rejection code")
        super().__init__(message)
        self.code = code
        self.message = message


class ClarificationNeeded(Exception):
    """Processing paused: one or more human decisions are required."""

    def __init__(self, clarifications: list[Clarification]) -> None:
        super().__init__("; ".join(c.question for c in clarifications))
        self.clarifications = clarifications
