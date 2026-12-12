"""DuckDB schema for one reconciliation workspace (Phase 3).

Single source of truth for every table, column type and constraint. The DDL is
GENERATED from the specs below, so the persistence code (etl/database.py) and the
schema can never drift apart. docs/03 §4b explains each table.

How the tables relate (arrows = foreign keys, child -> parent):

    workspace_info            one row: this workspace's id (checked on every open)
    schema_migrations         which schema versions were applied, when

    source_files  <- ingestion_attempts <- ingestion_outcomes <- completed_ingestions
         ^                                                            ^
         |                                                            |
         +---------------- source_rows (EVERY data row, raw text) ----+
                                ^
                                +-- sales_records / pos_records / bank_lines (ACCEPTED rows, typed)
                                +-- ingestion_issues (one row per issue)
                                +-- duplicate_candidates (record -> earlier record)

Design rules encoded here:
  * Money is BIGINT kobo; amounts are positive magnitudes and direction is explicit.
  * Timestamps are TIMESTAMPTZ (an absolute instant); business dates are DATE.
  * Constraints are NEVER stricter than the ETL's acceptance rules, otherwise a
    valid file would fail to persist. They are a second line of defence.
  * Rows reference ``completed_ingestions``, so data can only exist for a file
    whose ingestion committed completely (no half-loaded files).
  * Transaction type (what kind of money event) is separate from status (where
    the event is in its lifecycle). Phase 2 only ACCEPTS sales and payments; the
    other types are allowed by the schema so later phases need no table rebuild.
"""

from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION = 1

ROW_STATUSES = ("VALID", "VALID_WITH_WARNINGS", "INVALID")
OUTCOME_STATUSES = ("COMPLETED", "FILE_REJECTED", "NEEDS_CLARIFICATION", "ALREADY_INGESTED", "FAILED")
SALES_TRANSACTION_TYPES = ("SALE", "REFUND", "VOID")
POS_TRANSACTION_TYPES = ("PAYMENT", "REFUND", "REVERSAL", "CHARGEBACK", "VOID", "SETTLEMENT_ADJUSTMENT")
BANK_LINE_TYPES = ("UNCLASSIFIED", "POS_SETTLEMENT", "TRANSFER_IN", "TRANSFER_OUT", "REVERSAL", "REFUND",
                   "CHARGEBACK", "BANK_CHARGE", "SETTLEMENT_ADJUSTMENT", "OTHER")
DUPLICATE_SCOPES = ("WITHIN_FILE", "CROSS_FILE")


def _in(col: str, values: tuple[str, ...]) -> str:
    return f"CHECK ({col} IN ({', '.join(repr(v) for v in values)}))"


@dataclass(frozen=True)
class Column:
    name: str
    sql_type: str
    constraint: str = ""


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    table_checks: tuple[str, ...] = ()

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    @property
    def types(self) -> dict[str, str]:
        return {c.name: c.sql_type for c in self.columns}

    def ddl(self) -> str:
        parts = [f"    {c.name} {c.sql_type} {c.constraint}".rstrip() for c in self.columns]
        parts += [f"    {chk}" for chk in self.table_checks]
        return f"CREATE TABLE {self.name} (\n" + ",\n".join(parts) + "\n)"


C = Column
V, B, I, TZ, D = "VARCHAR", "BIGINT", "INTEGER", "TIMESTAMPTZ", "DATE"
NN = "NOT NULL"
POSITIVE = "CHECK ({c} > 0)"

# --------------------------------------------------------------------------- workspace + audit tables
WORKSPACE_INFO = Table("workspace_info", (
    C("workspace_id", V, "PRIMARY KEY CHECK (regexp_full_match(workspace_id, '^ws_[0-9a-f]{32}$'))"),
    C("created_at", TZ, NN),
    C("created_by_schema_version", I, NN),
))

WORKSPACE_SESSIONS = Table("workspace_sessions", (
    C("session_id", B, "PRIMARY KEY DEFAULT nextval('seq_session')"),
    C("opened_at", TZ, NN),
))

SOURCE_FILES = Table("source_files", (
    C("source_file_id", V, "PRIMARY KEY"),  # '<source_type>:<sha256>'
    C("source_type", V, f"{NN} {_in('source_type', ('sales', 'pos', 'bank'))}"),
    C("file_sha256", V, f"{NN} CHECK (regexp_full_match(file_sha256, '^[0-9a-f]{{64}}$'))"),
    C("file_size_bytes", B, f"{NN} CHECK (file_size_bytes >= 0)"),
    C("first_file_name", V, NN),
    C("first_seen_at", TZ, NN),
), ("CHECK (source_file_id = source_type || ':' || file_sha256)",))

INGESTION_ATTEMPTS = Table("ingestion_attempts", (
    C("attempt_id", B, "PRIMARY KEY DEFAULT nextval('seq_attempt')"),
    C("source_file_id", V, f"{NN} REFERENCES source_files(source_file_id)"),
    C("file_name", V, NN),
    C("profile_name", V, NN),
    C("pipeline_version", V, NN),
    C("schema_version", I, NN),
    C("started_at", TZ, NN),
))

_COUNTS = ("rows_read", "rows_accepted", "rows_rejected", "rows_accepted_clean", "rows_flagged",
           "rows_with_warnings", "duplicates_within_file", "duplicates_cross_file")
INGESTION_OUTCOMES = Table("ingestion_outcomes", (
    C("attempt_id", B, "PRIMARY KEY REFERENCES ingestion_attempts(attempt_id)"),
    C("status", V, f"{NN} {_in('status', OUTCOME_STATUSES)}"),
    C("finished_at", TZ, NN),
    C("pipeline_run_id", V),
    *(C(n, I, f"{NN} DEFAULT 0 CHECK ({n} >= 0)") for n in _COUNTS),
    C("record_json", V),  # full IngestionRecord (docs/04 §7)
    C("clarifications_json", V),  # questions a human must answer (NEEDS_CLARIFICATION)
    C("error_class", V),  # exception class only for FAILED (never message text)
), (
    "CHECK (status <> 'COMPLETED' OR rows_read = rows_accepted + rows_rejected)",
    "CHECK (rows_accepted = rows_accepted_clean + rows_flagged)",
    "CHECK ((status = 'FAILED') = (error_class IS NOT NULL))",
))

# One row per file whose ingestion COMMITTED. Its primary key is the persistent
# idempotency guarantee: the same bytes (for the same source type) can complete once.
COMPLETED_INGESTIONS = Table("completed_ingestions", (
    C("source_file_id", V, "PRIMARY KEY REFERENCES source_files(source_file_id)"),
    C("attempt_id", B, f"{NN} UNIQUE REFERENCES ingestion_outcomes(attempt_id)"),
    C("completed_at", TZ, NN),
))

SOURCE_ROWS = Table("source_rows", (
    C("record_uid", V, "PRIMARY KEY"),  # '<source_type>:<sha256[:12]>:<source_row>'
    C("source_file_id", V, f"{NN} REFERENCES source_files(source_file_id)"),
    C("attempt_id", B, f"{NN} REFERENCES completed_ingestions(attempt_id)"),
    C("source_type", V, f"{NN} {_in('source_type', ('sales', 'pos', 'bank'))}"),
    C("source_row", I, f"{NN} CHECK (source_row >= 1)"),  # 1-based data row
    C("source_line", I, f"{NN} CHECK (source_line >= 1)"),  # physical line / sheet row
    C("row_status", V, f"{NN} {_in('row_status', ROW_STATUSES)}"),
    C("duplicate_status", V, f"{NN} {_in('duplicate_status', ('NONE', 'SUSPECTED', 'NOT_EVALUATED'))}"),
    C("issue_codes", V, NN),
    C("raw_json", V, NN),  # original cell text by header (account numbers already masked)
), (
    "UNIQUE (source_file_id, source_row)",
    "CHECK (record_uid = source_type || ':' || substr(split_part(source_file_id, ':', 2), 1, 12)"
    " || ':' || CAST(source_row AS VARCHAR))",
    "CHECK ((row_status = 'INVALID') = (duplicate_status = 'NOT_EVALUATED'))",
))

# --------------------------------------------------------------------------- typed tables (accepted rows only)
_LINEAGE = (
    C("record_uid", V, "PRIMARY KEY REFERENCES source_rows(record_uid)"),
    C("source_file_id", V, f"{NN} REFERENCES source_files(source_file_id)"),
    C("row_status", V, f"{NN} {_in('row_status', ('VALID', 'VALID_WITH_WARNINGS'))}"),
    C("duplicate_status", V, f"{NN} {_in('duplicate_status', ('NONE', 'SUSPECTED'))}"),
    C("content_fingerprint", V, f"{NN} CHECK (length(content_fingerprint) = 64)"),
)
_FUTURE_LINK = (
    C("original_reference", V),  # e.g. the RRN a refund/reversal points back to (future phases)
    C("original_record_uid", V, "REFERENCES source_rows(record_uid)"),
)

SALES_RECORDS = Table("sales_records", (
    *_LINEAGE,
    C("transaction_type", V, f"{NN} {_in('transaction_type', SALES_TRANSACTION_TYPES)}"),
    C("amount_direction", V, f"{NN} {_in('amount_direction', ('IN', 'OUT'))}"),
    *_FUTURE_LINK,
    C("sale_id", V, NN), C("sale_id_norm", V, NN),
    C("transaction_timestamp_raw", V, NN), C("transaction_timestamp_utc", TZ, NN),
    C("transaction_timestamp_tz_source", V, NN), C("business_date", D, NN),
    C("branch_name", V, NN), C("cashier_id", V, NN),
    C("payment_method_raw", V, NN), C("payment_method", V, NN),
    C("expected_amount_kobo", B, f"{NN} {POSITIVE.format(c='expected_amount_kobo')}"),
    C("reference_note", V),
    C("payment_reference", V), C("payment_reference_norm", V),
    C("terminal_id", V), C("terminal_id_norm", V),
), (
    "CHECK (transaction_type <> 'SALE' OR amount_direction = 'IN')",
    "CHECK (transaction_type NOT IN ('REFUND', 'VOID') OR amount_direction = 'OUT')",
))

POS_RECORDS = Table("pos_records", (
    *_LINEAGE,
    C("transaction_type", V, f"{NN} {_in('transaction_type', POS_TRANSACTION_TYPES)}"),
    C("amount_direction", V, f"{NN} {_in('amount_direction', ('IN', 'OUT'))}"),
    *_FUTURE_LINK,
    C("transaction_id", V), C("transaction_id_norm", V),
    C("terminal_id", V, NN), C("terminal_id_norm", V, NN),
    C("rrn", V), C("rrn_norm", V),
    C("transaction_time_raw", V, NN), C("transaction_time_utc", TZ, NN),
    C("transaction_time_tz_source", V, NN), C("business_date", D, NN),
    C("settlement_time_raw", V), C("settlement_time_utc", TZ), C("settlement_time_tz_source", V),
    C("gross_amount_kobo", B, f"{NN} {POSITIVE.format(c='gross_amount_kobo')}"),
    C("fee_deducted_kobo", B, "CHECK (fee_deducted_kobo >= 0)"),
    C("net_settled_kobo", B, POSITIVE.format(c="net_settled_kobo")),
    C("status_raw", V, NN),
    C("status", V, f"{NN} {_in('status', ('APPROVED', 'PENDING', 'FAILED', 'REVERSED', 'SETTLED'))}"),
    C("payment_provider_raw", V, NN), C("payment_provider", V, NN),
), (
    "CHECK (COALESCE(rrn_norm, '') <> '' OR COALESCE(transaction_id_norm, '') <> '')",
    "CHECK (transaction_type <> 'PAYMENT' OR amount_direction = 'IN')",
    "CHECK (transaction_type NOT IN ('REFUND', 'REVERSAL', 'CHARGEBACK', 'VOID') OR amount_direction = 'OUT')",
))

BANK_LINES = Table("bank_lines", (
    *_LINEAGE,
    C("line_type", V, f"{NN} DEFAULT 'UNCLASSIFIED' {_in('line_type', BANK_LINE_TYPES)}"),
    *_FUTURE_LINK,
    C("bank_ref", V, NN), C("bank_ref_norm", V, NN),
    C("value_date_raw", V, NN), C("value_date", D, NN),
    C("narration", V, NN),
    C("credit_amount_kobo", B, POSITIVE.format(c="credit_amount_kobo")),
    C("debit_amount_kobo", B, POSITIVE.format(c="debit_amount_kobo")),
    C("dr_cr_raw", V),
    C("balance_kobo", B),  # may be negative (overdraft)
    C("bank_name", V, NN),
    C("account_masked", V, NN),
), ("CHECK ((credit_amount_kobo IS NULL) <> (debit_amount_kobo IS NULL))",))

TYPED_TABLES: dict[str, Table] = {"sales": SALES_RECORDS, "pos": POS_RECORDS, "bank": BANK_LINES}
STORAGE_ONLY_COLUMNS = {c.name for c in _LINEAGE + _FUTURE_LINK} | {"transaction_type", "amount_direction",
                                                                      "line_type"}

# --------------------------------------------------------------------------- issues + duplicates
INGESTION_ISSUES = Table("ingestion_issues", (
    C("issue_id", B, "PRIMARY KEY DEFAULT nextval('seq_issue')"),
    C("attempt_id", B, f"{NN} REFERENCES completed_ingestions(attempt_id)"),
    C("record_uid", V, "REFERENCES source_rows(record_uid)"),  # NULL = file-level warning
    C("source_row", I),
    C("source_line", I),
    C("field", V),
    C("code", V, NN),
    C("severity", V, f"{NN} {_in('severity', ('error', 'warning', 'duplicate'))}"),
    C("message", V, NN),
    C("raw_value", V),
    C("related_row", I),
), ("CHECK ((record_uid IS NULL) = (source_row IS NULL))",))

DUPLICATE_CANDIDATES = Table("duplicate_candidates", (
    C("candidate_id", B, "PRIMARY KEY DEFAULT nextval('seq_candidate')"),
    C("record_uid", V, f"{NN} REFERENCES source_rows(record_uid)"),
    C("duplicate_of_uid", V, f"{NN} REFERENCES source_rows(record_uid)"),
    C("code", V, NN),
    C("scope", V, f"{NN} {_in('scope', DUPLICATE_SCOPES)}"),
    C("evidence", V, NN),
    C("detected_by_attempt", B, f"{NN} REFERENCES completed_ingestions(attempt_id)"),
), ("CHECK (record_uid <> duplicate_of_uid)", "UNIQUE (record_uid, duplicate_of_uid, code)"))

ALL_TABLES: tuple[Table, ...] = (
    WORKSPACE_INFO, WORKSPACE_SESSIONS, SOURCE_FILES, INGESTION_ATTEMPTS, INGESTION_OUTCOMES,
    COMPLETED_INGESTIONS, SOURCE_ROWS, SALES_RECORDS, POS_RECORDS, BANK_LINES, INGESTION_ISSUES,
    DUPLICATE_CANDIDATES,
)

VIEWS = (
    # Status of every attempt; an attempt with no outcome row was interrupted
    # (process crash / power loss) before it could record one.
    """CREATE VIEW v_ingestion_attempts AS
    SELECT a.*, COALESCE(o.status, 'INCOMPLETE') AS status, o.finished_at, o.pipeline_run_id,
           o.rows_read, o.rows_accepted, o.rows_rejected, o.rows_accepted_clean, o.rows_flagged,
           o.rows_with_warnings, o.duplicates_within_file, o.duplicates_cross_file, o.error_class
    FROM ingestion_attempts a LEFT JOIN ingestion_outcomes o USING (attempt_id)""",
    # Rejected rows are never deleted; they live in source_rows with their error codes.
    """CREATE VIEW v_rejected_rows AS
    SELECT r.record_uid, r.source_type, r.source_file_id, f.first_file_name AS file_name, r.attempt_id,
           r.source_row, r.source_line, r.issue_codes, r.raw_json
    FROM source_rows r JOIN source_files f USING (source_file_id)
    WHERE r.row_status = 'INVALID'""",
)

MIGRATIONS: dict[int, tuple[str, list[str]]] = {
    1: ("initial analytical storage schema", [
        "CREATE SEQUENCE seq_session START 1",
        "CREATE SEQUENCE seq_attempt START 1",
        "CREATE SEQUENCE seq_issue START 1",
        "CREATE SEQUENCE seq_candidate START 1",
        *(t.ddl() for t in ALL_TABLES),
        *VIEWS,
    ]),
}
assert max(MIGRATIONS) == SCHEMA_VERSION
