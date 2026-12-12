"""Ingestion pipeline: one uploaded file -> canonical records + full accounting.

    bytes ─► intake/extract ─► header + column mapping ─► date-order decisions
          ─► row validation ─► balance & reference checks ─► duplicate flags
          ─► DataFrames + IngestionRecord (counts that reconcile exactly)

File outcomes (IngestionStatus):
    FILE_REJECTED        unreadable/unsafe file; nothing ingested (F_* code)
    NEEDS_CLARIFICATION  readable, but a human must decide (C_* questions); nothing ingested
    ALREADY_INGESTED     identical bytes were already ingested in this session (idempotency)
    COMPLETED            every data row is either ACCEPTED or REJECTED

Row accounting for COMPLETED files (docs/04 §7):
    rows_read     = rows_accepted + rows_rejected                      (partition)
    rows_accepted = rows_accepted_clean + rows_flagged                 (partition)
    rows_flagged  = accepted rows with >= 1 warning OR duplicate flag
    rows_with_warnings, duplicate_candidates: overlapping subsets of rows_flagged
    issue_counts: number of ISSUES per code (one row may carry several)

Loading into DuckDB is Phase 3; this module returns DataFrames.
"""

from __future__ import annotations

import hashlib
import json
import time as _time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from etl.deduplication import DedupInput, bank_reference_reuse, flag_duplicates
from etl.ingest import ExtractLimits, read_table, safe_file_name, sha256_bytes
from etl.issues import Clarification, ClarificationNeeded, FileRejected, Issue, Severity
from etl.normalization import mask_account, resolve_date_order
from etl.profiles import MappingProfile, detect_header, resolve_columns
from etl.schemas import SCHEMAS
from etl.validation import (
    RowInput, RowOutcome, ValidationContext, all_record_columns, check_balance_continuity, validate_row,
)
from utils.config import ProviderConfig, load_business_rules, load_providers
from utils.logging_setup import get_logger

PIPELINE_VERSION = "2.0.0"
log = get_logger("etl.pipeline")


class IngestionStatus(str, Enum):
    COMPLETED = "COMPLETED"
    FILE_REJECTED = "FILE_REJECTED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    ALREADY_INGESTED = "ALREADY_INGESTED"


@dataclass
class IngestOptions:
    """Per-run choices, typically the user's answers to clarifications."""

    date_orders: dict[str, str] = field(default_factory=dict)  # field -> 'DMY' | 'MDY'
    column_overrides: dict[str, str] = field(default_factory=dict)  # canonical field -> exact header
    sheet_name: str | None = None
    delimiter: str | None = None
    period: tuple[date, date] | None = None
    limits: ExtractLimits | None = None


@dataclass
class IngestionRecord:
    """Everything needed to audit how one file was ingested."""

    status: str
    source_type: str
    file_name: str
    file_sha256: str
    file_size_bytes: int
    profile_name: str
    pipeline_version: str = PIPELINE_VERSION
    run_id: str = ""
    file_format: str = ""
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    header_line: int | None = None
    preamble_rows: int = 0
    column_map: dict[str, str] = field(default_factory=dict)
    constants_applied: list[str] = field(default_factory=list)
    unmapped_columns: list[str] = field(default_factory=list)
    date_order_decisions: dict[str, str] = field(default_factory=dict)
    timezone_sources: dict[str, dict[str, int]] = field(default_factory=dict)
    balance_order: str = "n/a"
    rows_read: int = 0
    rows_accepted: int = 0
    rows_rejected: int = 0
    rows_accepted_clean: int = 0
    rows_flagged: int = 0
    rows_with_warnings: int = 0
    duplicate_candidates: int = 0
    issue_counts: dict[str, int] = field(default_factory=dict)
    rejected_rows_by_code: dict[str, int] = field(default_factory=dict)
    file_warnings: list[dict[str, str]] = field(default_factory=list)
    file_rejection: dict[str, str] | None = None
    processing_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def check_invariants(self) -> None:
        """Raise AssertionError if the counts do not reconcile (a bug, never user data)."""
        if self.status != IngestionStatus.COMPLETED.value:
            return
        assert self.rows_read == self.rows_accepted + self.rows_rejected, "read != accepted + rejected"
        assert self.rows_accepted == self.rows_accepted_clean + self.rows_flagged, "accepted != clean + flagged"
        assert max(self.rows_with_warnings, self.duplicate_candidates) <= self.rows_flagged
        assert self.rows_flagged <= self.rows_with_warnings + self.duplicate_candidates


@dataclass
class IngestionResult:
    status: IngestionStatus
    record: IngestionRecord
    records: pd.DataFrame = field(default_factory=pd.DataFrame)  # all data rows, typed, with row_status
    raw_rows: pd.DataFrame = field(default_factory=pd.DataFrame)  # original text (accounts masked)
    issues: pd.DataFrame = field(default_factory=pd.DataFrame)  # one row per issue
    rejected: pd.DataFrame = field(default_factory=pd.DataFrame)  # rejected-rows table
    clarifications: list[Clarification] = field(default_factory=list)

    @property
    def accepted(self) -> pd.DataFrame:
        return self.records[self.records["row_status"] != "INVALID"] if len(self.records) else self.records


class IngestionRegistry:
    """Session-scoped record of ingested file hashes (idempotency).

    Phase 3 persists this in the session's DuckDB; for now it is in memory.
    """

    def __init__(self) -> None:
        self._runs: dict[tuple[str, str], str] = {}

    def seen(self, source_type: str, sha: str) -> str | None:
        return self._runs.get((source_type, sha))

    def remember(self, source_type: str, sha: str, run_id: str) -> None:
        self._runs[(source_type, sha)] = run_id


ISSUE_COLUMNS = ["source_row", "source_line", "field", "code", "severity", "message", "raw_value", "related_row"]


def ingest_path(path: Path, source_type: str, profile: MappingProfile, **kwargs: Any) -> IngestionResult:
    """Convenience wrapper for local files (tests, CLI)."""
    return ingest_file(Path(path).read_bytes(), Path(path).name, source_type, profile, **kwargs)


def ingest_file(data: bytes, file_name: str, source_type: str, profile: MappingProfile, *,
                providers: dict[str, ProviderConfig] | None = None, rules: dict[str, Any] | None = None,
                options: IngestOptions | None = None, registry: IngestionRegistry | None = None) -> IngestionResult:
    """Ingest one file. Never raises for bad *data*; bad data becomes issues/statuses."""
    started = _time.perf_counter()
    if profile.source_type != source_type:
        raise ValueError(f"Profile {profile.name} is for {profile.source_type}, not {source_type}")
    options = options or IngestOptions()
    providers = providers if providers is not None else load_providers()
    rules = rules if rules is not None else load_business_rules()
    limits = options.limits or ExtractLimits(max_bytes=int(rules["ingestion"]["max_upload_megabytes"]) * 1024 * 1024)

    sha = sha256_bytes(data)
    rec = IngestionRecord(status="", source_type=source_type, file_name=safe_file_name(file_name), file_sha256=sha,
                          file_size_bytes=len(data), profile_name=profile.name)
    opts_fingerprint = json.dumps({"o": options.date_orders, "c": options.column_overrides, "s": options.sheet_name,
                                   "d": options.delimiter, "p": str(options.period)}, sort_keys=True)
    rec.run_id = hashlib.sha256(f"{sha}|{source_type}|{profile.name}|{opts_fingerprint}".encode()).hexdigest()[:16]

    def finish(status: IngestionStatus, **parts: Any) -> IngestionResult:
        rec.status = status.value
        rec.processing_ms = int((_time.perf_counter() - started) * 1000)
        rec.check_invariants()
        if status is IngestionStatus.COMPLETED and registry is not None:
            registry.remember(source_type, sha, rec.run_id)
        log.info("ingestion finished", extra={"ctx": {
            "run_id": rec.run_id, "status": rec.status, "source_type": source_type, "rows_read": rec.rows_read,
            "rows_accepted": rec.rows_accepted, "rows_rejected": rec.rows_rejected}})
        return IngestionResult(status, rec, **parts)

    if registry is not None and (prior := registry.seen(source_type, sha)):
        rec.file_warnings.append({"code": "ALREADY_INGESTED", "message": f"Identical file ingested in run {prior}"})
        return finish(IngestionStatus.ALREADY_INGESTED)

    # 1. intake + extraction -------------------------------------------------
    try:
        table = read_table(data, file_name, limits=limits, delimiter=options.delimiter or profile.delimiter,
                           sheet_name=options.sheet_name)
    except FileRejected as exc:
        rec.file_rejection = {"code": exc.code, "message": exc.message}
        return finish(IngestionStatus.FILE_REJECTED)
    except ClarificationNeeded as exc:
        return finish(IngestionStatus.NEEDS_CLARIFICATION, clarifications=exc.clarifications)
    rec.file_format, rec.encoding, rec.delimiter, rec.sheet_name = (
        table.file_format, table.encoding, table.delimiter, table.sheet_name)
    file_warnings: list[Issue] = list(table.warnings)

    # 2. header + column mapping ---------------------------------------------
    detection = detect_header(table.rows, profile)
    if detection.header_index is None:
        assert detection.clarification is not None
        return finish(IngestionStatus.NEEDS_CLARIFICATION, clarifications=[detection.clarification])
    h = detection.header_index
    header_cells = table.rows[h]
    width = max((i + 1 for i, c in enumerate(header_cells) if c.strip()), default=0)
    header = header_cells[:width]
    rec.header_line, rec.preamble_rows = table.lines[h], h
    if h:
        file_warnings.append(Issue("W_PREAMBLE_SKIPPED", f"{h} row(s) above the header skipped"))
    resolution = resolve_columns(header, profile, options.column_overrides)
    if resolution.clarifications:
        return finish(IngestionStatus.NEEDS_CLARIFICATION, clarifications=resolution.clarifications)
    rec.column_map = {f: header[i] for f, i in resolution.field_to_index.items()}
    rec.constants_applied = sorted(resolution.constants)
    rec.unmapped_columns = resolution.unmapped_headers
    if resolution.unmapped_headers:
        file_warnings.append(Issue("W_UNMAPPED_COLUMNS", f"Unmapped columns: {resolution.unmapped_headers}"))
    raw_names = _unique_names(header)
    account_idx = resolution.field_to_index.get("account_identifier")

    # 3. structural row checks -------------------------------------------------
    data_idx = range(h + 1, len(table.rows))
    rows_in: list[RowInput] = []
    raw_records: list[dict[str, Any]] = []
    structural: dict[int, list[Issue]] = {}
    for n, i in enumerate(data_idx, start=1):
        cells = list(table.rows[i])
        types = list(table.cell_types[i])
        line = table.lines[i]
        pre: list[Issue] = []
        extra = cells[width:]
        if any(c.strip() for c in extra):
            structural[n] = [Issue("E_ROW_TOO_LONG", f"{len(cells)} fields for a {width}-column header", n)]
        elif not any(c.strip() for c in cells):
            structural[n] = [Issue("E_EMPTY_ROW", "Row has no values", n)]
        if len(cells) < width:
            pre.append(Issue("W_SHORT_ROW", f"{len(cells)} fields for a {width}-column header", n))
        cells = (cells + [""] * width)[:width]
        types = (types + ["empty"] * width)[:width]
        if account_idx is not None and cells[account_idx].strip():
            cells[account_idx] = mask_account(cells[account_idx])  # never keep full account numbers
        raw = {"source_row": n, "source_line": line, **dict(zip(raw_names, cells))}
        if any(c.strip() for c in extra):
            raw["_extra_fields"] = json.dumps(extra)
        raw_records.append(raw)
        values = {f: cells[idx] for f, idx in resolution.field_to_index.items()}
        values.update(resolution.constants)
        ctypes = {f: types[idx] for f, idx in resolution.field_to_index.items()}
        rows_in.append(RowInput(n, line, values, ctypes, pre))

    # 4. day/month order decisions (column level) ----------------------------
    usable = [r for r in rows_in if r.source_row not in structural]
    date_orders: dict[str, str | None] = {}
    clarifications: list[Clarification] = []
    for f in SCHEMAS[source_type]:
        if f.kind not in ("timestamp", "date") or f.name not in resolution.field_to_index:
            continue
        configured = options.date_orders.get(f.name, profile.date_order)
        decision = resolve_date_order((r.values.get(f.name, "") for r in usable), configured, field_name=f.name)
        if decision.clarification:
            clarifications.append(decision.clarification)
            continue
        date_orders[f.name] = decision.order
        if decision.order:
            rec.date_order_decisions[f.name] = f"{decision.order} ({decision.source}: {decision.evidence})"
            if decision.source == "inferred":
                file_warnings.append(Issue("W_DATE_ORDER_INFERRED", f"{f.name}: {decision.order}, {decision.evidence}"))
    if clarifications:
        return finish(IngestionStatus.NEEDS_CLARIFICATION, clarifications=clarifications)

    # 5. row validation -------------------------------------------------------
    business_tz = rules["general"]["business_timezone"]
    ctx = ValidationContext(profile=profile, providers=providers,
                            method_aliases=rules.get("payment_methods", {}).get("aliases", {}),
                            business_tz=business_tz, date_orders=date_orders, period=options.period)
    outcomes: list[RowOutcome] = []
    for r in rows_in:
        if r.source_row in structural:
            outcomes.append(RowOutcome({}, structural[r.source_row] + r.pre_issues))
        else:
            outcomes.append(validate_row(source_type, r, ctx))

    # 6. cross-row checks on accepted rows -----------------------------------
    by_row = {r.source_row: o for r, o in zip(rows_in, outcomes)}
    accepted_rows = [r for r, o in zip(rows_in, outcomes) if not o.rejected]
    raw_key = {r.source_row: tuple(v.strip() for v in r.values.values()) for r in rows_in}
    cross: list[Issue] = []
    if source_type == "bank":
        bal_issues, rec.balance_order = check_balance_continuity([
            (r.source_row, by_row[r.source_row].record["account_masked"],
             by_row[r.source_row].record["credit_amount_kobo"], by_row[r.source_row].record["debit_amount_kobo"],
             by_row[r.source_row].record["balance_kobo"]) for r in accepted_rows])
        cross += bal_issues
        if rec.balance_order == "descending":
            file_warnings.append(Issue("W_BALANCE_ORDER_DESCENDING", "Running balances fit newest-first order"))
        cross += bank_reference_reuse([(r.source_row, by_row[r.source_row].record["account_masked"],
                                        by_row[r.source_row].record["bank_ref_norm"], raw_key[r.source_row])
                                       for r in accepted_rows])
    cross += flag_duplicates(source_type, [DedupInput(r.source_row, raw_key[r.source_row],
                                                      by_row[r.source_row].record) for r in accepted_rows])
    for iss in cross:
        by_row[iss.source_row].issues.append(iss)  # type: ignore[index]

    # 7. assemble outputs + accounting ---------------------------------------
    return finish(IngestionStatus.COMPLETED, **_assemble(source_type, rec, sha, rows_in, outcomes, raw_records,
                                                         raw_names, file_warnings))


def _unique_names(header: list[str]) -> list[str]:
    names: list[str] = []
    counts: Counter[str] = Counter()
    for i, h in enumerate(header):
        base = h.strip() or f"column_{i + 1}"
        counts[base] += 1
        names.append(base if counts[base] == 1 else f"{base} ({counts[base]})")
    return names


def _assemble(source_type: str, rec: IngestionRecord, sha: str, rows_in: list[RowInput], outcomes: list[RowOutcome],
              raw_records: list[dict[str, Any]], raw_names: list[str], file_warnings: list[Issue]) -> dict[str, Any]:
    cols = all_record_columns(source_type)
    line_of = {r.source_row: r.source_line for r in rows_in}
    records, issue_rows, rejected = [], [], []
    tz_sources: dict[str, Counter[str]] = {}
    for r, o, raw in zip(rows_in, outcomes, raw_records):
        sev = {i.severity for i in o.issues}
        rejected_row = Severity.ERROR in sev
        dup = next((i for i in o.issues if i.severity is Severity.DUPLICATE), None)
        row = {"record_uid": f"{source_type}:{sha[:12]}:{r.source_row}", "source_row": r.source_row,
               "source_line": r.source_line, **{c: o.record.get(c) for c in cols},
               "row_status": "INVALID" if rejected_row else ("VALID_WITH_WARNINGS" if Severity.WARNING in sev else "VALID"),
               "duplicate_status": "NOT_EVALUATED" if rejected_row else ("SUSPECTED" if dup else "NONE"),
               "duplicate_of_row": dup.related_row if dup else None,
               "issue_codes": ";".join(sorted({i.code for i in o.issues}))}
        records.append(row)
        for col in cols:
            if col.endswith("_tz_source") and row.get(col):
                tz_sources.setdefault(col[: -len("_tz_source")], Counter())[row[col]] += 1
        for i in o.issues:
            issue_rows.append({"source_row": i.source_row, "source_line": line_of.get(i.source_row or -1),
                               "field": i.field, "code": i.code, "severity": i.severity.value, "message": i.message,
                               "raw_value": i.raw_value, "related_row": i.related_row})
        if rejected_row:
            errs = [i for i in o.issues if i.severity is Severity.ERROR]
            rejected.append({"record_uid": row["record_uid"], "source_row": r.source_row, "source_line": r.source_line,
                             "error_codes": ";".join(sorted({i.code for i in errs})),
                             "error_messages": " | ".join(i.message for i in errs),
                             **{k: v for k, v in raw.items() if k not in ("source_row", "source_line")}})

    records_df = pd.DataFrame(records, columns=["record_uid", "source_row", "source_line", *cols, "row_status",
                                                 "duplicate_status", "duplicate_of_row", "issue_codes"])
    for c in records_df.columns:
        if c.endswith("_kobo") or c == "duplicate_of_row":
            records_df[c] = records_df[c].astype("Int64")
        elif c.endswith("_utc"):
            records_df[c] = pd.to_datetime(records_df[c], utc=True)
    raw_df = pd.DataFrame(raw_records)
    issues_df = pd.DataFrame(issue_rows, columns=ISSUE_COLUMNS)
    issues_df["related_row"] = issues_df["related_row"].astype("Int64")
    rejected_df = pd.DataFrame(rejected, columns=["record_uid", "source_row", "source_line", "error_codes",
                                                  "error_messages", *raw_names,
                                                  *(["_extra_fields"] if "_extra_fields" in raw_df else [])])

    status = records_df["row_status"]
    dup = records_df["duplicate_status"] == "SUSPECTED"
    warn = status == "VALID_WITH_WARNINGS"
    accepted = status != "INVALID"
    rec.rows_read = len(records_df)
    rec.rows_rejected = int((~accepted).sum())
    rec.rows_accepted = int(accepted.sum())
    rec.rows_with_warnings = int((accepted & warn).sum())
    rec.duplicate_candidates = int((accepted & dup).sum())
    rec.rows_flagged = int((accepted & (warn | dup)).sum())
    rec.rows_accepted_clean = rec.rows_accepted - rec.rows_flagged
    rec.issue_counts = dict(sorted(Counter(issues_df["code"]).items()))
    rej_codes: Counter[str] = Counter()
    for codes in rejected_df["error_codes"]:
        rej_codes.update(codes.split(";"))
    rec.rejected_rows_by_code = dict(sorted(rej_codes.items()))
    rec.timezone_sources = {k: dict(sorted(v.items())) for k, v in sorted(tz_sources.items())}
    rec.file_warnings = [{"code": w.code, "message": w.message} for w in file_warnings]
    return {"records": records_df, "raw_rows": raw_df, "issues": issues_df, "rejected": rejected_df}
