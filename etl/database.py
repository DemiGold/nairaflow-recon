"""Analytical storage: one DuckDB file per reconciliation workspace (Phase 3).

A ``Workspace`` wraps ONE hardened DuckDB connection to ONE file. It is created
and opened only by ``etl.workspace.WorkspaceManager`` (lifecycle, ids, deletion).

How a file is stored safely (``Workspace.ingest``):

    1. Commit an ``ingestion_attempts`` row FIRST (small transaction). If the
       process dies later, this row remains with no outcome -> status INCOMPLETE.
    2. Run the Phase 2 pipeline (pure Python, writes nothing). Its idempotency
       registry is backed by ``completed_ingestions`` -> survives restarts.
    3. ONE transaction: outcome + completed_ingestions + every source row + typed
       accepted rows + issues + duplicate candidates. COMMIT makes all of it
       visible at once; any error -> ROLLBACK leaves nothing behind, then a
       FAILED outcome is recorded in its own transaction.

Append-only: this API has no update or delete operations for financial data,
there is no INSERT OR REPLACE, and primary keys reject re-inserts. DuckDB 2.0.1
has no triggers, so raw SQL on the file could still modify rows; ``verify_integrity``
recomputes content fingerprints and counts to DETECT such tampering (docs/02).

Connection hardening (applied on open, verified by tests):
    SET TimeZone='UTC'              TIMESTAMPTZ values come back in UTC
    SET enable_external_access=false   no ATTACH of other files, no read_csv/COPY TO
    SET lock_configuration=true     the above cannot be switched back on
DuckDB's TimeZone is per connection (a cursor reverts to the machine zone), so
this class uses a single connection guarded by a lock and also normalises every
timestamp it returns to UTC in Python.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import duckdb
import numpy as np
import pandas as pd

from etl.ingest import safe_file_name, sha256_bytes
from etl.issues import CATALOGUE, Severity
from etl.pipeline import (
    PIPELINE_VERSION, IngestionRegistry, IngestionResult, IngestionStatus, IngestOptions, ingest_file,
)
from etl.profiles import MappingProfile, load_profile_by_name
from etl.schemas import SOURCE_TYPES
from etl.storage_schema import (
    DUPLICATE_CANDIDATES, INGESTION_ISSUES, MIGRATIONS, SCHEMA_VERSION, SOURCE_ROWS, STORAGE_ONLY_COLUMNS,
    TYPED_TABLES, Table,
)
from utils.config import ProviderConfig
from utils.logging_setup import get_logger

log = get_logger("etl.database")

# Business fields that define "the same record" for cross-file exact duplicates
# and for tamper detection. Canonical (normalised) values, not raw text, so the
# same payment exported as "₦5,000" in one file and "5000.00" in another matches.
FINGERPRINT_FIELDS: dict[str, tuple[str, ...]] = {
    "sales": ("sale_id_norm", "transaction_timestamp_utc", "branch_name", "cashier_id", "payment_method",
              "expected_amount_kobo", "reference_note", "payment_reference_norm", "terminal_id_norm"),
    "pos": ("payment_provider", "transaction_id_norm", "terminal_id_norm", "rrn_norm", "transaction_time_utc",
            "settlement_time_utc", "gross_amount_kobo", "fee_deducted_kobo", "net_settled_kobo", "status"),
    "bank": ("account_masked", "bank_name", "bank_ref_norm", "value_date", "narration", "credit_amount_kobo",
             "debit_amount_kobo", "balance_kobo"),
}

# Phase 2 only ACCEPTS these kinds of rows; storage records them explicitly.
PHASE2_TYPE_DEFAULTS: dict[str, dict[str, str]] = {
    "sales": {"transaction_type": "SALE", "amount_direction": "IN"},
    "pos": {"transaction_type": "PAYMENT", "amount_direction": "IN"},
    "bank": {"line_type": "UNCLASSIFIED"},
}


class StorageError(Exception):
    """Base class for storage-layer failures."""


class IngestionFailed(StorageError):
    """Persisting (or running) an ingestion failed; nothing was stored, a FAILED outcome was recorded."""

    def __init__(self, attempt_id: int, error_class: str) -> None:
        super().__init__(f"Ingestion attempt {attempt_id} failed ({error_class}); no rows were stored")
        self.attempt_id = attempt_id
        self.error_class = error_class


class WorkspaceClosed(StorageError):
    pass


@dataclass
class StoredIngestion:
    """What happened to one ingestion attempt in this workspace."""

    attempt_id: int
    status: str  # an OUTCOME_STATUSES value
    source_file_id: str
    result: IngestionResult
    duplicates_cross_file: int = 0


@dataclass
class IntegrityReport:
    problems: list[str] = field(default_factory=list)
    incomplete_attempts: list[int] = field(default_factory=list)  # crashed before recording an outcome
    rows_checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems


def workspace_ref(workspace_id: str) -> str:
    """Short, non-reversible label for logs (the full id acts like a bearer secret)."""
    return hashlib.sha256(workspace_id.encode()).hexdigest()[:10]


# --------------------------------------------------------------------------- fingerprints
def _canon(v: Any) -> Any:
    """One canonical JSON-able form per value, identical before insert and after read-back."""
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, pd.Timestamp):
        v = v.to_pydatetime()
    if isinstance(v, datetime):
        if v.tzinfo is None:
            raise ValueError("naive datetime in a fingerprinted field")
        return v.astimezone(timezone.utc).isoformat(timespec="microseconds")
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, (bool, np.bool_)):
        raise TypeError("booleans are not used in fingerprinted fields")
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, str):
        return v
    raise TypeError(f"cannot fingerprint {type(v).__name__}")


def content_fingerprint(source_type: str, record: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical business values of one record (64 hex chars)."""
    payload = json.dumps([source_type, [_canon(record.get(f)) for f in FINGERPRINT_FIELDS[source_type]]],
                         separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- connection setup
def open_connection(path: Path, workspace_id: str, *, create: bool) -> duckdb.DuckDBPyConnection:
    """Open + migrate + harden one workspace database. Raises on any inconsistency."""
    con = duckdb.connect(str(path))
    try:
        con.execute("SET TimeZone='UTC'").fetchall()
        _migrate(con, workspace_id, create=create)
        con.execute("SET enable_external_access=false").fetchall()
        con.execute("SET lock_configuration=true").fetchall()
        stored = con.execute("SELECT workspace_id FROM workspace_info").fetchall()
        if stored != [(workspace_id,)]:
            raise StorageError("workspace id stored in the database does not match its directory")
        con.execute("INSERT INTO workspace_sessions (opened_at) VALUES (?)", [_now()]).fetchall()
    except BaseException:
        con.close()
        raise
    return con


def _migrate(con: duckdb.DuckDBPyConnection, workspace_id: str, *, create: bool) -> None:
    has_table = con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'schema_migrations'"
                            ).fetchall()[0][0]
    if not has_table:
        if not create:
            raise StorageError("database has no NairaFlow schema (not a workspace, or creation was interrupted)")
        con.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, description VARCHAR NOT NULL,"
                    " applied_at TIMESTAMPTZ NOT NULL)").fetchall()
    current = con.execute("SELECT COALESCE(max(version), 0) FROM schema_migrations").fetchall()[0][0]
    if current > SCHEMA_VERSION:
        raise StorageError(f"workspace schema v{current} is newer than this code (v{SCHEMA_VERSION})")
    for version in range(current + 1, SCHEMA_VERSION + 1):
        description, statements = MIGRATIONS[version]
        con.execute("BEGIN TRANSACTION").fetchall()
        try:
            for stmt in statements:
                con.execute(stmt).fetchall()
            if version == 1:
                con.execute("INSERT INTO workspace_info VALUES (?, ?, ?)", [workspace_id, _now(), SCHEMA_VERSION]
                            ).fetchall()
            con.execute("INSERT INTO schema_migrations VALUES (?, ?, ?)", [version, description, _now()]).fetchall()
            con.execute("COMMIT").fetchall()
        except BaseException:
            con.execute("ROLLBACK").fetchall()
            raise


def _now() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- workspace
class _PersistentRegistry(IngestionRegistry):
    """Idempotency registry backed by ``completed_ingestions`` (survives restarts)."""

    def __init__(self, ws: "Workspace") -> None:
        super().__init__()
        self._ws = ws

    def seen(self, source_type: str, sha: str) -> str | None:
        attempt = self._ws._completed_attempt(f"{source_type}:{sha}")
        return f"attempt {attempt}" if attempt is not None else None

    def remember(self, source_type: str, sha: str, run_id: str) -> None:
        """No-op: completion is recorded inside the persistence transaction."""


class Workspace:
    """One isolated reconciliation workspace. Obtain via ``WorkspaceManager``."""

    def __init__(self, workspace_id: str, path: Path, con: duckdb.DuckDBPyConnection,
                 on_close: Callable[[str], None] | None = None) -> None:
        self.workspace_id = workspace_id
        self.path = path
        self._con: duckdb.DuckDBPyConnection | None = con
        self._lock = threading.RLock()
        self._on_close = on_close

    # ---- lifecycle -------------------------------------------------------------
    @property
    def ref(self) -> str:
        return workspace_ref(self.workspace_id)

    @property
    def is_open(self) -> bool:
        return self._con is not None

    def close(self) -> None:
        with self._lock:
            if self._con is None:
                return
            self._con.close()
            self._con = None
        log.info("workspace closed", extra={"ctx": {"workspace": self.ref}})
        if self._on_close:
            self._on_close(self.workspace_id)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _db(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            raise WorkspaceClosed("workspace is closed")
        return self._con

    def _q(self, sql: str, params: list[Any] | None = None) -> list[tuple]:
        return self._db().execute(sql, params or []).fetchall()

    def _df(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        return self._db().execute(sql, params or []).df()

    # ---- ingestion -------------------------------------------------------------
    def ingest_path(self, path: Path, source_type: str, profile: MappingProfile | str, **kw: Any) -> StoredIngestion:
        p = Path(path)
        return self.ingest(p.read_bytes(), p.name, source_type, profile, **kw)

    def ingest(self, data: bytes, file_name: str, source_type: str, profile: MappingProfile | str, *,
               options: IngestOptions | None = None, providers: dict[str, ProviderConfig] | None = None,
               rules: dict[str, Any] | None = None) -> StoredIngestion:
        """Ingest one file and persist the full outcome. Bad data never raises; storage failures do."""
        if source_type not in SOURCE_TYPES:
            raise ValueError(f"unknown source type {source_type!r}")
        prof = profile if isinstance(profile, MappingProfile) else load_profile_by_name(profile)
        sha = sha256_bytes(data)
        sfid = f"{source_type}:{sha}"
        with self._lock:
            attempt_id = self._start_attempt(sfid, source_type, sha, len(data), safe_file_name(file_name), prof.name)
            try:
                result = ingest_file(data, file_name, source_type, prof, providers=providers, rules=rules,
                                     options=options, registry=_PersistentRegistry(self))
            except Exception as exc:  # a pipeline bug, never bad user data
                self._record_failure(attempt_id, exc)
                raise IngestionFailed(attempt_id, type(exc).__name__) from exc
            try:
                cross = self._persist(attempt_id, sfid, source_type, sha, result)
                status = result.status.value
            except Exception as exc:
                self._rollback_quietly()
                if result.status is IngestionStatus.COMPLETED and self._completed_attempt(sfid) is not None:
                    # Another writer completed the same file between our check and our commit.
                    self._record_outcome_only(attempt_id, "ALREADY_INGESTED", result)
                    cross, status = 0, "ALREADY_INGESTED"
                else:
                    self._record_failure(attempt_id, exc)
                    raise IngestionFailed(attempt_id, type(exc).__name__) from exc
        log.info("ingestion stored", extra={"ctx": {
            "workspace": self.ref, "attempt_id": attempt_id, "status": status, "source_type": source_type,
            "rows_read": result.record.rows_read, "rows_accepted": result.record.rows_accepted,
            "rows_rejected": result.record.rows_rejected, "duplicates_cross_file": cross}})
        return StoredIngestion(attempt_id, status, sfid, result, cross)

    def _start_attempt(self, sfid: str, source_type: str, sha: str, size: int, file_name: str,
                       profile_name: str) -> int:
        con = self._db()
        con.execute("BEGIN TRANSACTION").fetchall()
        try:
            con.execute("INSERT INTO source_files VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                        [sfid, source_type, sha, size, file_name, _now()]).fetchall()
            attempt_id = con.execute(
                "INSERT INTO ingestion_attempts (source_file_id, file_name, profile_name, pipeline_version,"
                " schema_version, started_at) VALUES (?, ?, ?, ?, ?, ?) RETURNING attempt_id",
                [sfid, file_name, profile_name, PIPELINE_VERSION, SCHEMA_VERSION, _now()]).fetchall()[0][0]
            con.execute("COMMIT").fetchall()
        except BaseException:
            self._rollback_quietly()
            raise
        return int(attempt_id)

    def _completed_attempt(self, sfid: str) -> int | None:
        rows = self._q("SELECT attempt_id FROM completed_ingestions WHERE source_file_id = ?", [sfid])
        return int(rows[0][0]) if rows else None

    def _rollback_quietly(self) -> None:
        try:
            self._db().execute("ROLLBACK").fetchall()
        except duckdb.Error:
            pass  # no active transaction (e.g. a failed COMMIT already ended it)

    def _record_failure(self, attempt_id: int, exc: BaseException) -> None:
        log.error("ingestion failed", extra={"ctx": {"workspace": self.ref, "attempt_id": attempt_id,
                                                     "error_class": type(exc).__name__}})
        con = self._db()
        con.execute("BEGIN TRANSACTION").fetchall()
        try:
            self._insert_outcome(attempt_id, "FAILED", None, error_class=type(exc).__name__)
            con.execute("COMMIT").fetchall()
        except BaseException:
            self._rollback_quietly()
            raise

    def _record_outcome_only(self, attempt_id: int, status: str, result: IngestionResult) -> None:
        con = self._db()
        con.execute("BEGIN TRANSACTION").fetchall()
        try:
            self._insert_outcome(attempt_id, status, result, counts=False)
            con.execute("COMMIT").fetchall()
        except BaseException:
            self._rollback_quietly()
            raise

    def _insert_outcome(self, attempt_id: int, status: str, result: IngestionResult | None, *,
                        cross: int = 0, within: int = 0, error_class: str | None = None, counts: bool = True) -> None:
        rec = result.record if result is not None else None
        n = (lambda name: int(getattr(rec, name))) if (rec is not None and counts) else (lambda name: 0)
        self._q(
            "INSERT INTO ingestion_outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [attempt_id, status, _now(), rec.run_id if rec else None,
             n("rows_read"), n("rows_accepted"), n("rows_rejected"), n("rows_accepted_clean"), n("rows_flagged"),
             n("rows_with_warnings"), within if counts else 0, cross,
             json.dumps(rec.to_dict(), default=str, sort_keys=True, ensure_ascii=False) if rec else None,
             json.dumps([asdict(c) for c in result.clarifications], default=str, ensure_ascii=False)
             if result is not None and result.clarifications else None,
             error_class])

    def _persist(self, attempt_id: int, sfid: str, source_type: str, sha: str, result: IngestionResult) -> int:
        """Store the whole outcome atomically. Returns the number of cross-file duplicate rows."""
        con = self._db()
        con.execute("BEGIN TRANSACTION").fetchall()
        if result.status is not IngestionStatus.COMPLETED:
            self._insert_outcome(attempt_id, result.status.value, result)
            con.execute("COMMIT").fetchall()
            return 0
        source_rows = self._build_source_rows(source_type, sfid, attempt_id, result)
        typed = self._build_typed(source_type, sfid, result)
        within = self._within_file_candidates(source_type, sha, attempt_id, result)
        cross = self._cross_file_candidates(source_type, attempt_id, typed)
        self._insert_outcome(attempt_id, "COMPLETED", result, cross=cross["record_uid"].nunique(),
                             within=len(within))
        self._q("INSERT INTO completed_ingestions VALUES (?, ?, ?)", [sfid, attempt_id, _now()])
        self._insert_source_rows(source_rows)
        self._insert_typed(source_type, typed)
        self._insert_issues(source_type, sha, attempt_id, result)
        candidates = pd.concat([within, cross], ignore_index=True) if len(cross) else within
        self._bulk_insert(DUPLICATE_CANDIDATES, candidates)
        con.execute("COMMIT").fetchall()
        return int(cross["record_uid"].nunique())

    # ---- frame builders --------------------------------------------------------
    @staticmethod
    def _build_source_rows(source_type: str, sfid: str, attempt_id: int, result: IngestionResult) -> pd.DataFrame:
        recs = result.records
        raw_by_row: dict[int, str] = {}
        for raw in result.raw_rows.to_dict("records"):
            n = int(raw.pop("source_row"))
            raw.pop("source_line", None)
            clean = {k: v for k, v in raw.items() if not (v is None or (isinstance(v, float) and np.isnan(v)))}
            raw_by_row[n] = json.dumps(clean, ensure_ascii=False)
        return pd.DataFrame({
            "record_uid": recs["record_uid"].astype(str),
            "source_file_id": sfid,
            "attempt_id": pd.array([attempt_id] * len(recs), dtype="Int64"),
            "source_type": source_type,
            "source_row": recs["source_row"].astype("Int64"),
            "source_line": recs["source_line"].astype("Int64"),
            "row_status": recs["row_status"].astype(str),
            "duplicate_status": recs["duplicate_status"].astype(str),
            "issue_codes": recs["issue_codes"].astype(str),
            "raw_json": [raw_by_row[int(n)] for n in recs["source_row"]],
        })

    @staticmethod
    def _build_typed(source_type: str, sfid: str, result: IngestionResult) -> pd.DataFrame:
        table = TYPED_TABLES[source_type]
        acc = result.accepted.reset_index(drop=True)
        out = acc[[c for c in table.column_names if c not in STORAGE_ONLY_COLUMNS]].copy()
        out.insert(0, "record_uid", acc["record_uid"])
        out["source_file_id"] = sfid
        out["row_status"] = acc["row_status"]
        out["duplicate_status"] = acc["duplicate_status"]
        out["content_fingerprint"] = [content_fingerprint(source_type, r) for r in acc.to_dict("records")]
        for col, value in PHASE2_TYPE_DEFAULTS[source_type].items():
            out[col] = value
        out["original_reference"] = None
        out["original_record_uid"] = None
        return out[table.column_names]

    @staticmethod
    def _within_file_candidates(source_type: str, sha: str, attempt_id: int, result: IngestionResult) -> pd.DataFrame:
        iss = result.issues[result.issues["severity"] == Severity.DUPLICATE.value]
        uid = lambda n: f"{source_type}:{sha[:12]}:{int(n)}"  # noqa: E731
        return pd.DataFrame({
            "record_uid": [uid(n) for n in iss["source_row"]],
            "duplicate_of_uid": [uid(n) for n in iss["related_row"]],
            "code": iss["code"].astype(str).tolist(),
            "scope": "WITHIN_FILE",
            "evidence": iss["message"].astype(str).tolist(),
            "detected_by_attempt": pd.array([attempt_id] * len(iss), dtype="Int64"),
        }, columns=DUPLICATE_CANDIDATES.column_names[1:])

    def _cross_file_candidates(self, source_type: str, attempt_id: int, typed: pd.DataFrame) -> pd.DataFrame:
        """Find accepted rows of THIS file that duplicate accepted rows of EARLIER files.

        Rules (strongest first; one candidate per new row, pointing at the earliest match):
          exact     same content_fingerprint                                  D_EXACT_ROW_CROSS_FILE
          pos       same provider + terminal + RRN, or provider + transaction_id,
                    but different content (e.g. APPROVED then SETTLED)         D_STRONG_KEY_CROSS_FILE
          sales     same sale_id, different content                           D_ID_REUSED_CROSS_FILE
          bank      same account + bank_ref + value_date + credit + debit,
                    different content (e.g. narration truncated differently)   D_STRONG_KEY_CROSS_FILE
        Look-alikes (same amount and time, different identifiers) are NOT flagged.
        """
        cols = DUPLICATE_CANDIDATES.column_names[1:]
        if typed.empty:
            return pd.DataFrame(columns=cols)
        table = TYPED_TABLES[source_type].name
        rules: list[tuple[str, str, str]] = [
            ("D_EXACT_ROW_CROSS_FILE", "same canonical content", "n.content_fingerprint = o.content_fingerprint")]
        differ = ""
        if source_type == "pos":
            rules += [
                ("D_STRONG_KEY_CROSS_FILE", "same provider + terminal + RRN",
                 "n.payment_provider = o.payment_provider AND n.terminal_id_norm = o.terminal_id_norm"
                 " AND NULLIF(n.rrn_norm, '') = NULLIF(o.rrn_norm, '')" + differ),
                ("D_STRONG_KEY_CROSS_FILE", "same provider + transaction_id",
                 "n.payment_provider = o.payment_provider"
                 " AND NULLIF(n.transaction_id_norm, '') = NULLIF(o.transaction_id_norm, '')" + differ)]
        elif source_type == "sales":
            rules.append(("D_ID_REUSED_CROSS_FILE", "same sale_id, different content",
                          "n.sale_id_norm = o.sale_id_norm" + differ))
        else:
            rules.append(("D_STRONG_KEY_CROSS_FILE", "same account + bank_ref + value_date + amount",
                          "n.account_masked = o.account_masked AND n.bank_ref_norm = o.bank_ref_norm"
                          " AND n.value_date = o.value_date"
                          " AND n.credit_amount_kobo IS NOT DISTINCT FROM o.credit_amount_kobo"
                          " AND n.debit_amount_kobo IS NOT DISTINCT FROM o.debit_amount_kobo" + differ))
        unions = " UNION ALL ".join(
            f"SELECT n.record_uid, o.record_uid AS duplicate_of_uid, '{code}' AS code, '{evidence}' AS evidence,"
            f" {prio} AS prio, o.attempt_id AS o_attempt, o.source_row AS o_row"
            f" FROM _new_rows n JOIN old o ON {cond}"
            for prio, (code, evidence, cond) in enumerate(rules))
        sql = (f"WITH old AS (SELECT t.*, s.attempt_id, s.source_row FROM {table} t JOIN source_rows s USING (record_uid))"
               f" SELECT record_uid, duplicate_of_uid, code, evidence FROM ({unions})"
               " QUALIFY row_number() OVER (PARTITION BY record_uid ORDER BY prio, o_attempt, o_row) = 1"
               " ORDER BY record_uid")
        con = self._db()
        con.register("_new_rows", typed)
        try:
            found = con.execute(sql).df()
        finally:
            con.unregister("_new_rows")
        found["scope"] = "CROSS_FILE"
        found["detected_by_attempt"] = pd.array([attempt_id] * len(found), dtype="Int64")
        return found[cols]

    # ---- inserts (separate methods so tests can inject failures) -----------------
    def _insert_source_rows(self, df: pd.DataFrame) -> None:
        self._bulk_insert(SOURCE_ROWS, df)

    def _insert_typed(self, source_type: str, df: pd.DataFrame) -> None:
        self._bulk_insert(TYPED_TABLES[source_type], df)

    def _insert_issues(self, source_type: str, sha: str, attempt_id: int, result: IngestionResult) -> None:
        iss = result.issues
        rows = pd.DataFrame({
            "attempt_id": pd.array([attempt_id] * len(iss), dtype="Int64"),
            "record_uid": [f"{source_type}:{sha[:12]}:{int(n)}" for n in iss["source_row"]],
            "source_row": iss["source_row"].astype("Int64"),
            "source_line": iss["source_line"].astype("Int64"),
            "field": iss["field"], "code": iss["code"], "severity": iss["severity"], "message": iss["message"],
            "raw_value": iss["raw_value"], "related_row": iss["related_row"].astype("Int64"),
        })
        file_level = pd.DataFrame([{
            "attempt_id": attempt_id, "record_uid": None, "source_row": None, "source_line": None, "field": None,
            "code": w["code"], "severity": CATALOGUE[w["code"]][0].value, "message": w["message"],
            "raw_value": None, "related_row": None} for w in result.record.file_warnings],
            columns=rows.columns)
        unknown = (set(rows["code"]) | set(file_level["code"])) - set(CATALOGUE)
        if unknown:
            raise StorageError(f"issue codes not in the catalogue: {sorted(unknown)}")
        self._bulk_insert(INGESTION_ISSUES, rows)
        self._bulk_insert(INGESTION_ISSUES, file_level)

    def _bulk_insert(self, table: Table, df: pd.DataFrame) -> None:
        """INSERT ... SELECT from a registered DataFrame, casting every column explicitly."""
        if df.empty:
            return
        cols = [c for c in table.column_names if c in df.columns]
        types = table.types
        select = ", ".join(f"CAST({c} AS {types[c]}) AS {c}" for c in cols)
        con = self._db()
        name = f"_stage_{table.name}"
        con.register(name, df[cols])
        try:
            con.execute(f"INSERT INTO {table.name} ({', '.join(cols)}) SELECT {select} FROM {name}").fetchall()
        finally:
            con.unregister(name)

    # ---- reads -----------------------------------------------------------------
    def records(self, source_type: str) -> pd.DataFrame:
        """Accepted, typed records of one source with lineage, in ingestion order."""
        table = TYPED_TABLES[source_type]
        with self._lock:
            df = self._df(f"SELECT s.attempt_id, s.source_row, s.source_line, t.* FROM {table.name} t"
                          " JOIN source_rows s USING (record_uid) ORDER BY s.attempt_id, s.source_row")
        return _typed(df, table.types)

    def source_rows(self, source_type: str | None = None) -> pd.DataFrame:
        where, params = ("WHERE source_type = ?", [source_type]) if source_type else ("", [])
        with self._lock:
            df = self._df(f"SELECT * FROM source_rows {where} ORDER BY attempt_id, source_row", params)
        return _typed(df, SOURCE_ROWS.types)

    def rejected_rows(self, source_type: str | None = None) -> pd.DataFrame:
        where, params = ("WHERE source_type = ?", [source_type]) if source_type else ("", [])
        with self._lock:
            return self._df(f"SELECT * FROM v_rejected_rows {where} ORDER BY attempt_id, source_row", params)

    def issues(self, attempt_id: int | None = None) -> pd.DataFrame:
        where, params = ("WHERE attempt_id = ?", [attempt_id]) if attempt_id is not None else ("", [])
        with self._lock:
            df = self._df(f"SELECT * FROM ingestion_issues {where} ORDER BY issue_id", params)
        return _typed(df, INGESTION_ISSUES.types)

    def attempts(self) -> pd.DataFrame:
        with self._lock:
            df = self._df("SELECT * FROM v_ingestion_attempts ORDER BY attempt_id")
        for c in ("started_at", "finished_at"):
            df[c] = pd.to_datetime(df[c], utc=True)
        return df

    def duplicate_candidates(self, scope: str | None = None) -> pd.DataFrame:
        where, params = ("WHERE scope = ?", [scope]) if scope else ("", [])
        with self._lock:
            return self._df(f"SELECT * FROM duplicate_candidates {where} ORDER BY candidate_id", params)

    def trace(self, record_uid: str) -> dict[str, Any]:
        """Everything known about one row: file, position, original text, issues, duplicates."""
        with self._lock:
            row = self._q(
                "SELECT s.source_type, s.source_row, s.source_line, s.row_status, s.duplicate_status, s.issue_codes,"
                " s.raw_json, s.attempt_id, f.source_file_id, f.file_sha256, a.file_name"
                " FROM source_rows s JOIN source_files f USING (source_file_id)"
                " JOIN ingestion_attempts a ON a.attempt_id = s.attempt_id WHERE s.record_uid = ?", [record_uid])
            if not row:
                raise KeyError(record_uid)
            keys = ("source_type", "source_row", "source_line", "row_status", "duplicate_status", "issue_codes",
                    "raw_json", "attempt_id", "source_file_id", "file_sha256", "file_name")
            out: dict[str, Any] = dict(zip(keys, row[0]))
            out["raw"] = json.loads(out.pop("raw_json"))
            out["issues"] = [dict(zip(("code", "severity", "field", "message"), r)) for r in self._q(
                "SELECT code, severity, field, message FROM ingestion_issues WHERE record_uid = ? ORDER BY issue_id",
                [record_uid])]
            out["duplicate_of"] = [dict(zip(("duplicate_of_uid", "code", "scope"), r)) for r in self._q(
                "SELECT duplicate_of_uid, code, scope FROM duplicate_candidates WHERE record_uid = ?"
                " ORDER BY candidate_id", [record_uid])]
        return out

    def summary(self) -> dict[str, Any]:
        with self._lock:
            q = lambda sql: self._q(sql)[0][0]  # noqa: E731
            return {
                "files_completed": q("SELECT count(*) FROM completed_ingestions"),
                "attempts": q("SELECT count(*) FROM ingestion_attempts"),
                "source_rows": q("SELECT count(*) FROM source_rows"),
                "rejected_rows": q("SELECT count(*) FROM v_rejected_rows"),
                "sales_records": q("SELECT count(*) FROM sales_records"),
                "pos_records": q("SELECT count(*) FROM pos_records"),
                "bank_lines": q("SELECT count(*) FROM bank_lines"),
                "duplicate_candidates": q("SELECT count(*) FROM duplicate_candidates"),
                "sales_expected_kobo": int(q("SELECT COALESCE(sum(expected_amount_kobo), 0) FROM sales_records")),
                "pos_gross_kobo": int(q("SELECT COALESCE(sum(gross_amount_kobo), 0) FROM pos_records")),
                "bank_credit_kobo": int(q("SELECT COALESCE(sum(credit_amount_kobo), 0) FROM bank_lines")),
                "bank_debit_kobo": int(q("SELECT COALESCE(sum(debit_amount_kobo), 0) FROM bank_lines")),
            }

    def verify_integrity(self) -> IntegrityReport:
        """Recompute what can be recomputed and compare (detects out-of-band modification)."""
        rep = IntegrityReport()
        with self._lock:
            for attempt_id, read, acc, rej, uid_count, typed_count, rej_count in self._q("""
                SELECT o.attempt_id, o.rows_read, o.rows_accepted, o.rows_rejected,
                       (SELECT count(*) FROM source_rows s WHERE s.attempt_id = o.attempt_id),
                       (SELECT count(*) FROM source_rows s WHERE s.attempt_id = o.attempt_id
                            AND s.record_uid IN (SELECT record_uid FROM sales_records UNION ALL
                                                 SELECT record_uid FROM pos_records UNION ALL
                                                 SELECT record_uid FROM bank_lines)),
                       (SELECT count(*) FROM source_rows s WHERE s.attempt_id = o.attempt_id
                            AND s.row_status = 'INVALID')
                FROM ingestion_outcomes o JOIN completed_ingestions c USING (attempt_id) ORDER BY 1"""):
                if (uid_count, typed_count, rej_count) != (read, acc, rej):
                    rep.problems.append(f"attempt {attempt_id}: stored rows {uid_count}/{typed_count}/{rej_count}"
                                        f" != recorded read/accepted/rejected {read}/{acc}/{rej}")
            for source_type, table in TYPED_TABLES.items():
                fields = FINGERPRINT_FIELDS[source_type]
                cur = self._db().execute(f"SELECT record_uid, content_fingerprint, {', '.join(fields)}"
                                         f" FROM {table.name}")
                for row in cur.fetchall():
                    rep.rows_checked += 1
                    if content_fingerprint(source_type, dict(zip(fields, row[2:]))) != row[1]:
                        rep.problems.append(f"{row[0]}: stored values do not match their content fingerprint")
            rep.incomplete_attempts = [int(r[0]) for r in self._q(
                "SELECT attempt_id FROM v_ingestion_attempts WHERE status = 'INCOMPLETE' ORDER BY 1")]
        return rep


def _typed(df: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    """Give read-back frames the same pandas types the pipeline produces."""
    for col in df.columns:
        t = types.get(col)
        if t in ("BIGINT", "INTEGER") or col in ("attempt_id", "source_row", "source_line"):
            df[col] = df[col].astype("Int64")
        elif t == "TIMESTAMPTZ":
            df[col] = pd.to_datetime(df[col], utc=True)
        elif t == "DATE":
            df[col] = [None if pd.isna(v) else pd.Timestamp(v).date() for v in df[col]]
    return df
