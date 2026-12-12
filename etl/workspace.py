"""Workspace lifecycle: create, open, list, delete, purge (Phase 3).

A reconciliation WORKSPACE is an isolated container for one merchant's
reconciliation job: its own directory and its own DuckDB file.

    <root>/ws_<32 hex>/workspace.duckdb   (+ workspace.duckdb.wal while open)

Lifecycle (docs/02 §Workspaces):

    create() ──► OPEN ──close()──► CLOSED ──open(id)──► OPEN ...
                                     │
                       delete(id) or purge_expired(ttl)
                                     ▼
                                  DELETED (directory removed, verified gone)

Isolation in this prototype comes from:
  * a non-guessable id: ``secrets.token_hex(16)`` = 128 random bits;
  * strict id validation (``^ws_[0-9a-f]{32}$``), so an id can never be a path
    such as ``../other`` (no path traversal);
  * one file per workspace; the id stored INSIDE the file must match its folder;
  * every connection has external file access disabled and locked, so SQL in
    one workspace cannot ATTACH or read another workspace's file.
This is NOT production multi-tenant security: anyone with file-system access
to ``root`` can read every workspace, files are not encrypted, and there is no
authentication. See docs/09.

Concurrency (verified against DuckDB 2.0.1, docs/02): one process at a time may
hold a workspace file read-write; another process cannot even open it read-only
meanwhile. Within one process this manager hands out at most ONE ``Workspace``
handle per id; threads share it (it serialises operations with a lock).
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb

from etl.database import StorageError, Workspace, open_connection, workspace_ref
from utils.config import PROJECT_ROOT
from utils.logging_setup import get_logger

log = get_logger("etl.workspace")

WORKSPACE_ID_RE = re.compile(r"ws_[0-9a-f]{32}")
DB_FILE_NAME = "workspace.duckdb"
DEFAULT_TTL_HOURS = 24


class WorkspaceError(Exception):
    pass


class InvalidWorkspaceId(WorkspaceError, ValueError):
    pass


class WorkspaceNotFound(WorkspaceError):
    pass


class WorkspaceInUse(WorkspaceError):
    """Open in this process (already handed out) or locked by another process."""


class WorkspaceCorrupt(WorkspaceError):
    pass


def new_workspace_id() -> str:
    return "ws_" + secrets.token_hex(16)


def validate_workspace_id(workspace_id: str) -> str:
    if not isinstance(workspace_id, str) or not WORKSPACE_ID_RE.fullmatch(workspace_id):
        raise InvalidWorkspaceId("workspace id must look like ws_ followed by 32 lowercase hex characters")
    return workspace_id


def default_root() -> Path:
    env = os.environ.get("NAIRAFLOW_WORKSPACE_DIR")
    return Path(env) if env else PROJECT_ROOT / "data" / "workspaces"


def default_ttl() -> timedelta:
    return timedelta(hours=float(os.environ.get("NAIRAFLOW_WORKSPACE_TTL_HOURS", DEFAULT_TTL_HOURS)))


def _is_lock_error(exc: duckdb.Error) -> bool:
    text = str(exc).lower()
    return "lock" in text or "being used by another process" in text


@dataclass
class PurgeReport:
    deleted: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    in_use: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


class WorkspaceManager:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._open: dict[str, Workspace] = {}
        self._lock = threading.Lock()

    # ---- paths -----------------------------------------------------------------
    def _dir(self, workspace_id: str) -> Path:
        return self.root / validate_workspace_id(workspace_id)

    def db_path(self, workspace_id: str) -> Path:
        return self._dir(workspace_id) / DB_FILE_NAME

    # ---- lifecycle -------------------------------------------------------------
    def create(self) -> Workspace:
        workspace_id = new_workspace_id()
        directory = self._dir(workspace_id)
        directory.mkdir(parents=False, exist_ok=False)  # a collision of 128-bit ids would fail loudly
        try:
            con = open_connection(directory / DB_FILE_NAME, workspace_id, create=True)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)  # never leave a half-created workspace
            raise
        log.info("workspace created", extra={"ctx": {"workspace": workspace_ref(workspace_id)}})
        return self._register(Workspace(workspace_id, directory / DB_FILE_NAME, con, on_close=self._closed))

    def open(self, workspace_id: str) -> Workspace:
        path = self.db_path(workspace_id)
        with self._lock:
            if workspace_id in self._open:
                raise WorkspaceInUse("workspace is already open in this process; reuse that handle")
        if not path.is_file():
            raise WorkspaceNotFound("no such workspace")
        try:
            con = open_connection(path, workspace_id, create=False)
        except duckdb.IOException as exc:
            if _is_lock_error(exc):
                raise WorkspaceInUse("workspace is open in another process") from exc
            raise WorkspaceCorrupt("workspace file cannot be opened") from exc
        except (StorageError, duckdb.Error) as exc:
            raise WorkspaceCorrupt(str(exc) if isinstance(exc, StorageError) else "invalid workspace file") from exc
        log.info("workspace opened", extra={"ctx": {"workspace": workspace_ref(workspace_id)}})
        return self._register(Workspace(workspace_id, path, con, on_close=self._closed))

    def _register(self, ws: Workspace) -> Workspace:
        with self._lock:
            self._open[ws.workspace_id] = ws
        return ws

    def _closed(self, workspace_id: str) -> None:
        with self._lock:
            self._open.pop(workspace_id, None)

    def is_open(self, workspace_id: str) -> bool:
        with self._lock:
            return workspace_id in self._open

    def list_ids(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and WORKSPACE_ID_RE.fullmatch(p.name))

    def close_all(self) -> None:
        with self._lock:
            handles = list(self._open.values())
        for ws in handles:
            ws.close()

    def delete(self, workspace_id: str) -> None:
        """Remove a closed workspace's directory and verify it is gone.

        Refuses if the workspace is open here or locked by another process. On
        Linux/macOS an open file CAN be unlinked, so we probe the DuckDB lock
        first instead of relying on the operating system to refuse.
        """
        directory = self._dir(workspace_id)
        if self.is_open(workspace_id):
            raise WorkspaceInUse("close the workspace before deleting it")
        if not directory.is_dir():
            raise WorkspaceNotFound("no such workspace")
        db = directory / DB_FILE_NAME
        if db.exists():
            try:
                duckdb.connect(str(db), read_only=True).close()
            except duckdb.IOException as exc:
                if _is_lock_error(exc):
                    raise WorkspaceInUse("workspace is open in another process") from exc
                # unreadable/corrupt file: still deletable
        shutil.rmtree(directory)
        if directory.exists():
            raise WorkspaceError("workspace directory still exists after deletion")
        log.info("workspace deleted", extra={"ctx": {"workspace": workspace_ref(workspace_id)}})

    def last_activity(self, workspace_id: str) -> datetime:
        """Latest open or ingestion finish recorded in the workspace (UTC)."""
        if self.is_open(workspace_id):
            raise WorkspaceInUse("workspace is open in this process")
        path = self.db_path(workspace_id)
        try:
            con = duckdb.connect(str(path), read_only=True)
        except duckdb.IOException as exc:
            if _is_lock_error(exc):
                raise WorkspaceInUse("workspace is open in another process") from exc
            raise WorkspaceCorrupt("workspace file cannot be opened") from exc
        try:
            value = con.execute("SELECT greatest((SELECT max(opened_at) FROM workspace_sessions),"
                                " (SELECT max(finished_at) FROM ingestion_outcomes))").fetchall()[0][0]
        finally:
            con.close()
        if value is None:
            raise WorkspaceCorrupt("workspace has no recorded activity")
        return value.astimezone(timezone.utc)

    def purge_expired(self, ttl: timedelta | None = None, now: datetime | None = None) -> PurgeReport:
        """Delete closed workspaces idle for longer than ``ttl``. Open/locked ones are skipped."""
        ttl = ttl if ttl is not None else default_ttl()
        now = now or datetime.now(timezone.utc)
        report = PurgeReport()
        for workspace_id in self.list_ids():
            try:
                idle = now - self.last_activity(workspace_id)
                if idle <= ttl:
                    report.kept.append(workspace_id)
                    continue
                self.delete(workspace_id)
                report.deleted.append(workspace_id)
            except WorkspaceInUse:
                report.in_use.append(workspace_id)
            except (WorkspaceError, OSError, duckdb.Error):
                report.failed.append(workspace_id)
        log.info("workspace purge", extra={"ctx": {"deleted": len(report.deleted), "kept": len(report.kept),
                                                   "in_use": len(report.in_use), "failed": len(report.failed)}})
        return report
