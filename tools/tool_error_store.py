import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from tools.save_memory import DATABASE_PATH, get_connection


class ToolErrorStoreError(RuntimeError):
    """Raised when an error record cannot be saved to SQLite."""


def _error_fingerprint(
    *,
    model_name: str,
    interaction_mode: str,
    failure_stage: str,
    tool_name: str | None,
    error_type: str,
    error_message: str,
) -> str:
    identity = json.dumps(
        [
            model_name,
            interaction_mode,
            failure_stage,
            tool_name,
            error_type,
            re.sub(r"\s+", " ", error_message).strip(),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _migrate_error_table(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(tool_call_errors)")
    }
    if "fingerprint" not in columns:
        connection.execute("ALTER TABLE tool_call_errors ADD COLUMN fingerprint TEXT")
    if "occurrence_count" not in columns:
        connection.execute(
            "ALTER TABLE tool_call_errors "
            "ADD COLUMN occurrence_count INTEGER NOT NULL DEFAULT 1"
        )
    if "last_seen_at" not in columns:
        connection.execute("ALTER TABLE tool_call_errors ADD COLUMN last_seen_at TEXT")

    connection.execute(
        "UPDATE tool_call_errors SET last_seen_at = created_at "
        "WHERE last_seen_at IS NULL"
    )
    rows = connection.execute(
        """
        SELECT id, model_name, interaction_mode, failure_stage, tool_name,
               error_type, error_message
        FROM tool_call_errors
        WHERE fingerprint IS NULL
        """
    ).fetchall()
    for row in rows:
        fingerprint = _error_fingerprint(
            model_name=row["model_name"],
            interaction_mode=row["interaction_mode"],
            failure_stage=row["failure_stage"],
            tool_name=row["tool_name"],
            error_type=row["error_type"],
            error_message=row["error_message"],
        )
        connection.execute(
            "UPDATE tool_call_errors SET fingerprint = ? WHERE id = ?",
            (fingerprint, row["id"]),
        )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_tool_call_errors_fingerprint "
        "ON tool_call_errors(fingerprint)"
    )


def record_tool_error(
    *,
    session_id: int | None,
    model_name: str,
    interaction_mode: str,
    failure_stage: str,
    request_text: str,
    error: Exception,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    tool_arguments: Any = None,
    stack_trace: str | None = None,
    db_path: str | Path = DATABASE_PATH,
) -> tuple[int, bool, int]:
    try:
        connection = get_connection(db_path)
    except (OSError, sqlite3.Error) as database_error:
        raise ToolErrorStoreError(
            f"Could not open the SQLite error database: {database_error}"
        ) from database_error

    try:
        connection.execute("BEGIN IMMEDIATE")
        _migrate_error_table(connection)
        error_type = type(error).__name__
        error_message = str(error)
        fingerprint = _error_fingerprint(
            model_name=model_name,
            interaction_mode=interaction_mode,
            failure_stage=failure_stage,
            tool_name=tool_name,
            error_type=error_type,
            error_message=error_message,
        )
        existing = connection.execute(
            """
            SELECT id, occurrence_count
            FROM tool_call_errors
            WHERE fingerprint = ?
            ORDER BY id
            LIMIT 1
            """,
            (fingerprint,),
        ).fetchone()
        if existing is not None:
            occurrence_count = int(existing["occurrence_count"]) + 1
            connection.execute(
                """
                UPDATE tool_call_errors
                SET occurrence_count = ?, last_seen_at = datetime('now')
                WHERE id = ?
                """,
                (occurrence_count, existing["id"]),
            )
            connection.commit()
            return int(existing["id"]), False, occurrence_count

        cursor = connection.execute(
            """
            INSERT INTO tool_call_errors (
                session_id, model_name, interaction_mode, failure_stage,
                request_text, tool_name, tool_call_id, tool_arguments,
                error_type, error_message, stack_trace, fingerprint,
                occurrence_count, last_seen_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, datetime('now'))
            """,
            (
                session_id,
                model_name,
                interaction_mode,
                failure_stage,
                request_text,
                tool_name,
                tool_call_id,
                json.dumps(tool_arguments, ensure_ascii=False, default=str)
                if tool_arguments is not None
                else None,
                error_type,
                error_message,
                stack_trace,
                fingerprint,
            ),
        )
        connection.commit()
        return int(cursor.lastrowid), True, 1
    except (sqlite3.Error, TypeError, ValueError) as database_error:
        connection.rollback()
        raise ToolErrorStoreError(
            f"Could not save error to SQLite: {database_error}"
        ) from database_error
    finally:
        connection.close()
