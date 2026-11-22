import json
import sqlite3
from pathlib import Path
from typing import Any

from tools.save_memory import DATABASE_PATH, get_connection


class ToolErrorStoreError(RuntimeError):
    """Raised when an error record cannot be saved to SQLite."""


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
) -> int:
    try:
        connection = get_connection(db_path)
    except (OSError, sqlite3.Error) as database_error:
        raise ToolErrorStoreError(
            f"Could not open the SQLite error database: {database_error}"
        ) from database_error

    try:
        cursor = connection.execute(
            """
            INSERT INTO tool_call_errors (
                session_id, model_name, interaction_mode, failure_stage,
                request_text, tool_name, tool_call_id, tool_arguments,
                error_type, error_message, stack_trace
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                type(error).__name__,
                str(error),
                stack_trace,
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)
    except (sqlite3.Error, TypeError, ValueError) as database_error:
        connection.rollback()
        raise ToolErrorStoreError(
            f"Could not save error to SQLite: {database_error}"
        ) from database_error
    finally:
        connection.close()
