"""SQLite checkpointer management for persistent LangGraph interview state."""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver

from backend.app.interview.exceptions import CheckpointerError


def make_thread_config(interview_id: str) -> RunnableConfig:
    """Generate a LangGraph RunnableConfig dictionary with a stable thread_id.

    Args:
        interview_id: Unique interview identifier.

    Returns:
        Config mapping containing the configurable thread_id parameter.
    """
    if not interview_id or not interview_id.strip():
        raise CheckpointerError("Interview ID cannot be empty.")
    return cast(RunnableConfig, {"configurable": {"thread_id": interview_id.strip()}})


def get_sqlite_connection(db_path: str | Path) -> sqlite3.Connection:
    """Create and configure a SQLite connection suitable for LangGraph checkpoints.

    Args:
        db_path: File system path to the SQLite database file, or ':memory:'.

    Returns:
        Configured sqlite3.Connection instance with thread-safety enabled.
    """
    path_str = str(db_path)
    if path_str != ":memory:":
        target_path = Path(path_str).resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        path_str = str(target_path)

    try:
        conn: sqlite3.Connection = sqlite3.connect(
            path_str,
            check_same_thread=False,
        )
        return conn
    except sqlite3.Error as e:
        raise CheckpointerError(f"Failed to connect to SQLite at '{path_str}': {e}") from e


@contextmanager
def sqlite_checkpointer_context(db_path: str | Path) -> Iterator[SqliteSaver]:
    """Context manager providing a safe, scoped SqliteSaver instance.

    Guarantees that the underlying SQLite connection is properly closed upon exit.

    Args:
        db_path: Path to the SQLite database file or ':memory:'.

    Yields:
        An initialized SqliteSaver instance.
    """
    conn = get_sqlite_connection(db_path)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        try:
            conn.close()
        except Exception:
            pass


class SQLiteCheckpointerManager:
    """Thread-safe lifecycle manager for long-lived SQLite checkpointer instances.

    Maintains a persistent connection across multiple API requests in FastAPI lifespan.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None
        self._saver: SqliteSaver | None = None
        self._lock = threading.Lock()

    def get_saver(self) -> SqliteSaver:
        """Return the active SqliteSaver instance, initializing it if necessary."""
        with self._lock:
            if self._saver is None:
                self._conn = get_sqlite_connection(self.db_path)
                self._saver = SqliteSaver(self._conn)
                self._saver.setup()
            return self._saver

    def close(self) -> None:
        """Close the underlying database connection and release resources."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._saver = None

    def __enter__(self) -> SqliteSaver:
        return self.get_saver()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
