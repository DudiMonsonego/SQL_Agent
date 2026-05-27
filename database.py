"""Database connection management, schema introspection, and safe query execution."""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Optional

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine, Result

from ingestion import get_engine

# Destructive or mutating SQL keywords (word-boundary match).
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b("
    r"DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|PRAGMA|GRANT|REVOKE|VACUUM|REINDEX|"
    r"EXEC|EXECUTE|CALL|MERGE|UPSERT"
    r")\b",
    re.IGNORECASE,
)

# Must start with SELECT (after leading whitespace/comments stripped for check).
_SELECT_ONLY = re.compile(r"^\s*SELECT\b", re.IGNORECASE | re.DOTALL)

# Chained statements (e.g. SELECT 1; DROP TABLE x).
_MULTI_STATEMENT = re.compile(r";\s*\S", re.DOTALL)

# Common injection patterns outside string literals (heuristic guardrail).
_SUSPICIOUS_PATTERNS = re.compile(
    r"(--|/\*|\*/|;\s*--|xp_|sp_|UNION\s+ALL\s+SELECT)",
    re.IGNORECASE,
)


class UnsafeQueryError(ValueError):
    """Raised when a SQL query fails security validation."""


def _strip_sql_comments(sql: str) -> str:
    """Remove line and block comments for validation checks only."""
    without_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    without_line = re.sub(r"--[^\n]*", " ", without_block)
    return without_line


def validate_read_only_query(sql: str) -> str:
    """
    Validate that a SQL string is a single, read-only SELECT statement.

    Args:
        sql: Raw SQL from the LLM or user.

    Returns:
        Normalized SQL (stripped, trailing semicolon removed).

    Raises:
        UnsafeQueryError: If the query violates read-only guardrails.
    """
    if not sql or not sql.strip():
        raise UnsafeQueryError("Query is empty.")

    normalized = sql.strip().rstrip(";")
    check_target = _strip_sql_comments(normalized)

    if _SUSPICIOUS_PATTERNS.search(check_target):
        raise UnsafeQueryError("Query contains disallowed comment or injection patterns.")

    if _MULTI_STATEMENT.search(normalized):
        raise UnsafeQueryError("Multiple SQL statements are not allowed.")

    if _FORBIDDEN_KEYWORDS.search(check_target):
        raise UnsafeQueryError("Query contains forbidden keywords (only SELECT is allowed).")

    if not _SELECT_ONLY.match(check_target):
        raise UnsafeQueryError("Only SELECT queries are permitted.")

    return normalized


def _apply_row_limit(sql: str, limit: int) -> str:
    """
    Append a LIMIT clause when the query does not already define one.

    Uses a simple suffix check; sufficient for generated analytics queries.
    """
    if re.search(r"\bLIMIT\b", sql, re.IGNORECASE):
        return sql
    return f"{sql} LIMIT {limit}"


class DatabaseManager:
    """
    Manages SQLite connections, schema discovery, and guarded query execution.

    Intended as the single database access layer for the Text-to-SQL agent.
    """

    def __init__(self, db_path: str | Path, default_row_limit: int = 100) -> None:
        self.db_path = Path(db_path).resolve()
        self.default_row_limit = default_row_limit
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Database file not found: {self.db_path}")

    @contextmanager
    def connect(self) -> Generator[Engine, None, None]:
        """Yield a SQLAlchemy engine; disposes it when the context exits."""
        engine = get_engine(self.db_path)
        try:
            yield engine
        finally:
            engine.dispose()

    def get_table_names(self) -> list[str]:
        """Return sorted user table names."""
        with self.connect() as engine:
            inspector = inspect(engine)
            return sorted(inspector.get_table_names())

    def get_table_schema(self, table_name: str) -> list[dict[str, str]]:
        """
        Return column metadata for a table.

        Args:
            table_name: Name of the table to describe.

        Returns:
            List of dicts with keys: name, type, nullable, primary_key.
        """
        with self.connect() as engine:
            inspector = inspect(engine)
            if table_name not in inspector.get_table_names():
                raise ValueError(f"Table not found: {table_name}")

            columns = inspector.get_columns(table_name)
            pk = set(inspector.get_pk_constraint(table_name).get("constrained_columns") or [])

            return [
                {
                    "name": col["name"],
                    "type": str(col["type"]),
                    "nullable": str(col.get("nullable", True)),
                    "primary_key": str(col["name"] in pk),
                }
                for col in columns
            ]

    def get_schema_description(self) -> str:
        """
        Build a human-readable schema string for LLM prompts.

        Returns:
            Multi-line description of all tables and columns.
        """
        lines: list[str] = []
        for table in self.get_table_names():
            lines.append(f"Table: {table}")
            for col in self.get_table_schema(table):
                pk_marker = " (PK)" if col["primary_key"] == "True" else ""
                lines.append(f"  - {col['name']}: {col['type']}{pk_marker}")
            lines.append("")
        return "\n".join(lines).strip()

    def get_schema_dict(self) -> dict[str, list[dict[str, str]]]:
        """Return structured schema metadata keyed by table name."""
        return {table: self.get_table_schema(table) for table in self.get_table_names()}

    def execute_query(
        self,
        sql: str,
        *,
        limit: Optional[int] = None,
        validate: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Execute a read-only SQL query and return rows as dictionaries.

        Args:
            sql: SQL SELECT statement.
            limit: Maximum rows to return; uses ``default_row_limit`` when None.
            validate: When True, run security validation before execution.

        Returns:
            List of row dicts (column name -> value).

        Raises:
            UnsafeQueryError: If validation is enabled and the query is rejected.
        """
        row_limit = limit if limit is not None else self.default_row_limit

        if validate:
            sql = validate_read_only_query(sql)

        bounded_sql = _apply_row_limit(sql, row_limit)

        with self.connect() as engine:
            with engine.connect() as conn:
                result: Result = conn.execute(text(bounded_sql))
                rows = result.mappings().all()
                return [dict(row) for row in rows]
