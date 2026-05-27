"""CSV ingestion pipeline for local SQLite database initialization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import Engine

TableExistsStrategy = Literal["fail", "replace", "append"]


def sanitize_table_name(name: str) -> str:
    """
    Convert an arbitrary string into a valid SQLite table identifier.

    Args:
        name: Proposed table name (e.g. derived from a CSV filename).

    Returns:
        A lowercase identifier containing only letters, digits, and underscores.
    """
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "dataset"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def infer_sqlite_types(df: pd.DataFrame) -> dict[str, str]:
    """
    Map pandas dtypes to coarse SQLite-friendly type labels for documentation.

    Args:
        df: Loaded DataFrame.

    Returns:
        Column name to type label mapping (INTEGER, REAL, TEXT).
    """
    type_map: dict[str, str] = {}
    for column in df.columns:
        dtype = df[column].dtype
        if pd.api.types.is_integer_dtype(dtype):
            type_map[column] = "INTEGER"
        elif pd.api.types.is_float_dtype(dtype):
            type_map[column] = "REAL"
        else:
            type_map[column] = "TEXT"
    return type_map


def load_csv_to_sqlite(
    csv_path: str | Path,
    db_path: str | Path,
    table_name: str | None = None,
    if_exists: TableExistsStrategy = "replace",
    index: bool = False,
) -> dict[str, Any]:
    """
    Load a CSV file into a local SQLite database.

    Creates the parent directory for the database file if it does not exist.

    Args:
        csv_path: Path to the source CSV file.
        db_path: Target SQLite database file path.
        table_name: Optional table name; defaults to the CSV stem.
        if_exists: Pandas ``to_sql`` behavior when the table already exists.
        index: Whether to persist the DataFrame index as a column.

    Returns:
        Metadata describing the ingested dataset (paths, table, row count, columns).

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the CSV is empty or cannot be parsed.
    """
    csv_path = Path(csv_path).resolve()
    db_path = Path(db_path).resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV file contains no rows: {csv_path}")

    resolved_table = sanitize_table_name(table_name or csv_path.stem)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        df.to_sql(
            resolved_table,
            con=engine,
            if_exists=if_exists,
            index=index,
        )
    finally:
        engine.dispose()

    column_types = infer_sqlite_types(df)
    return {
        "csv_path": str(csv_path),
        "db_path": str(db_path),
        "table_name": resolved_table,
        "row_count": len(df),
        "columns": list(df.columns),
        "column_types": column_types,
    }


def get_engine(db_path: str | Path) -> Engine:
    """
    Create a SQLAlchemy engine for an on-disk SQLite database.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        A configured SQLAlchemy Engine instance.
    """
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Database file not found: {path}")
    return create_engine(f"sqlite:///{path.as_posix()}")


def list_tables(db_path: str | Path) -> list[str]:
    """
    Return all user table names in the SQLite database.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        Sorted list of table names (excluding SQLite internal tables).
    """
    engine = get_engine(db_path)
    try:
        inspector = inspect(engine)
        return sorted(inspector.get_table_names())
    finally:
        engine.dispose()
