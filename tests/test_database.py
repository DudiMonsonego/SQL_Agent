"""Unit tests for database security validation."""

from __future__ import annotations

import pytest

from database import UnsafeQueryError, validate_read_only_query


class TestValidateReadOnlyQuery:
    """Ensure mutating or destructive SQL is rejected."""

    def test_allows_simple_select(self) -> None:
        sql = "SELECT * FROM sample_data"
        assert validate_read_only_query(sql) == sql

    def test_allows_select_with_aggregation(self) -> None:
        sql = "SELECT region, COUNT(*) FROM sample_data GROUP BY region"
        assert validate_read_only_query(sql) == sql

    def test_blocks_drop(self) -> None:
        with pytest.raises(UnsafeQueryError, match="forbidden"):
            validate_read_only_query("DROP TABLE sample_data")

    def test_blocks_delete(self) -> None:
        with pytest.raises(UnsafeQueryError, match="forbidden"):
            validate_read_only_query("DELETE FROM sample_data")

    def test_blocks_update(self) -> None:
        with pytest.raises(UnsafeQueryError, match="forbidden"):
            validate_read_only_query("UPDATE sample_data SET region = 'X'")

    def test_blocks_insert(self) -> None:
        with pytest.raises(UnsafeQueryError, match="forbidden"):
            validate_read_only_query("INSERT INTO sample_data VALUES (1, 'a')")

    def test_blocks_multi_statement_with_drop(self) -> None:
        with pytest.raises(UnsafeQueryError):
            validate_read_only_query("SELECT 1; DROP TABLE sample_data")

    def test_blocks_non_select(self) -> None:
        with pytest.raises(UnsafeQueryError, match="forbidden|Only SELECT"):
            validate_read_only_query("PRAGMA table_info(sample_data)")

    def test_blocks_empty_query(self) -> None:
        with pytest.raises(UnsafeQueryError, match="empty"):
            validate_read_only_query("   ")

    def test_strips_trailing_semicolon(self) -> None:
        sql = "SELECT COUNT(*) FROM sample_data;"
        assert validate_read_only_query(sql) == "SELECT COUNT(*) FROM sample_data"
