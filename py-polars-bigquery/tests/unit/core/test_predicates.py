"""Test coverage for `bigquery` expressions comprehension."""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Mapping
from typing import Any

import polars as pl
import pytest
from polars_bigquery.core import compiler
from polars_bigquery.core.types import BQType
from polars_expressions_testing import unsupported

_DEFAULT_BQ_TYPES: dict[str, BQType] = {
    **dict.fromkeys(
        (
            "a",
            "b",
            "c",
            "d",
            "x",
            "i",
            "id",
            "number",
            "year",
            "keep",
            "keep_col",
            "good",
            "central_index_key",
        ),
        BQType.INT64,
    ),
    **dict.fromkeys(("f", "val", "score", "other_col"), BQType.FLOAT64),
    **dict.fromkeys(
        (
            "str",
            "name",
            "prefix",
            "status",
            "company_name",
            "measure_tag",
            "units",
            "tag",
            "s",
            "ts",
        ),
        BQType.STRING,
    ),
    **dict.fromkeys(("active", "flag", "flag1", "flag2"), BQType.BOOL),
    **dict.fromkeys(("dt", "_PARTITIONDATE"), BQType.DATE),
    **dict.fromkeys(("created_dt", "dt_us"), BQType.DATETIME),
    **dict.fromkeys(("_PARTITIONTIME", "ts_us"), BQType.TIMESTAMP),
}


def predicate_to_row_restriction(
    predicate: pl.Expr, *, bq_types: Mapping[str, BQType]
) -> str:
    return compiler.compile_predicate(predicate, bq_types=bq_types).sql


def _json_literal_to_sql(literal_json: dict[str, Any]) -> str | None:
    """Convert a literal from a Polars expression JSON into a BigQuery SQL string."""
    ir_node = compiler.json_to_ir({"Literal": literal_json})
    if isinstance(ir_node, compiler.ir.Literal):
        return compiler.ir_to_sql(ir_node)
    return None


def test_is_null_expression() -> None:
    expr = pl.col("id").is_null()
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`id` IS NULL)"
    )


def test_is_not_null_expression() -> None:
    expr = pl.col("id").is_not_null()
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`id` IS NOT NULL)"
    )


def test_parse_combined_expression() -> None:
    expr = (pl.col("str") == "2") & ((pl.col("id") > 10) | (pl.col("id") < 7.0))
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "((`str` = '2') AND ((`id` > 10) OR (`id` < 7.0)))"
    )


def test_parse_gt() -> None:
    expr = pl.col("ts") > "2023-08-08"
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`ts` > '2023-08-08')"
    )


def test_parse_gteq() -> None:
    expr = pl.col("ts") >= "2023-08-08"
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`ts` >= '2023-08-08')"
    )


def test_parse_eq() -> None:
    expr = pl.col("ts") == "2023-08-08"
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`ts` = '2023-08-08')"
    )


def test_parse_lt() -> None:
    expr = pl.col("ts") < "2023-08-08"
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`ts` < '2023-08-08')"
    )


def test_parse_lteq() -> None:
    expr = pl.col("ts") <= "2023-08-08"
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`ts` <= '2023-08-08')"
    )


def test_starts_with_expression() -> None:
    expr = pl.col("name").str.starts_with("T")
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "STARTS_WITH(`name`, 'T')"
    )


def test_starts_with_combined_expression() -> None:
    expr = (
        pl.col("name").str.starts_with("T")
        & (pl.col("number") > 10)
        & (pl.col("year") == 2000)
    )
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(STARTS_WITH(`name`, 'T') AND (`number` > 10) AND (`year` = 2000))"
    )


def test_starts_with_column_prefix() -> None:
    expr = pl.col("name").str.starts_with(pl.col("prefix"))
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "STARTS_WITH(`name`, `prefix`)"
    )


def test_ends_with_expression() -> None:
    expr = pl.col("name").str.ends_with("xyz")
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "ENDS_WITH(`name`, 'xyz')"
    )


def test_not_starts_with_expression() -> None:
    expr = ~pl.col("name").str.starts_with("T")
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(NOT STARTS_WITH(`name`, 'T'))"
    )


def test_not_eq_and_boolean_literal() -> None:
    expr = (pl.col("status") != "DELETED") & (pl.col("active") == True)
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "((`status` != 'DELETED') AND (`active` = TRUE))"
    )


def test_flexible_column_names_and_string_escaping() -> None:
    # Flexible column names (e.g. with apostrophe, spaces, hyphens, unicode) are
    # enclosed in backticks without string-style backslash escaping, whereas string
    # literals are single-quoted and escaped.
    expr = pl.col("user's-name 1") == "O'Reilly"
    assert (
        predicate_to_row_restriction(expr, bq_types={"user's-name 1": BQType.STRING})
        == "(`user's-name 1` = 'O\\'Reilly')"
    )


def test_japanese_and_multilingual_column_names() -> None:
    # Japanese column names using Kanji, Hiragana, Katakana, and mixed scripts
    # are valid BigQuery flexible column names (\p{L}, \p{N}, \p{Pc}, \p{Pd}).
    expr = (pl.col("ユーザー名") == "田中") & (pl.col("価格_円") > 1000)
    assert (
        predicate_to_row_restriction(
            expr, bq_types={"ユーザー名": BQType.STRING, "価格_円": BQType.INT64}
        )
        == "((`ユーザー名` = '田中') AND (`価格_円` > 1000))"
    )

    # Test individual identifiers across Japanese and other languages with diacritics/marks
    assert (
        compiler.sql._column_to_sql_identifier("ユーザー名") == "`ユーザー名`"
    )  # Katakana + Kanji
    assert compiler.sql._column_to_sql_identifier("なまえ") == "`なまえ`"  # Hiragana
    assert (
        compiler.sql._column_to_sql_identifier("顧客コード_テスト#1")
        == "`顧客コード_テスト#1`"
    )
    assert (
        compiler.sql._column_to_sql_identifier("注文-番号:2026") == "`注文-番号:2026`"
    )
    assert (
        compiler.sql._column_to_sql_identifier("café_au_lait") == "`café_au_lait`"
    )  # French (\p{M})
    assert (
        compiler.sql._column_to_sql_identifier("Größe_in_cm") == "`Größe_in_cm`"
    )  # German (\p{M})
    assert (
        compiler.sql._column_to_sql_identifier("año_fiscal") == "`año_fiscal`"
    )  # Spanish (\p{M})


def test_unsupported_column_names_raise_value_error() -> None:
    # Column names containing characters disallowed by BigQuery (such as backtick,
    # backslash, dot, dollar, exclamation mark, or empty string) raise ValueError.
    for invalid_col in ("bad`col", "bad\\col", "bad.col", "bad$col", ""):
        expr = pl.col(invalid_col) == 1
        with pytest.raises(ValueError, match="Invalid BigQuery column name"):
            predicate_to_row_restriction(expr, bq_types={invalid_col: BQType.INT64})

    # Length limit (>300 chars) is not enforced client-side so relaxed server limits work
    long_col = "a" * 301
    assert compiler.sql._column_to_sql_identifier(long_col) == f"`{long_col}`"


def test_nan_and_inf_floats_cast_to_float64() -> None:
    # Polars expressions with float("nan") or float("inf") serialize with Float: null,
    # which cannot safely distinguish nan vs inf vs -inf. They safely fallback to in-memory filtering.
    expr_nan = pl.col("val") == float("nan")  # noqa: PLW0177
    assert predicate_to_row_restriction(expr_nan, bq_types=_DEFAULT_BQ_TYPES) == ""

    expr_inf = pl.col("val") < float("inf")
    assert predicate_to_row_restriction(expr_inf, bq_types=_DEFAULT_BQ_TYPES) == ""

    expr_neg_inf = pl.col("val") > float("-inf")
    assert predicate_to_row_restriction(expr_neg_inf, bq_types=_DEFAULT_BQ_TYPES) == ""

    # When JSON literals contain nan, inf, and -inf, they are correctly cast to FLOAT64
    assert _json_literal_to_sql({"Float64": "nan"}) == "CAST('nan' AS FLOAT64)"
    assert _json_literal_to_sql({"Float64": "inf"}) == "CAST('inf' AS FLOAT64)"
    assert _json_literal_to_sql({"Float64": "-inf"}) == "CAST('-inf' AS FLOAT64)"
    assert _json_literal_to_sql({"Float64": "infinity"}) == "CAST('inf' AS FLOAT64)"
    assert _json_literal_to_sql({"Float64": "-infinity"}) == "CAST('-inf' AS FLOAT64)"

    # Boolean functions for NaN and Infinity
    assert (
        predicate_to_row_restriction(pl.col("val").is_nan(), bq_types=_DEFAULT_BQ_TYPES)
        == "IS_NAN(`val`)"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("val").is_not_nan(), bq_types=_DEFAULT_BQ_TYPES
        )
        == "(NOT IS_NAN(`val`))"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("val").is_infinite(), bq_types=_DEFAULT_BQ_TYPES
        )
        == "IS_INF(`val`)"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("val").is_finite(), bq_types=_DEFAULT_BQ_TYPES
        )
        == "(NOT IS_INF(`val`) AND NOT IS_NAN(`val`))"
    )


def test_escape_sql_and_column_identifier_helpers() -> None:
    assert compiler.sql._escape_sql_string("a\\b'c\nd\re") == "'a\\\\b\\'c\\nd\\re'"

    # Test Unicode category validation helper
    assert compiler.sql._is_allowed_unicode_category("a")  # \p{L} Letter
    assert compiler.sql._is_allowed_unicode_category("1")  # \p{N} Number
    assert compiler.sql._is_allowed_unicode_category(
        "_"
    )  # \p{Pc} Connector punctuation
    assert compiler.sql._is_allowed_unicode_category("-")  # \p{Pd} Dash punctuation
    assert compiler.sql._is_allowed_unicode_category("é")  # Letter / Mark
    assert not compiler.sql._is_allowed_unicode_category("$")  # Currency symbol
    assert not compiler.sql._is_allowed_unicode_category("@")  # Other punctuation

    # Test column character validation helper
    assert compiler.sql._is_valid_column_character("a")
    assert compiler.sql._is_valid_column_character(" ")
    assert compiler.sql._is_valid_column_character("&")
    assert not compiler.sql._is_valid_column_character("`")
    assert not compiler.sql._is_valid_column_character("\\")
    assert not compiler.sql._is_valid_column_character("\n")

    assert compiler.sql._column_to_sql_identifier("valid_col_1") == "`valid_col_1`"
    assert (
        compiler.sql._column_to_sql_identifier("café & tea: 100%")
        == "`café & tea: 100%`"
    )
    with pytest.raises(ValueError, match="Invalid BigQuery column name"):
        compiler.sql._column_to_sql_identifier("bad`col")
    with pytest.raises(ValueError, match="Invalid BigQuery column name"):
        compiler.sql._column_to_sql_identifier("bad\\col")


def test_json_literal_to_sql_all_scalar_types_and_immutability() -> None:
    # Verify input dictionary is not mutated by _json_literal_to_sql
    lit_dict = {"Int64": 42}
    assert _json_literal_to_sql(lit_dict) == "42"
    assert lit_dict == {"Int64": 42}

    # Empty, multi-key, or non-dict inputs
    assert _json_literal_to_sql({}) is None
    assert _json_literal_to_sql({"Int64": 42, "Extra": 1}) is None
    assert _json_literal_to_sql(None) is None  # type: ignore[arg-type]

    # Integer and Unsigned Integer scalar variants
    for int_type in (
        "Int",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Int128",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
    ):
        assert _json_literal_to_sql({int_type: 99}) == "99"

    # Float scalar variants including nan, inf, and -inf
    for float_type in ("Float", "Float32", "Float64"):
        assert _json_literal_to_sql({float_type: 3.5}) == "3.5"
        assert (
            _json_literal_to_sql({float_type: float("inf")}) == "CAST('inf' AS FLOAT64)"
        )
        assert (
            _json_literal_to_sql({float_type: float("-inf")})
            == "CAST('-inf' AS FLOAT64)"
        )
        assert (
            _json_literal_to_sql({float_type: float("nan")}) == "CAST('nan' AS FLOAT64)"
        )
        assert _json_literal_to_sql({float_type: "nan"}) == "CAST('nan' AS FLOAT64)"
        assert _json_literal_to_sql({float_type: "+nan"}) == "CAST('nan' AS FLOAT64)"
        assert _json_literal_to_sql({float_type: "-nan"}) == "CAST('nan' AS FLOAT64)"
        assert _json_literal_to_sql({float_type: "inf"}) == "CAST('inf' AS FLOAT64)"
        assert _json_literal_to_sql({float_type: "+inf"}) == "CAST('inf' AS FLOAT64)"
        assert (
            _json_literal_to_sql({float_type: "infinity"}) == "CAST('inf' AS FLOAT64)"
        )
        assert (
            _json_literal_to_sql({float_type: "+infinity"}) == "CAST('inf' AS FLOAT64)"
        )
        assert _json_literal_to_sql({float_type: "-inf"}) == "CAST('-inf' AS FLOAT64)"
        assert (
            _json_literal_to_sql({float_type: "-infinity"}) == "CAST('-inf' AS FLOAT64)"
        )
        assert _json_literal_to_sql({float_type: None}) is None

    # String variants
    assert _json_literal_to_sql({"String": "hello"}) == "'hello'"
    assert _json_literal_to_sql({"StringOwned": "world"}) == "'world'"

    # Boolean and Null
    assert _json_literal_to_sql({"Boolean": True}) == "TRUE"
    assert _json_literal_to_sql({"Boolean": False}) == "FALSE"
    assert _json_literal_to_sql({"Null": None}) == "NULL"

    # DateTime units: Microseconds, Milliseconds, Nanoseconds (exact and inexact)
    assert (
        _json_literal_to_sql({"DateTime": [1000, "Microseconds"]})
        == "TIMESTAMP_MICROS(1000)"
    )
    assert (
        _json_literal_to_sql({"DateTime": [2000, "Milliseconds"]})
        == "TIMESTAMP_MILLIS(2000)"
    )
    assert (
        _json_literal_to_sql({"DateTime": [5000, "Nanoseconds"]})
        == "TIMESTAMP_MICROS(5)"
    )
    assert (
        _json_literal_to_sql({"DateTime": [-5000, "Nanoseconds"]})
        == "TIMESTAMP_MICROS(-5)"
    )
    assert _json_literal_to_sql({"DateTime": [5555, "Nanoseconds"]}) is None
    assert _json_literal_to_sql({"DateTime": [-5555, "Nanoseconds"]}) is None
    assert _json_literal_to_sql({"DateTime": [10, "Seconds"]}) is None

    # Malformed literal values catch ValueError/TypeError locally and return None
    assert _json_literal_to_sql({"Int64": "not-an-int"}) is None
    assert _json_literal_to_sql({"Float64": "not-a-float"}) is None
    assert _json_literal_to_sql({"DateTime": ["not-an-int", "Microseconds"]}) is None
    assert _json_literal_to_sql({"DateTime": []}) is None
    assert _json_literal_to_sql({"Date": "not-a-date"}) is None


def test_and_expression_preserves_valid_branch_with_unsupported_branch() -> None:
    expr = (pl.col("keep_col") == 1) & (unsupported(pl.col("other_col")) > 0.5)
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`keep_col` = 1)"
    )
    df = pl.DataFrame({"keep_col": [1, 1, 2], "other_col": [0.1, 0.8, 0.9]})
    assert df.filter(expr).to_dict(as_series=False) == {
        "keep_col": [1],
        "other_col": [0.8],
    }


def test_deep_expression_avoids_stack_overflow() -> None:
    # Build a deeply nested JSON expression tree (depth > 2500, well above Python's default
    # recursion limit of 1000) to verify that json_to_ir and ir_to_sql walk trees
    # breadth-first using a queue without hitting RecursionError.
    leaf: dict[str, object] = {
        "BinaryExpr": {
            "left": {"Column": "x"},
            "op": "Eq",
            "right": {"Literal": {"Int64": 0}},
        }
    }
    curr = leaf
    depth = 2500
    for i in range(1, depth):
        right_leaf = {
            "BinaryExpr": {
                "left": {"Column": "x"},
                "op": "Eq",
                "right": {"Literal": {"Int64": i}},
            }
        }
        curr = {
            "BinaryExpr": {
                "left": curr,
                "op": "And",
                "right": right_leaf,
            }
        }

    ir_tree = compiler.json_to_ir(curr)
    assert isinstance(ir_tree, compiler.ir.And)

    sql_result = compiler.ir_to_sql(ir_tree)
    assert sql_result is not None
    assert sql_result.startswith("(" * depth + "`x` = 0)")
    assert sql_result.endswith(f"AND (`x` = {depth - 1}))")


def test_ir_frozen_dataclasses_and_submodules() -> None:
    from dataclasses import FrozenInstanceError

    col_a = compiler.ir.base.Column("a")
    lit_10 = compiler.ir.numeric.IntLiteral(10)
    eq_node = compiler.ir.comparison.Eq(left=col_a, right=lit_10)

    assert col_a.children() == ()
    assert lit_10.children() == ()
    assert eq_node.children() == (col_a, lit_10)

    # Verify Expr is abstract and requires children() implementation
    with pytest.raises(TypeError, match="Can't instantiate abstract class Expr"):
        compiler.ir.base.Expr()  # type: ignore[abstract]

    # Verify frozen dataclass immutability
    with pytest.raises(FrozenInstanceError):
        col_a.name = "b"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        eq_node.left = col_a  # type: ignore[misc]

    # Verify submodule organization and direct IR -> SQL compilation
    str_starts = compiler.ir.string.StartsWith(
        left=compiler.ir.base.Column("name"),
        right=compiler.ir.string.StringLiteral("pre"),
    )
    assert str_starts.expr == compiler.ir.base.Column("name")
    assert str_starts.prefix == compiler.ir.string.StringLiteral("pre")

    date_cmp = compiler.ir.comparison.GtEq(
        left=compiler.ir.base.Column("dt"),
        right=compiler.ir.temporal.DateLiteral(days=10),
    )
    not_nan = compiler.ir.numeric.IsNotNan(expr=compiler.ir.base.Column("score"))

    combined = compiler.ir.boolean.And(
        left=compiler.ir.boolean.Or(left=eq_node, right=str_starts),
        right=compiler.ir.boolean.And(left=date_cmp, right=not_nan),
    )

    expected_sql = (
        "(((`a` = 10) OR STARTS_WITH(`name`, 'pre')) AND "
        "((`dt` >= DATE(TIMESTAMP_SECONDS(10 * 86400))) AND (NOT IS_NAN(`score`))))"
    )
    assert compiler.ir_to_sql(combined) == expected_sql

    # Verify parser submodules
    assert (
        compiler.parser.base.parse_null_literal(None) == compiler.ir.base.NullLiteral()
    )
    assert compiler.parser.boolean.parse_bool_literal(
        True
    ) == compiler.ir.boolean.BoolLiteral(True)
    assert compiler.parser.comparison.parse_eq(
        "Eq", {"left": {"Column": "a"}, "op": "Eq", "right": {"Literal": {"Int64": 10}}}
    ) == (
        "Binary",
        compiler.ir.comparison.Eq,
        ({"Column": "a"}, {"Literal": {"Int64": 10}}),
    )
    assert (
        compiler.parser.PARSERS["$.BinaryExpr.op.Eq"]
        is compiler.parser.comparison.parse_eq
    )
    assert compiler.parser.list_.parse_list_literal([{"Int64": 1}, {"Int64": 2}]) == (
        "Variadic",
        compiler.parser.list_.construct_list_literal,
        ({"Literal": {"Int64": 1}}, {"Literal": {"Int64": 2}}),
    )
    assert compiler.parser.list_.parse_is_in_function(
        {"nulls_equal": False}, [{"Column": "a"}, {"Literal": {"List": []}}]
    ) == (
        "Binary",
        compiler.ir.list_.IsIn,
        ({"Column": "a"}, {"Literal": {"List": []}}),
    )
    assert compiler.parser.numeric.parse_int_literal(42) == compiler.ir.IntLiteral(42)
    assert compiler.parser.string.parse_string_literal(
        "abc"
    ) == compiler.ir.StringLiteral("abc")
    assert compiler.parser.temporal.parse_date_literal(10) == compiler.ir.DateLiteral(
        10
    )

    # Verify sql submodules
    assert compiler.sql.base.column_to_sql_identifier("col") == "`col`"
    assert (
        compiler.sql.boolean.format_bool_literal(compiler.ir.BoolLiteral(True))
        == "TRUE"
    )
    assert (
        compiler.sql.comparison.format_eq(
            compiler.ir.Eq(left=col_a, right=lit_10), "`a`", "10"
        )
        == "(`a` = 10)"
    )
    assert (
        compiler.sql.list_.format_list_literal(
            compiler.ir.list_.ListLiteral(values=(lit_10,))
        )
        == "(10)"
    )
    assert (
        compiler.sql.list_.format_is_in(
            compiler.ir.list_.IsIn(
                left=col_a, right=compiler.ir.list_.ListLiteral(values=(lit_10,))
            ),
            "`a`",
            "(10)",
        )
        == "(`a` IN (10))"
    )
    assert compiler.sql.numeric.format_int_literal(lit_10) == "10"
    assert compiler.sql.string.escape_sql_string("abc") == "'abc'"
    assert (
        compiler.sql.temporal.format_date_literal(compiler.ir.DateLiteral(10))
        == "DATE(TIMESTAMP_SECONDS(10 * 86400))"
    )


def test_predicate_to_row_restriction_root_recursion_error_fallback(
    monkeypatch,
) -> None:
    def raise_recursion(_expr_json, *, bq_types):
        del bq_types
        raise RecursionError("Maximum recursion depth exceeded")

    monkeypatch.setattr(compiler, "_json_expr_to_compiled_predicate", raise_recursion)
    assert (
        predicate_to_row_restriction(pl.col("a") == 1, bq_types=_DEFAULT_BQ_TYPES) == ""
    )


def test_escape_sql_string_tabs_and_null_bytes() -> None:
    assert compiler.sql._escape_sql_string("a\tb\0c") == "'a\\tb\\x00c'"


def test_json_to_ir_prunes_unsupported_subtrees() -> None:
    expr = unsupported(pl.col("a"))
    buf = io.BytesIO()
    expr.meta.serialize(buf, format="json")
    buf.seek(0)
    unsupported_json = json.load(buf)
    ir_node = compiler.json_to_ir(unsupported_json)
    assert isinstance(ir_node, compiler.ir.Unsupported)
    assert ir_node.children() == ()


def test_predicate_to_row_restriction_pseudo_column_and_physical_column() -> None:
    from datetime import date

    expr = (pl.col("_PARTITIONDATE") == date(2024, 1, 1)) & (
        unsupported(pl.col("val")) > 0.5
    )
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`_PARTITIONDATE` = DATE(TIMESTAMP_SECONDS(19723 * 86400)))"
    )

    expr_or = (pl.col("_PARTITIONDATE") == date(2024, 1, 1)) | (
        unsupported(pl.col("val")) > 0.5
    )
    assert predicate_to_row_restriction(expr_or, bq_types=_DEFAULT_BQ_TYPES) == ""


def test_negation_over_partial_and_does_not_drop_data() -> None:
    # Arrange
    # ~((a == 1) & (unsupported(b) > 0.5)) must NOT relax to NOT (a = 1), which would
    # drop rows where a == 1 and unsupported(b) <= 0.5.
    expr = ~((pl.col("a") == 1) & (unsupported(pl.col("b")) > 0.5))

    # Act
    sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert sql == ""


def test_negation_over_exact_and_pushes_down() -> None:
    # Arrange
    expr = ~((pl.col("a") == 1) & (pl.col("b") == 2))

    # Act
    sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert sql == "(NOT ((`a` = 1) AND (`b` = 2)))"


def test_or_over_partial_and_relaxes_to_superset() -> None:
    # Arrange
    expr = ((pl.col("a") == 1) & (unsupported(pl.col("b")) > 0.5)) | (pl.col("c") == 3)

    # Act
    sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert sql == "((`a` = 1) OR (`c` = 3))"


def test_ir_to_sql_negation_over_relaxed_or_returns_none() -> None:
    # Arrange
    unrewritten_neg_or_ir = compiler.ir.Not(
        expr=compiler.ir.Or(
            left=compiler.ir.And(
                left=compiler.ir.Eq(
                    left=compiler.ir.Column("a"), right=compiler.ir.IntLiteral(1)
                ),
                right=compiler.ir.Unsupported(),
            ),
            right=compiler.ir.Eq(
                left=compiler.ir.Column("c"), right=compiler.ir.IntLiteral(3)
            ),
        )
    )

    # Act
    sql = compiler.ir_to_sql(unrewritten_neg_or_ir)

    # Assert
    assert sql is None


def test_negation_over_or_with_partial_and_branch_pushes_down_exact_branch() -> None:
    # Arrange
    expr = ~(
        ((pl.col("a") == 1) & (unsupported(pl.col("b")) > 0.5)) | (pl.col("c") == 3)
    )

    # Act
    sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert sql == "(NOT (`c` = 3))"


def test_negation_over_or_with_both_partial_and_branches_does_not_drop_data() -> None:
    # Arrange
    expr = ~(
        ((pl.col("a") == 1) & (unsupported(pl.col("b")) > 0.5))
        | ((pl.col("c") == 3) & (unsupported(pl.col("d")) > 0.5))
    )

    # Act
    sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert sql == ""


def test_bare_null_literal_comparison_not_pushed_down() -> None:
    expr = pl.col("a") == pl.lit(None)
    assert predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES) == ""


def test_datetime_naive_vs_timezone_aware_pushdown() -> None:
    from datetime import datetime, timezone

    # Timezone-aware datetime -> BigQuery TIMESTAMP
    ts_expr = pl.col("_PARTITIONTIME") == datetime(
        2024, 1, 1, 12, 0, tzinfo=timezone.utc
    )
    assert (
        predicate_to_row_restriction(ts_expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`_PARTITIONTIME` = TIMESTAMP_MICROS(1704110400000000))"
    )

    # Timezone-naive datetime -> BigQuery DATETIME
    dt_expr = pl.col("created_dt") == datetime(2024, 1, 1, 12, 0)  # noqa: DTZ001
    assert (
        predicate_to_row_restriction(dt_expr, bq_types=_DEFAULT_BQ_TYPES)
        == "(`created_dt` = DATETIME(TIMESTAMP_MICROS(1704110400000000)))"
    )


def test_sec_quarterly_financials_submission_partition_pushdown() -> None:
    from datetime import date

    expr = (
        (pl.col("_PARTITIONDATE") >= date(2020, 1, 1))
        & (pl.col("_PARTITIONDATE") <= date(2020, 12, 31))
        & (
            pl.col("central_index_key").is_in([1652044, 1288776])
            | pl.col("company_name").str.to_uppercase().str.contains("ALPHABET INC")
        )
    )
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "((`_PARTITIONDATE` >= DATE(TIMESTAMP_SECONDS(18262 * 86400))) "
        "AND (`_PARTITIONDATE` <= DATE(TIMESTAMP_SECONDS(18627 * 86400))) "
        "AND ((`central_index_key` IN (1652044, 1288776)) "
        "OR REGEXP_CONTAINS(UPPER(`company_name`), 'ALPHABET INC')))"
    )


def test_sec_quarterly_financials_numbers_partition_pushdown() -> None:
    from datetime import date

    expr = (
        (pl.col("_PARTITIONDATE") >= date(2020, 1, 1))
        & (pl.col("_PARTITIONDATE") <= date(2020, 12, 31))
        & pl.col("measure_tag").is_in(
            [
                "Revenues",
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "OperatingIncomeLoss",
                "NetIncomeLoss",
                "ResearchAndDevelopmentExpense",
                "EarningsPerShareDiluted",
            ]
        )
        & pl.col("units").is_in(["USD", "shares"])
    )
    assert (
        predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)
        == "((`_PARTITIONDATE` >= DATE(TIMESTAMP_SECONDS(18262 * 86400))) "
        "AND (`_PARTITIONDATE` <= DATE(TIMESTAMP_SECONDS(18627 * 86400))) "
        "AND (`measure_tag` IN ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax', "
        "'OperatingIncomeLoss', 'NetIncomeLoss', 'ResearchAndDevelopmentExpense', "
        "'EarningsPerShareDiluted')) "
        "AND (`units` IN ('USD', 'shares')))"
    )


def test_is_in_and_string_contains_case_expressions() -> None:
    from datetime import date, datetime, timezone

    # Literal vs regex contains and lowercase
    assert (
        predicate_to_row_restriction(
            pl.col("name").str.to_lowercase().str.contains("alphabet", literal=True),
            bq_types=_DEFAULT_BQ_TYPES,
        )
        == "(STRPOS(LOWER(`name`), 'alphabet') > 0)"
    )

    # Series, Float, Boolean, Date, and Datetime lists in is_in
    assert (
        predicate_to_row_restriction(
            pl.col("tag").is_in(pl.Series(["a", "b"])), bq_types=_DEFAULT_BQ_TYPES
        )
        == "(`tag` IN ('a', 'b'))"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("score").is_in([1.5, 2.5]), bq_types=_DEFAULT_BQ_TYPES
        )
        == "(`score` IN (1.5, 2.5))"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("flag").is_in([True, False]), bq_types=_DEFAULT_BQ_TYPES
        )
        == "(`flag` IN (TRUE, FALSE))"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("dt").is_in([date(2020, 1, 1), date(2020, 12, 31)]),
            bq_types=_DEFAULT_BQ_TYPES,
        )
        == "(`dt` IN (DATE(TIMESTAMP_SECONDS(18262 * 86400)), DATE(TIMESTAMP_SECONDS(18627 * 86400))))"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("ts").is_in([datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)]),
            bq_types={"ts": BQType.TIMESTAMP},
        )
        == "(`ts` IN (TIMESTAMP_MICROS(1704110400000000)))"
    )

    # Edge cases that must not push down (empty list, nulls_equal=True, NaN in float list, column rhs)
    assert (
        predicate_to_row_restriction(pl.col("a").is_in([]), bq_types=_DEFAULT_BQ_TYPES)
        == ""
    )
    assert (
        predicate_to_row_restriction(
            pl.col("a").is_in([1, 2], nulls_equal=True), bq_types=_DEFAULT_BQ_TYPES
        )
        == ""
    )
    assert (
        predicate_to_row_restriction(
            pl.col("a").is_in([1.0, float("nan")]), bq_types={"a": BQType.FLOAT64}
        )
        == ""
    )
    assert (
        predicate_to_row_restriction(
            pl.col("a").is_in(pl.col("b")), bq_types=_DEFAULT_BQ_TYPES
        )
        == ""
    )


def test_json_path_parser_registration_and_dispatch() -> None:
    assert compiler.parser.parse_json_path("$.Column") == ((".", "Column"),)
    assert compiler.parser.parse_json_path("$.BinaryExpr.op.Eq") == (
        (".", "BinaryExpr"),
        (".", "op"),
        (".", "Eq"),
    )
    assert compiler.parser.parse_json_path("$.Literal..Int64") == (
        (".", "Literal"),
        ("..", "Int64"),
    )

    with pytest.raises(ValueError, match="Invalid JSON path"):
        compiler.parser.parse_json_path("BinaryExpr.op.Eq")
    with pytest.raises(ValueError, match="Invalid JSON path"):
        compiler.parser.parse_json_path("$.BinaryExpr.")
    with pytest.raises(
        ValueError, match="register_parser requires at least one JSON Path string"
    ):
        compiler.parser.register_parser()

    expected_paths = {
        "$.Column",
        "$.Literal..Null",
        "$.Literal..Boolean",
        "$.BinaryExpr.op.And",
        "$.BinaryExpr.op.Or",
        "$.BinaryExpr.op.Eq",
        "$.BinaryExpr.op.NotEq",
        "$.BinaryExpr.op.Gt",
        "$.BinaryExpr.op.GtEq",
        "$.BinaryExpr.op.Lt",
        "$.BinaryExpr.op.LtEq",
        "$.Function.function.Boolean.AllHorizontal",
        "$.Function.function.Boolean.Not",
        "$.Function.function.Boolean.IsNull",
        "$.Function.function.Boolean.IsNotNull",
        "$.Function.function.Boolean.IsNan",
        "$.Function.function.Boolean.IsNotNan",
        "$.Function.function.Boolean.IsInfinite",
        "$.Function.function.Boolean.IsFinite",
        "$.Function.function.Boolean.IsIn",
        "$.Function.function.Coalesce",
        "$.Function.function.FillNull",
        "$.Function.function.FillNullWithStrategy",
        "$.Function.function.StringExpr.Uppercase",
        "$.Function.function.StringExpr.Lowercase",
        "$.Function.function.StringExpr.StartsWith",
        "$.Function.function.StringExpr.EndsWith",
        "$.Function.function.StringExpr.Contains",
        "$.Literal..Int64",
        "$.Literal..Float64",
        "$.Literal..String",
        "$.Literal..Date",
        "$.Literal..DateTime",
        "$.Literal..List",
        "$.Ternary",
    }
    assert expected_paths.issubset(compiler.parser.PARSERS.keys())
    # `Expr.drop_nulls()` is intentionally unregistered so it parses as `Unsupported`.
    assert "$.Function.function.DropNulls" not in compiler.parser.PARSERS

    # Unmatched JSON paths dispatch to an Unsupported IR leaf record
    assert compiler.parser.dispatch_parser({"UnknownNode": 123}) == (
        "Leaf",
        compiler.ir.Unsupported(),
        (),
    )
    assert compiler.json_to_ir({"UnknownNode": 123}) == compiler.ir.Unsupported()

    # Duplicate path registration raises ValueError
    with pytest.raises(ValueError, match="Duplicate parser registration"):
        compiler.parser.register_parser("$.Column")(lambda x: compiler.ir.Unsupported())

    # Strict type boundary checks (preventing str()/bool()/int(bool) coercion bugs)
    assert compiler.parser.base.parse_column_expr(None) == (
        "Leaf",
        compiler.ir.Unsupported(),
        (),
    )
    assert compiler.parser.base.parse_column_expr({"name": "a"}) == (
        "Leaf",
        compiler.ir.Unsupported(),
        (),
    )
    assert (
        compiler.parser.boolean.parse_bool_literal("false") == compiler.ir.Unsupported()
    )
    assert compiler.parser.numeric.parse_int_literal(True) == compiler.ir.Unsupported()
    assert (
        compiler.parser.numeric.parse_float_literal(False) == compiler.ir.Unsupported()
    )
    assert (
        compiler.parser.temporal.parse_date_literal(True) == compiler.ir.Unsupported()
    )
    assert (
        compiler.parser.string.parse_string_literal(None) == compiler.ir.Unsupported()
    )

    # Unit-string Null variant and multi-arg unary function rejection
    assert compiler.json_to_ir({"Literal": "Null"}) == compiler.ir.NullLiteral()
    assert compiler.parser.boolean.parse_not(
        "Not",
        {"input": [{"Column": "a"}, {"Column": "b"}], "function": {"Boolean": "Not"}},
    ) == ("Leaf", compiler.ir.Unsupported(), ())


def test_json_to_ir_partial_ast_degradation_preserves_shallow_and_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    monkeypatch.setattr(compiler.parser, "MAX_AST_NODES", 7)
    oversized_and_json = {
        "BinaryExpr": {
            "left": {
                "BinaryExpr": {
                    "left": {"Column": "_PARTITIONDATE"},
                    "op": "Eq",
                    "right": {"Literal": {"Date": 19723}},
                }
            },
            "op": "And",
            "right": {
                "BinaryExpr": {
                    "left": {
                        "BinaryExpr": {
                            "left": {"Column": "x"},
                            "op": "Eq",
                            "right": {"Literal": {"Int64": 1}},
                        }
                    },
                    "op": "Or",
                    "right": {
                        "BinaryExpr": {
                            "left": {"Column": "y"},
                            "op": "Eq",
                            "right": {"Literal": {"Int64": 2}},
                        }
                    },
                }
            },
        }
    }

    # Act
    ir_tree = compiler.json_to_ir(oversized_and_json)
    sql = compiler.ir_to_sql(ir_tree)

    # Assert
    assert sql == "(`_PARTITIONDATE` = DATE(TIMESTAMP_SECONDS(19723 * 86400)))"


def test_parse_int_and_date_literals_reject_float_truncation() -> None:
    # Arrange
    float_int_input = 3.9
    float_date_input = 10.5
    float_ticks_input = 100.5

    # Act
    int_ir = compiler.parser.numeric.parse_int_literal(float_int_input)
    date_ir = compiler.parser.temporal.parse_date_literal(float_date_input)

    # Assert
    assert int_ir == compiler.ir.Unsupported()
    assert date_ir == compiler.ir.Unsupported()
    with pytest.raises(TypeError, match="Invalid timestamp tick count type"):
        compiler.parser.temporal.parse_ticks_and_unit(float_ticks_input, "Microseconds")


def test_parse_int_literal_enforces_bigquery_int64_bounds() -> None:
    # Arrange
    max_int64 = (1 << 63) - 1
    overflow_uint64 = 1 << 63
    underflow_int128 = -(1 << 63) - 1
    overflow_series_expr = pl.col("id").is_in(
        pl.Series([1, overflow_uint64], dtype=pl.UInt64)
    )

    # Act
    valid_max_ir = compiler.parser.numeric.parse_int_literal(max_int64)
    overflow_ir = compiler.parser.numeric.parse_int_literal(overflow_uint64)
    underflow_ir = compiler.parser.numeric.parse_int_literal(underflow_int128)
    series_sql = predicate_to_row_restriction(
        overflow_series_expr, bq_types=_DEFAULT_BQ_TYPES
    )

    # Assert
    assert valid_max_ir == compiler.ir.IntLiteral(max_int64)
    assert overflow_ir == compiler.ir.Unsupported()
    assert underflow_ir == compiler.ir.Unsupported()
    assert series_sql == ""


def test_parse_temporal_literals_enforce_bigquery_date_and_timestamp_bounds() -> None:
    # Arrange
    ipc_buf = io.BytesIO()
    pl.Series("d", [-800_000], dtype=pl.Int32).cast(
        pl.Date
    ).to_frame().write_ipc_stream(ipc_buf)
    out_of_range_date_ipc = ipc_buf.getvalue()

    # Act
    scalar_date_ir = compiler.parser.temporal.parse_date_literal(3_000_000)
    ipc_date_ir = compiler.parser.list_.parse_ipc_series_to_list_literal(
        out_of_range_date_ipc
    )

    # Assert
    assert scalar_date_ir == compiler.ir.Unsupported()
    assert ipc_date_ir == compiler.ir.Unsupported()
    with pytest.raises(
        ValueError, match="Timestamp microseconds out of BigQuery bounds"
    ):
        compiler.parser.temporal.parse_ticks_and_unit(
            300_000_000_000_000_000, "Microseconds"
        )
    with pytest.raises(
        ValueError, match="Timestamp milliseconds out of BigQuery bounds"
    ):
        compiler.parser.temporal.parse_ticks_and_unit(
            300_000_000_000_000, "Milliseconds"
        )
    with pytest.raises(
        ValueError, match="Timestamp nanoseconds out of BigQuery bounds"
    ):
        compiler.parser.temporal.parse_ticks_and_unit(
            300_000_000_000_000_000_000, "Nanoseconds"
        )


def test_parse_is_in_and_contains_validate_unit_and_boolean_options() -> None:
    # Arrange
    binary_inputs = [{"Column": "a"}, {"Literal": {"List": [{"Int64": 1}]}}]
    string_inputs = [{"Column": "a"}, {"Literal": {"String": "x"}}]

    # Act
    unit_isin = compiler.parser.list_.parse_is_in_function("IsIn", binary_inputs)
    bool_false_isin = compiler.parser.list_.parse_is_in_function(False, binary_inputs)
    bool_true_isin = compiler.parser.list_.parse_is_in_function(True, binary_inputs)
    invalid_spec_isin = compiler.parser.list_.parse_is_in_function(
        "InvalidSpec", binary_inputs
    )
    non_bool_opt_isin = compiler.parser.list_.parse_is_in_function(
        {"nulls_equal": "false"}, binary_inputs
    )
    non_bool_contains = compiler.parser.string.parse_contains(
        {"literal": "false"}, string_inputs
    )
    invalid_spec_contains = compiler.parser.string.parse_contains(
        "InvalidContainsSpec", string_inputs
    )
    wrong_arity_contains = compiler.parser.string.parse_contains(
        {"literal": True}, [{"Column": "a"}]
    )

    # Assert
    assert isinstance(unit_isin, compiler.parser.base.ParseRecord)
    assert unit_isin.kind == "Binary"
    assert bool_false_isin.kind == "Binary"
    assert bool_true_isin == compiler.parser.base.UNSUPPORTED_RECORD
    assert invalid_spec_isin == compiler.parser.base.UNSUPPORTED_RECORD
    assert non_bool_opt_isin == compiler.parser.base.UNSUPPORTED_RECORD
    assert non_bool_contains == compiler.parser.base.UNSUPPORTED_RECORD
    assert invalid_spec_contains == compiler.parser.base.UNSUPPORTED_RECORD
    assert wrong_arity_contains == compiler.parser.base.UNSUPPORTED_RECORD


def test_trie_wrapper_unwrapping_enforces_unified_depth_and_record_contract() -> None:
    # Arrange
    wrapped_literal = {"Dyn": {"Scalar": {"dtype": "Int64", "value": {"Int64": 7}}}}
    deep_wrapped: dict[str, Any] = {"Int64": 1}
    for _ in range(compiler.parser.base.MAX_TRIE_DEPTH + 2):
        deep_wrapped = {"Dyn": {"CustomWrapper": deep_wrapped}}
    deep_dyn_only: dict[str, Any] = {"Int64": 1}
    for _ in range(compiler.parser.base.MAX_TRIE_DEPTH + 2):
        deep_dyn_only = {"Dyn": deep_dyn_only}

    # Act
    unwrapped = compiler.parser.base.unwrap_literal_json(wrapped_literal)
    unwrapped_deep = compiler.parser.base.unwrap_literal_json(deep_dyn_only)
    deep_ir = compiler.json_to_ir({"Literal": deep_wrapped})
    deep_dyn_ir = compiler.json_to_ir({"Literal": deep_dyn_only})
    unknown_unit_ir = compiler.json_to_ir({"Literal": "UnknownUnitLiteral"})
    fallback_record = compiler.parser.base._invoke_matched_parser(
        lambda _x: "not-a-record",  # type: ignore[arg-type,return-value]
        1,
        {},
    )

    # Assert
    assert unwrapped == {"Int64": 7}
    assert unwrapped_deep is None
    assert deep_ir == compiler.ir.Unsupported()
    assert deep_dyn_ir == compiler.ir.Unsupported()
    assert unknown_unit_ir == compiler.ir.Unsupported()
    assert fallback_record == compiler.parser.base.UNSUPPORTED_RECORD


@pytest.mark.parametrize(
    "expr_json",
    [
        pytest.param(
            {
                "BinaryExpr": {
                    "left": {"Column": "a"},
                    "op": {"Eq": {"null_equals": True}},
                    "right": {"Literal": {"Int64": 1}},
                }
            },
            id="parameterized_binary_op_eq",
        ),
        pytest.param(
            {
                "Function": {
                    "input": [{"Column": "a"}, {"Literal": {"String": "pre"}}],
                    "function": {"StringExpr": {"StartsWith": {"ignore_case": True}}},
                }
            },
            id="parameterized_function_starts_with",
        ),
    ],
)
def test_unit_operator_and_function_dispatch_rejects_parameterized_specs(
    expr_json: dict[str, Any],
) -> None:
    # Arrange
    expected_ir = compiler.ir.Unsupported()

    # Act
    actual_ir = compiler.json_to_ir(expr_json)

    # Assert
    assert actual_ir == expected_ir


@pytest.mark.parametrize(
    ("parser_fn", "spec", "inputs"),
    [
        pytest.param(
            compiler.parser.list_.parse_is_in_function,
            {"null_equals": True},
            [{"Column": "a"}, {"Literal": {"List": [{"Int64": 1}]}}],
            id="is_in_unknown_option_key",
        ),
        pytest.param(
            compiler.parser.string.parse_contains,
            {"literal": True, "ignore_case": True},
            [{"Column": "a"}, {"Literal": {"String": "x"}}],
            id="contains_unknown_option_key",
        ),
    ],
)
def test_is_in_and_contains_reject_unknown_option_keys(
    parser_fn: Any,
    spec: dict[str, Any],
    inputs: list[dict[str, Any]],
) -> None:
    # Arrange
    expected_record = compiler.parser.base.UNSUPPORTED_RECORD

    # Act
    actual_record = parser_fn(spec, inputs)

    # Assert
    assert actual_record == expected_record


@pytest.mark.parametrize(
    "raw_value",
    [
        pytest.param("1e500", id="positive_string_overflow"),
        pytest.param("-1e500", id="negative_string_overflow"),
        pytest.param(10**400, id="integer_overflow"),
        pytest.param(b"1.5", id="bytes_input"),
    ],
)
def test_parse_float_literal_rejects_finite_overflow_to_infinity(
    raw_value: Any,
) -> None:
    # Arrange
    expected_ir = compiler.ir.Unsupported()

    # Act
    actual_ir = compiler.parser.numeric.parse_float_literal(raw_value)

    # Assert
    assert actual_ir == expected_ir


@pytest.mark.parametrize(
    "tz_raw",
    [
        pytest.param("", id="empty_string"),
        pytest.param("   ", id="whitespace_string"),
        pytest.param({"inner": ""}, id="nested_empty_string"),
    ],
)
def test_parse_timezone_normalizes_empty_strings_to_naive_datetime(
    tz_raw: Any,
) -> None:
    # Arrange
    datetime_literal_json = {"DateTime": [1000, "Microseconds", tz_raw]}

    # Act
    parsed_tz = compiler.parser.temporal.parse_timezone(tz_raw)
    sql = _json_literal_to_sql(datetime_literal_json)

    # Assert
    assert parsed_tz is None
    assert sql == "DATETIME(TIMESTAMP_MICROS(1000))"


@pytest.mark.parametrize(
    "list_elements",
    [
        pytest.param(
            [{"Int64": 1}, {"String": "two"}],
            id="mixed_int_and_string",
        ),
        pytest.param(
            [
                {"DateTime": [1000, "Microseconds", "UTC"]},
                {"DateTime": [1000, "Microseconds", None]},
            ],
            id="mixed_aware_and_naive_datetime",
        ),
        pytest.param(
            [{"Float64": "nan"}],
            id="nan_float_element",
        ),
    ],
)
def test_parse_list_literal_rejects_heterogeneous_and_nan_elements(
    list_elements: list[dict[str, Any]],
) -> None:
    # Arrange
    expected_ir = compiler.ir.Unsupported()

    # Act
    actual_ir = compiler.json_to_ir({"Literal": {"List": list_elements}})

    # Assert
    assert actual_ir == expected_ir


def test_nested_list_literal_avoids_recursion_and_enforces_leaf_fanout_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    nested_list: dict[str, Any] = {"Int64": 1}
    for _ in range(1500):
        nested_list = {"List": [nested_list]}
    monkeypatch.setattr(compiler.parser, "MAX_AST_NODES", 5)
    fanout_list_expr = {
        "BinaryExpr": {
            "left": {"Column": "a"},
            "op": "Eq",
            "right": {"Literal": {"List": [{"Int64": i} for i in range(10)]}},
        }
    }

    # Act
    nested_ir = compiler.json_to_ir({"Literal": nested_list})
    fanout_ir = compiler.json_to_ir(fanout_list_expr)

    # Assert
    assert isinstance(nested_ir, compiler.ir.Unsupported)
    assert fanout_ir == compiler.ir.Eq(
        left=compiler.ir.Column("a"),
        right=compiler.ir.Unsupported(),
    )


def test_contains_strict_false_and_direct_unit_parser_reject_parameterized_specs() -> (
    None
):
    # Arrange
    non_strict_regex_expr = pl.col("name").str.contains("[invalid", strict=False)

    # Act
    non_strict_sql = predicate_to_row_restriction(
        non_strict_regex_expr, bq_types=_DEFAULT_BQ_TYPES
    )
    direct_not_record = compiler.parser.boolean.parse_not(
        {"unexpected": True}, [{"Column": "a"}]
    )
    direct_eq_record = compiler.parser.comparison.parse_eq(
        {"null_equals": True},
        {"left": {"Column": "a"}, "right": {"Literal": {"Int64": 1}}},
    )

    # Assert
    assert non_strict_sql == ""
    assert direct_not_record == compiler.parser.base.UNSUPPORTED_RECORD
    assert direct_eq_record == compiler.parser.base.UNSUPPORTED_RECORD


def test_parser_dispatch_rejects_multi_key_enum_envelopes_and_isolates_parser_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    multi_key_domain_expr = {
        "Function": {
            "input": [{"Column": "a"}, {"Literal": {"String": "x"}}],
            "function": {
                "StringExpr": {"Contains": {"literal": True, "strict": True}},
                "Boolean": "Not",
            },
        }
    }
    multi_key_variant_expr = {
        "Function": {
            "input": [{"Column": "a"}, {"Literal": {"String": "x"}}],
            "function": {
                "StringExpr": {
                    "Contains": {"literal": True, "strict": True},
                    "StartsWith": None,
                }
            },
        }
    }
    dispatched_nodes: list[Any] = []
    orig_dispatch = compiler.parser.dispatch_parser

    def spy_dispatch(node: Any) -> Any:
        dispatched_nodes.append(node)
        return orig_dispatch(node)

    monkeypatch.setattr(compiler.parser, "dispatch_parser", spy_dispatch)
    monkeypatch.setattr(compiler.parser, "MAX_AST_NODES", 4)
    budget_exceeded_list_expr = {
        "BinaryExpr": {
            "left": {"Column": "a"},
            "op": "Eq",
            "right": {"Literal": {"List": [{"Int64": i} for i in range(50)]}},
        }
    }

    # Act
    domain_ir = compiler.json_to_ir(multi_key_domain_expr)
    variant_ir = compiler.json_to_ir(multi_key_variant_expr)
    direct_contains_record = compiler.parser.string.parse_contains(
        {"literal": True, "strict": True},
        multi_key_variant_expr,
    )
    isolated_record = compiler.parser.base._invoke_matched_parser(
        lambda _x: (_ for _ in ()).throw(RuntimeError("parser boom")),
        1,
        {},
    )
    dispatched_nodes.clear()
    budget_ir = compiler.json_to_ir(budget_exceeded_list_expr)

    # Assert
    assert domain_ir == compiler.ir.Unsupported()
    assert variant_ir == compiler.ir.Unsupported()
    assert direct_contains_record == compiler.parser.base.UNSUPPORTED_RECORD
    assert isolated_record == compiler.parser.base.UNSUPPORTED_RECORD
    assert budget_ir == compiler.ir.Eq(
        left=compiler.ir.Column("a"),
        right=compiler.ir.Unsupported(),
    )
    assert len(dispatched_nodes) == 3


def test_compiled_trie_envelope_and_constructor_resilience_boundaries() -> None:
    # Arrange
    non_transparent_decimal_literal = {"Literal": {"Decimal": {"Int128": 42}}}
    non_transparent_duration_literal = {"Literal": {"Duration": {"Int64": 100}}}
    function_with_unknown_modifier = {
        "Function": {
            "input": [{"Column": "a"}],
            "function": {"Boolean": "Not"},
            "options": {"collect_groups": "ApplyFlat"},
        }
    }
    binary_with_unknown_modifier = {
        "BinaryExpr": {
            "left": {"Column": "a"},
            "op": "Eq",
            "right": {"Literal": {"Int64": 1}},
            "flags": {"null_propagate": False},
        }
    }

    # Act
    decimal_ir = compiler.json_to_ir(non_transparent_decimal_literal)
    duration_ir = compiler.json_to_ir(non_transparent_duration_literal)
    func_mod_ir = compiler.json_to_ir(function_with_unknown_modifier)
    bin_mod_ir = compiler.json_to_ir(binary_with_unknown_modifier)
    wrong_arity_record = compiler.parser.base._invoke_matched_parser(
        lambda _x: compiler.parser.base.ParseRecord(
            "Unary", compiler.ir.Not, ({"Column": "a"}, {"Column": "b"})
        ),
        1,
        {},
    )
    non_callable_record = compiler.parser.base._invoke_matched_parser(
        lambda _x: compiler.parser.base.ParseRecord(
            "Unary", "not-a-callable", ({"Column": "a"},)
        ),
        1,
        {},
    )

    # Assert
    assert decimal_ir == compiler.ir.Unsupported()
    assert duration_ir == compiler.ir.Unsupported()
    assert func_mod_ir == compiler.ir.Unsupported()
    assert bin_mod_ir == compiler.ir.Unsupported()
    assert wrong_arity_record == compiler.parser.base.UNSUPPORTED_RECORD
    assert non_callable_record == compiler.parser.base.UNSUPPORTED_RECORD


def test_trie_depth_guard_attribute_error_isolation_and_deep_function_envelope() -> (
    None
):
    # Arrange
    over_depth_path = "$" + ".seg" * (compiler.parser.base.MAX_TRIE_DEPTH + 1)
    deep_unit_func_envelope = {
        "Function": {
            "input": [{"Column": "a"}],
            "function": {"Category": {"SubCategory": {"LeafOp": None}}},
        }
    }
    child_view = compiler.parser.list_._LiteralChildView([{"Int64": 1}, {"Int64": 2}])

    # Act
    attr_err_record = compiler.parser.base._invoke_matched_parser(
        lambda _x: (_ for _ in ()).throw(AttributeError("unexpected missing attr")),
        1,
        {},
    )
    deep_inputs = compiler.parser.base.extract_function_inputs(
        deep_unit_func_envelope, require_unit_leaf=True
    )
    negative_first_ipc = compiler.parser.list_._try_extract_ipc_bytes([-1, 0, 1])
    iterated_children = list(child_view)

    # Assert
    with pytest.raises(ValueError, match="exceeds MAX_TRIE_DEPTH"):
        compiler.parser.parse_json_path(over_depth_path)
    assert attr_err_record == compiler.parser.base.UNSUPPORTED_RECORD
    assert deep_inputs == [{"Column": "a"}]
    assert negative_first_ipc is None
    assert iterated_children == [{"Literal": {"Int64": 1}}, {"Literal": {"Int64": 2}}]


def test_trie_inner_wrapper_unwrapping_and_architecture_decoupling() -> None:
    # Arrange
    inner_wrapped_int = {"Literal": {"Int64": {"Scalar": 42}}}
    non_bool_scalar_options_envelope = {
        "Function": {
            "input": [{"Column": "x"}],
            "function": {"Round": {"decimals": 2}},
        }
    }
    nested_dict_options_envelope = {
        "Function": {
            "input": [{"Column": "x"}],
            "function": {"Round": {"decimals": {"nested": 2}}},
        }
    }
    list_record = compiler.parser.base.ParseRecord(
        "Leaf",
        compiler.ir.ListLiteral(
            values=(compiler.ir.IntLiteral(1), compiler.ir.IntLiteral(2))
        ),
        (),
    )

    def parser_with_optional_param(val: Any, strict: bool = True) -> Any:
        return (val, strict)

    def parser_with_expr_json_default(val: Any, expr_json: Any = None) -> Any:
        return (val, expr_json)

    # Act
    unwrapped_ir = compiler.json_to_ir(inner_wrapped_int)
    scalar_opt_inputs = compiler.parser.base.extract_function_inputs(
        non_bool_scalar_options_envelope
    )
    nested_opt_inputs = compiler.parser.base.extract_function_inputs(
        nested_dict_options_envelope
    )
    accepts_optional = compiler.parser.base._accepts_second_positional_arg(
        parser_with_optional_param
    )
    accepts_named_context = compiler.parser.base._accepts_second_positional_arg(
        parser_with_expr_json_default
    )
    fanout = compiler.parser.base.record_leaf_fanout(list_record)

    # Assert
    assert unwrapped_ir == compiler.ir.IntLiteral(value=42)
    assert scalar_opt_inputs == [{"Column": "x"}]
    assert nested_opt_inputs is None
    assert accepts_optional is False
    assert accepts_named_context is True
    assert fanout == 2


@pytest.mark.parametrize(
    ("input_ir", "expected_ir"),
    [
        pytest.param(
            compiler.ir.Not(
                expr=compiler.ir.Or(
                    left=compiler.ir.Eq(
                        left=compiler.ir.Column("a"), right=compiler.ir.IntLiteral(1)
                    ),
                    right=compiler.ir.Eq(
                        left=compiler.ir.Column("b"), right=compiler.ir.IntLiteral(2)
                    ),
                )
            ),
            compiler.ir.And(
                left=compiler.ir.Not(
                    expr=compiler.ir.Eq(
                        left=compiler.ir.Column("a"), right=compiler.ir.IntLiteral(1)
                    )
                ),
                right=compiler.ir.Not(
                    expr=compiler.ir.Eq(
                        left=compiler.ir.Column("b"), right=compiler.ir.IntLiteral(2)
                    )
                ),
            ),
            id="single_not_or",
        ),
        pytest.param(
            compiler.ir.Not(
                expr=compiler.ir.Or(
                    left=compiler.ir.Or(
                        left=compiler.ir.Eq(
                            left=compiler.ir.Column("a"),
                            right=compiler.ir.IntLiteral(1),
                        ),
                        right=compiler.ir.Eq(
                            left=compiler.ir.Column("b"),
                            right=compiler.ir.IntLiteral(2),
                        ),
                    ),
                    right=compiler.ir.Eq(
                        left=compiler.ir.Column("c"), right=compiler.ir.IntLiteral(3)
                    ),
                )
            ),
            compiler.ir.And(
                left=compiler.ir.And(
                    left=compiler.ir.Not(
                        expr=compiler.ir.Eq(
                            left=compiler.ir.Column("a"),
                            right=compiler.ir.IntLiteral(1),
                        )
                    ),
                    right=compiler.ir.Not(
                        expr=compiler.ir.Eq(
                            left=compiler.ir.Column("b"),
                            right=compiler.ir.IntLiteral(2),
                        )
                    ),
                ),
                right=compiler.ir.Not(
                    expr=compiler.ir.Eq(
                        left=compiler.ir.Column("c"), right=compiler.ir.IntLiteral(3)
                    )
                ),
            ),
            id="nested_not_or",
        ),
        pytest.param(
            compiler.ir.Not(
                expr=compiler.ir.And(
                    left=compiler.ir.Eq(
                        left=compiler.ir.Column("a"), right=compiler.ir.IntLiteral(1)
                    ),
                    right=compiler.ir.Eq(
                        left=compiler.ir.Column("b"), right=compiler.ir.IntLiteral(2)
                    ),
                )
            ),
            compiler.ir.Not(
                expr=compiler.ir.And(
                    left=compiler.ir.Eq(
                        left=compiler.ir.Column("a"), right=compiler.ir.IntLiteral(1)
                    ),
                    right=compiler.ir.Eq(
                        left=compiler.ir.Column("b"), right=compiler.ir.IntLiteral(2)
                    ),
                )
            ),
            id="not_and_unchanged",
        ),
    ],
)
def test_rewrite_ir_applies_de_morgan_law(
    input_ir: compiler.ir.Expr,
    expected_ir: compiler.ir.Expr,
) -> None:
    # Arrange & Act
    actual_ir = compiler.rewrite_ir(input_ir)

    # Assert
    assert actual_ir == expected_ir


@pytest.mark.parametrize(
    ("expr", "expected_sql"),
    [
        pytest.param(
            ~((pl.col("a") == 1) | (pl.col("b") == 2)),
            "((NOT (`a` = 1)) AND (NOT (`b` = 2)))",
            id="both_branches_supported",
        ),
        pytest.param(
            ~((pl.col("a") == 1) | (unsupported(pl.col("b")) > 0.5)),
            "(NOT (`a` = 1))",
            id="right_branch_unsupported",
        ),
        pytest.param(
            ~((unsupported(pl.col("a")) > 0.5) | (pl.col("b") == 2)),
            "(NOT (`b` = 2))",
            id="left_branch_unsupported",
        ),
        pytest.param(
            ~(
                (pl.col("a") == 1)
                | (unsupported(pl.col("b")) > 0.5)
                | (pl.col("c") == 3)
            ),
            "((NOT (`a` = 1)) AND (NOT (`c` = 3)))",
            id="nested_or_with_middle_branch_unsupported",
        ),
    ],
)
def test_de_morgan_rewriter_preserves_pushdown_for_supported_branches(
    expr: pl.Expr,
    expected_sql: str,
) -> None:
    # Arrange & Act
    actual_sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert actual_sql == expected_sql


def test_rewriter_deep_expression_avoids_stack_overflow() -> None:
    # Arrange
    curr: compiler.ir.Expr = compiler.ir.Eq(
        left=compiler.ir.Column("x"),
        right=compiler.ir.IntLiteral(0),
    )
    depth = 2500
    for i in range(1, depth):
        right_leaf = compiler.ir.Eq(
            left=compiler.ir.Column("x"),
            right=compiler.ir.IntLiteral(i),
        )
        curr = compiler.ir.Or(left=curr, right=right_leaf)
    deep_not_or = compiler.ir.Not(expr=curr)

    # Act
    rewritten = compiler.rewrite_ir(deep_not_or)
    sql_result = compiler.ir_to_sql(rewritten)

    # Assert
    assert isinstance(rewritten, compiler.ir.And)
    assert isinstance(rewritten.right, compiler.ir.Not)
    assert sql_result is not None
    assert sql_result.endswith(f"AND (NOT (`x` = {depth - 1})))")


@pytest.mark.parametrize(
    ("node", "new_children", "expected_node", "expect_same_identity"),
    [
        pytest.param(
            col_a := compiler.ir.Column("a"),
            (),
            col_a,
            True,
            id="leaf_unchanged",
        ),
        pytest.param(
            not_a := compiler.ir.Not(expr=col_a),
            (col_a,),
            not_a,
            True,
            id="unary_same_child_identity",
        ),
        pytest.param(
            not_a,
            (col_b := compiler.ir.Column("b"),),
            compiler.ir.Not(expr=col_b),
            False,
            id="unary_new_child",
        ),
        pytest.param(
            and_ab := compiler.ir.And(left=col_a, right=col_b),
            (col_a, col_b),
            and_ab,
            True,
            id="binary_same_children_identity",
        ),
        pytest.param(
            and_ab,
            (col_b, col_a),
            compiler.ir.And(left=col_b, right=col_a),
            False,
            id="binary_new_children",
        ),
        pytest.param(
            coalesce_ab := compiler.ir.Coalesce(operands=(col_a, col_b)),
            (col_a, col_b),
            coalesce_ab,
            True,
            id="variadic_same_operands_identity",
        ),
        pytest.param(
            coalesce_ab,
            (col_b, col_a),
            compiler.ir.Coalesce(operands=(col_b, col_a)),
            False,
            id="variadic_new_operands",
        ),
        pytest.param(
            ternary_abc := compiler.ir.Ternary(
                predicate=col_a,
                truthy=col_b,
                falsy=(col_c := compiler.ir.Column("c")),
            ),
            (col_a, col_b, col_c),
            ternary_abc,
            True,
            id="ternary_same_children_identity",
        ),
        pytest.param(
            ternary_abc,
            (col_c, col_b, col_a),
            compiler.ir.Ternary(predicate=col_c, truthy=col_b, falsy=col_a),
            False,
            id="ternary_new_children",
        ),
        pytest.param(
            unsupported_ab := compiler.ir.Unsupported(operands=(col_a, col_b)),
            (col_a, col_b),
            unsupported_ab,
            True,
            id="unsupported_same_operands_identity",
        ),
        pytest.param(
            unsupported_ab,
            (col_b,),
            compiler.ir.Unsupported(operands=(col_b,)),
            False,
            id="unsupported_new_operands",
        ),
    ],
)
def test_rewriter_replace_children_replaces_or_preserves_identity(
    node: compiler.ir.Expr,
    new_children: tuple[compiler.ir.Expr, ...],
    expected_node: compiler.ir.Expr,
    expect_same_identity: bool,
) -> None:
    # Arrange & Act
    actual_node = compiler.rewriter.base.replace_children(node, new_children)

    # Assert
    assert actual_node == expected_node
    assert (actual_node is node) is expect_same_identity


@pytest.mark.parametrize(
    ("node", "invalid_children", "exc_type", "match"),
    [
        pytest.param(
            compiler.ir.Column("a"),
            (compiler.ir.Column("b"),),
            TypeError,
            "Cannot replace children on leaf",
            id="leaf_with_children",
        ),
        pytest.param(
            compiler.ir.Not(expr=compiler.ir.Column("a")),
            (compiler.ir.Column("a"), compiler.ir.Column("b")),
            ValueError,
            "UnaryExpr requires exactly 1 child",
            id="unary_wrong_arity",
        ),
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.Column("a"), right=compiler.ir.Column("b")
            ),
            (compiler.ir.Column("a"),),
            ValueError,
            "BinaryExpr requires exactly 2 children",
            id="binary_wrong_arity",
        ),
        pytest.param(
            compiler.ir.Coalesce(
                operands=(compiler.ir.Column("a"), compiler.ir.Column("b"))
            ),
            (),
            ValueError,
            "VariadicExpr requires at least 1 child",
            id="variadic_empty_children",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("a"),
                truthy=compiler.ir.Column("b"),
                falsy=compiler.ir.Column("c"),
            ),
            (compiler.ir.Column("a"), compiler.ir.Column("b")),
            ValueError,
            "TernaryExpr requires exactly 3 children",
            id="ternary_wrong_arity",
        ),
    ],
)
def test_rewriter_replace_children_rejects_invalid_arity(
    node: compiler.ir.Expr,
    invalid_children: tuple[compiler.ir.Expr, ...],
    exc_type: type[Exception],
    match: str,
) -> None:
    # Arrange, Act & Assert
    with pytest.raises(exc_type, match=match):
        compiler.rewriter.base.replace_children(node, invalid_children)


@pytest.mark.parametrize(
    ("expr", "expected_sql", "bq_type_overrides"),
    [
        pytest.param(
            pl.coalesce("a", "b") == 1,
            "(COALESCE(`a`, `b`) = 1)",
            None,
            id="two_column_names",
        ),
        pytest.param(
            pl.coalesce(["a", "b"]) == 1,
            "(COALESCE(`a`, `b`) = 1)",
            None,
            id="column_name_list",
        ),
        pytest.param(
            pl.coalesce(pl.col("a"), pl.col("b"), 0) > 10,
            "(COALESCE(`a`, `b`, 0) > 10)",
            None,
            id="columns_with_integer_default",
        ),
        pytest.param(
            pl.coalesce("a") == 1,
            "(COALESCE(`a`) = 1)",
            None,
            id="single_column",
        ),
        pytest.param(
            pl.coalesce(pl.col("flag1"), pl.col("flag2"), False),
            "COALESCE(`flag1`, `flag2`, FALSE)",
            None,
            id="top_level_boolean_coalesce",
        ),
        pytest.param(
            pl.coalesce(
                pl.col("a").str.to_lowercase(),
                pl.col("b").str.to_uppercase(),
                pl.lit("fallback"),
            )
            == "abc",
            "(COALESCE(LOWER(`a`), UPPER(`b`), 'fallback') = 'abc')",
            {"a": BQType.STRING, "b": BQType.STRING},
            id="nested_string_functions_in_coalesce",
        ),
        pytest.param(
            pl.coalesce(pl.coalesce("a", "b"), "c", 0) == 5,
            "(COALESCE(COALESCE(`a`, `b`), `c`, 0) = 5)",
            None,
            id="nested_coalesce",
        ),
        pytest.param(
            (pl.coalesce("a", "b", 0) > 5) & (unsupported(pl.col("c")) == 1),
            "(COALESCE(`a`, `b`, 0) > 5)",
            None,
            id="coalesce_in_conjunction_with_unsupported_sibling",
        ),
        pytest.param(
            pl.coalesce(~((pl.col("a") == 1) | (pl.col("b") == 2)), pl.col("c")),
            "COALESCE(((NOT (`a` = 1)) AND (NOT (`b` = 2))), `c`)",
            {"c": BQType.BOOL},
            id="de_morgan_rewrite_inside_coalesce_operand",
        ),
        pytest.param(
            pl.col("x").is_in(
                pl.coalesce(
                    pl.Series("a", [None, 2, None]),
                    pl.Series("b", [1, None, 3]),
                    eager=True,
                )
            ),
            "(`x` IN (1, 2, 3))",
            None,
            id="eager_coalesce_series_in_is_in",
        ),
    ],
)
def test_coalesce_expression_pushdown(
    expr: pl.Expr,
    expected_sql: str,
    bq_type_overrides: Mapping[str, BQType] | None,
) -> None:
    # Arrange & Act
    bq_types = (
        _DEFAULT_BQ_TYPES
        if bq_type_overrides is None
        else {**_DEFAULT_BQ_TYPES, **bq_type_overrides}
    )
    actual_sql = predicate_to_row_restriction(expr, bq_types=bq_types)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("expr", "expected_sql", "bq_type_overrides"),
    [
        pytest.param(
            pl.coalesce(unsupported(pl.col("a")), pl.col("b")) == 1,
            "",
            None,
            id="unsupported_first_operand",
        ),
        pytest.param(
            pl.coalesce(pl.col("a"), unsupported(pl.col("b"))) == 1,
            "",
            None,
            id="unsupported_second_operand",
        ),
        pytest.param(
            (pl.coalesce(unsupported(pl.col("a")), pl.col("b")) == 1)
            & (pl.col("c") == 2),
            "(`c` = 2)",
            None,
            id="unsupported_coalesce_operand_preserves_sibling_and_branch",
        ),
        pytest.param(
            pl.coalesce(
                (pl.col("a") == 1) & (unsupported(pl.col("b")) == 2),
                pl.col("c") == 3,
            ),
            "",
            None,
            id="inexact_conjunction_operand_degrades_coalesce",
        ),
        pytest.param(
            pl.coalesce(
                ~((pl.col("a") == 1) | (unsupported(pl.col("b")) == 2)),
                pl.col("c") == 3,
            )
            & (pl.col("d") == 4),
            "(`d` = 4)",
            None,
            id="inexact_de_morgan_operand_inside_coalesce_preserves_outer_and",
        ),
        pytest.param(
            pl.coalesce(pl.lit(None), pl.col("a"), pl.lit("default")) == "x",
            "",
            {"a": BQType.STRING},
            id="null_literal_operand",
        ),
        pytest.param(
            pl.coalesce(pl.lit(None), pl.lit(None)) == 1,
            "",
            None,
            id="all_null_literal_operands",
        ),
        pytest.param(
            pl.coalesce(pl.lit([1, 2]), pl.col("a")) == 1,
            "",
            None,
            id="list_literal_operand",
        ),
        pytest.param(
            pl.coalesce(pl.Series("a", [1, 2]), pl.Series("b", [3, 4])) == 1,
            "",
            None,
            id="series_literal_operands",
        ),
    ],
)
def test_coalesce_unsupported_and_degraded_cases(
    expr: pl.Expr,
    expected_sql: str,
    bq_type_overrides: Mapping[str, BQType] | None,
) -> None:
    # Arrange & Act
    bq_types = (
        _DEFAULT_BQ_TYPES
        if bq_type_overrides is None
        else {**_DEFAULT_BQ_TYPES, **bq_type_overrides}
    )
    actual_sql = predicate_to_row_restriction(expr, bq_types=bq_types)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("spec", "expr_json"),
    [
        pytest.param(
            {"unexpected": True},
            {"input": [{"Column": "a"}]},
            id="parameterized_spec",
        ),
        pytest.param(
            "Coalesce",
            {"input": []},
            id="empty_inputs",
        ),
        pytest.param(
            "Coalesce",
            {"input": "not-a-list"},
            id="invalid_inputs_type",
        ),
    ],
)
def test_parse_coalesce_rejects_invalid_inputs(
    spec: Any,
    expr_json: Any,
) -> None:
    # Arrange & Act
    actual = compiler.parser.boolean.parse_coalesce(spec, expr_json)

    # Assert
    assert actual == compiler.parser.base.UNSUPPORTED_RECORD


@pytest.mark.parametrize(
    ("node", "child_results"),
    [
        pytest.param(
            compiler.ir.Coalesce(operands=()),
            [],
            id="empty_operands",
        ),
        pytest.param(
            compiler.ir.Coalesce(
                operands=(
                    compiler.ir.ListLiteral(values=(compiler.ir.IntLiteral(1),)),
                    compiler.ir.Column("a"),
                )
            ),
            [("(1)", True), ("`a`", True)],
            id="list_literal_operand",
        ),
        pytest.param(
            compiler.ir.Coalesce(
                operands=(compiler.ir.NullLiteral(), compiler.ir.Column("a"))
            ),
            [("NULL", True), ("`a`", True)],
            id="null_literal_operand",
        ),
    ],
)
def test_emit_coalesce_sql_rejects_invalid_inputs(
    node: compiler.ir.Coalesce,
    child_results: list[tuple[str | None, bool]],
) -> None:
    # Arrange & Act
    actual = compiler.sql.emit_node_sql(node, child_results)

    # Assert
    assert actual == (None, False)


@pytest.mark.parametrize(
    ("expr", "expected_sql"),
    [
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.col("b") == 2)
            .otherwise(pl.col("c") == 3),
            "IF((`a` = 1), (`b` = 2), (`c` = 3))",
            id="single_when_then_otherwise_boolean",
        ),
        pytest.param(
            pl.when(pl.col("a") > 0).then(10).otherwise(20) == 10,
            "(IF((`a` > 0), 10, 20) = 10)",
            id="single_when_then_otherwise_scalar_comparison",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(None).otherwise(2) == 2,
            "(IF((`a` = 1), NULL, 2) = 2)",
            id="single_when_then_null_otherwise_non_null",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(pl.col("b") == 2),
            "((`a` = 1) AND (`b` = 2))",
            id="single_when_then_without_otherwise",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(pl.lit("yes")) == "yes",
            "(IF((`a` = 1), 'yes', NULL) = 'yes')",
            id="single_when_then_without_otherwise_scalar_comparison",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(10)
            .when(pl.col("b") == 2)
            .then(20)
            .otherwise(30)
            == 20,
            "(CASE WHEN (`a` = 1) THEN 10 WHEN (`b` = 2) THEN 20 ELSE 30 END = 20)",
            id="chained_two_when_then_with_otherwise",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.lit("x"))
            .when(pl.col("b") == 2)
            .then(pl.lit("y"))
            .when(pl.col("c") == 3)
            .then(pl.lit("z"))
            .otherwise(pl.lit("w"))
            == "y",
            "(CASE WHEN (`a` = 1) THEN 'x' WHEN (`b` = 2) THEN 'y' WHEN (`c` = 3) THEN 'z' ELSE 'w' END = 'y')",
            id="chained_three_when_then_with_otherwise",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(True).when(pl.col("b") == 2).then(False),
            "(`a` = 1)",
            id="chained_two_when_then_without_otherwise",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(None)
            .when(pl.col("b") == 2)
            .then(pl.lit("ok"))
            == "ok",
            "(CASE WHEN (`a` = 1) THEN NULL WHEN (`b` = 2) THEN 'ok' END = 'ok')",
            id="chained_when_with_leading_null_branch",
        ),
        pytest.param(
            pl.when(pl.col("a") > 0, pl.col("b") < 10).then(True).otherwise(False),
            "((`a` > 0) AND (`b` < 10))",
            id="when_multiple_positional_predicates",
        ),
        pytest.param(
            pl.when(a=1, b=2).then(True).otherwise(False),
            "((`a` = 1) AND (`b` = 2))",
            id="when_keyword_constraint_predicates",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.when(pl.col("b") == 2).then(True).otherwise(False))
            .otherwise(False),
            "((`a` = 1) AND (`b` = 2))",
            id="nested_when_in_truthy_branch",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.when(pl.col("b") == 2).then(10).otherwise(20))
            .otherwise(30)
            == 10,
            "(IF((`a` = 1), IF((`b` = 2), 10, 20), 30) = 10)",
            id="nested_when_in_truthy_branch_scalar_comparison",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(
                pl.when(pl.col("b") == 2)
                .then(True)
                .when(pl.col("c") == 3)
                .then(False)
                .otherwise(True)
            )
            .otherwise(False),
            "((`a` = 1) AND IF((`b` = 2), TRUE, (NOT COALESCE((`c` = 3), FALSE))))",
            id="nested_chained_when_in_truthy_branch",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(
                pl.when(pl.col("b") == 2)
                .then(10)
                .when(pl.col("c") == 3)
                .then(20)
                .otherwise(30)
            )
            .otherwise(40)
            == 10,
            "(IF((`a` = 1), CASE WHEN (`b` = 2) THEN 10 WHEN (`c` = 3) THEN 20 ELSE 30 END, 40) = 10)",
            id="nested_chained_when_in_truthy_branch_scalar_comparison",
        ),
        pytest.param(
            pl.when(~((pl.col("a") == 1) | (pl.col("b") == 2)))
            .then(True)
            .otherwise(False),
            "((NOT (`a` = 1)) AND (NOT (`b` = 2)))",
            id="when_with_de_morgan_rewritten_predicate",
        ),
        pytest.param(
            (pl.col("keep") == 1)
            & pl.when(unsupported(pl.col("a")) > 0).then(True).otherwise(False),
            "(`keep` = 1)",
            id="and_with_unsupported_when_preserves_supported_branch",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(False).otherwise(True),
            "(NOT COALESCE((`a` = 1), FALSE))",
            id="boolean_when_truthy_false_falsy_true",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(False).otherwise(pl.col("b") == 2),
            "((NOT COALESCE((`a` = 1), FALSE)) AND (`b` = 2))",
            id="boolean_when_truthy_false_falsy_expr",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(pl.col("b") == 2).otherwise(True),
            "IF((`a` = 1), (`b` = 2), TRUE)",
            id="boolean_when_truthy_expr_falsy_true",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(True).otherwise(pl.col("b") == 2),
            "IF((`a` = 1), TRUE, (`b` = 2))",
            id="boolean_when_truthy_true_falsy_expr",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(True).otherwise(True),
            "",
            id="boolean_when_both_branches_true",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(False).otherwise(False),
            "FALSE",
            id="boolean_when_both_branches_false",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(unsupported(pl.col("b")) > 0.5)
            .otherwise(False),
            "(`a` = 1)",
            id="partial_pushdown_unsupported_truthy_with_falsy_false",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(False)
            .otherwise(unsupported(pl.col("b")) > 0.5),
            "(NOT COALESCE((`a` = 1), FALSE))",
            id="partial_pushdown_truthy_false_with_unsupported_falsy",
        ),
        pytest.param(
            pl.when((pl.col("a") == 1) & (unsupported(pl.col("b")) > 0.5))
            .then(True)
            .otherwise(False),
            "(`a` = 1)",
            id="partial_pushdown_relaxed_and_in_predicate",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then((pl.col("b") == 2) & (unsupported(pl.col("c")) > 0.5))
            .otherwise(False),
            "((`a` = 1) AND (`b` = 2))",
            id="partial_pushdown_relaxed_and_in_truthy",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(False)
            .otherwise((pl.col("b") == 2) & (unsupported(pl.col("c")) > 0.5)),
            "((NOT COALESCE((`a` = 1), FALSE)) AND (`b` = 2))",
            id="partial_pushdown_relaxed_and_in_falsy_with_truthy_false",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(True)
            .otherwise((pl.col("b") == 2) & (unsupported(pl.col("c")) > 0.5)),
            "((`a` = 1) OR ((NOT COALESCE((`a` = 1), FALSE)) AND (`b` = 2)))",
            id="partial_pushdown_relaxed_and_in_falsy_disjunction",
        ),
        pytest.param(
            pl.when(~((pl.col("a") == 1) | (unsupported(pl.col("b")) > 0.5)))
            .then(True)
            .otherwise(False),
            "(NOT (`a` = 1))",
            id="partial_pushdown_de_morgan_and_in_predicate",
        ),
        pytest.param(
            pl.when((pl.col("a") == 1) | (unsupported(pl.col("b")) > 0.5))
            .then(False)
            .otherwise(pl.col("c") == 3),
            "((NOT COALESCE((`a` = 1), FALSE)) AND (`c` = 3))",
            id="partial_pushdown_de_morgan_on_negated_when_predicate",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1, unsupported(pl.col("b")) > 0.5)
            .then(True)
            .otherwise(False),
            "(`a` = 1)",
            id="partial_pushdown_all_horizontal_in_predicate",
        ),
        pytest.param(
            pl.when(pl.when(pl.col("a") == 1).then(pl.col("b") == 2).otherwise(False))
            .then(10)
            .otherwise(20)
            == 10,
            "(IF(((`a` = 1) AND (`b` = 2)), 10, 20) = 10)",
            id="boolean_when_inside_scalar_when_predicate",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.when(pl.col("b") == 2).then(False).otherwise(None))
            .otherwise(pl.col("c") == 3),
            "((NOT COALESCE((`a` = 1), FALSE)) AND (`c` = 3))",
            id="nested_falsy_when_in_truthy_branch",
        ),
        pytest.param(
            pl.when((pl.col("a") == 1) & (unsupported(pl.col("x")) > 0))
            .then(pl.col("b") == 2)
            .otherwise(pl.col("c") == 3),
            "(((`a` = 1) AND (`b` = 2)) OR (`c` = 3))",
            id="partial_pushdown_relaxed_and_in_predicate_with_general_branches",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.when(pl.col("b") == 2).then(True).otherwise(True))
            .otherwise(pl.col("c") == 3),
            "IF((`a` = 1), TRUE, (`c` = 3))",
            id="nested_truthy_when_in_truthy_branch",
        ),
        pytest.param(
            pl.coalesce(
                pl.when(pl.col("a") == 1).then(pl.col("b") == 2),
                pl.col("c") == 3,
            ),
            "COALESCE(IF((`a` = 1), (`b` = 2), NULL), (`c` = 3))",
            id="when_without_otherwise_inside_coalesce_not_rewritten",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.col("b") == 2)
            .fill_null(pl.col("c") == 3),
            "IFNULL(IF((`a` = 1), (`b` = 2), NULL), (`c` = 3))",
            id="when_without_otherwise_inside_fill_null_not_rewritten",
        ),
        pytest.param(
            pl.when(
                pl.when(pl.col("a") == 1)
                .then(False)
                .when(pl.col("b") == 2)
                .then(pl.col("c") == 3)
                .otherwise(False)
            )
            .then(True)
            .is_null(),
            "(IF(((NOT COALESCE((`a` = 1), FALSE)) AND ((`b` = 2) AND (`c` = 3))), TRUE, NULL) IS NULL)",
            id="when_with_nested_boolean_when_predicate_inside_is_null_not_rewritten",
        ),
    ],
)
def test_when_then_otherwise_pushdown(expr: pl.Expr, expected_sql: str) -> None:
    # Arrange & Act
    actual_sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(
            pl.when(unsupported(pl.col("a")) > 0.5).then(True).otherwise(False),
            id="unsupported_predicate",
        ),
        pytest.param(
            pl.when(unsupported(pl.col("a")) > 0.5)
            .then(True)
            .otherwise(unsupported(pl.col("b")) > 0.5),
            id="unsupported_predicate_and_falsy",
        ),
        pytest.param(
            pl.when(unsupported(pl.col("a")) > 0.5)
            .then(unsupported(pl.col("b")) > 0.5)
            .otherwise(True),
            id="unsupported_predicate_and_truthy",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(10)
            .when(unsupported(pl.col("b")) > 0.5)
            .then(20)
            .otherwise(30)
            == 10,
            id="unsupported_in_chained_when_predicate",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(10)
            .when(pl.col("b") == 2)
            .then(unsupported(pl.col("c")))
            .otherwise(30)
            == 10,
            id="unsupported_in_chained_when_truthy",
        ),
        pytest.param(
            pl.when((pl.col("a") == 1) & (unsupported(pl.col("b")) > 0.5))
            .then(10)
            .otherwise(20)
            == 10,
            id="partial_relaxed_and_in_scalar_when_predicate",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(10)
            .when((pl.col("b") == 2) & (unsupported(pl.col("c")) > 0.5))
            .then(20)
            .otherwise(30)
            == 10,
            id="partial_relaxed_and_in_chained_scalar_when_predicate",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(None),
            id="all_null_without_otherwise",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(None).otherwise(None),
            id="all_null_with_explicit_null_otherwise",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(None).when(pl.col("b") == 2).then(None),
            id="chained_all_null_branches",
        ),
    ],
)
def test_when_rejects_any_unsupported_or_inexact_descendant(expr: pl.Expr) -> None:
    # Arrange & Act
    actual_sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert actual_sql == ""


@pytest.mark.parametrize(
    ("expr_json", "expected"),
    [
        pytest.param(
            {
                "Ternary": {
                    "predicate": {"Column": "a"},
                    "truthy": {"Column": "b"},
                    "falsy": {"Column": "c"},
                }
            },
            ({"Column": "a"}, {"Column": "b"}, {"Column": "c"}),
            id="valid_ternary_envelope",
        ),
        pytest.param(
            {
                "predicate": {"Column": "a"},
                "truthy": {"Column": "b"},
                "falsy": {"Column": "c"},
            },
            ({"Column": "a"}, {"Column": "b"}, {"Column": "c"}),
            id="valid_ternary_body",
        ),
        pytest.param(
            {"Ternary": {"predicate": {"Column": "a"}}, "extra": 1},
            None,
            id="extra_outer_key",
        ),
        pytest.param(
            {
                "predicate": {"Column": "a"},
                "truthy": {"Column": "b"},
                "falsy": {"Column": "c"},
                "unknown_key": True,
            },
            None,
            id="unknown_body_key",
        ),
        pytest.param(
            {"predicate": {"Column": "a"}, "truthy": {"Column": "b"}},
            None,
            id="missing_falsy_operand",
        ),
        pytest.param(
            "not-a-dict",
            None,
            id="non_dict_input",
        ),
    ],
)
def test_extract_ternary_operands(
    expr_json: Any,
    expected: tuple[Any, Any, Any] | None,
) -> None:
    # Arrange & Act
    actual = compiler.parser.base.extract_ternary_operands(expr_json)

    # Assert
    assert actual == expected


@pytest.mark.parametrize(
    "expr_json",
    [
        pytest.param("not-a-dict", id="non_dict_input"),
        pytest.param(
            {"predicate": {"Column": "a"}, "truthy": {"Column": "b"}},
            id="missing_operand",
        ),
    ],
)
def test_parse_ternary_op_rejects_invalid_envelope(expr_json: Any) -> None:
    # Arrange & Act
    actual = compiler.parser.base.parse_ternary_op(expr_json, compiler.ir.Ternary)

    # Assert
    assert actual == compiler.parser.base.UNSUPPORTED_RECORD


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        pytest.param(
            valid_ternary_record := compiler.parser.base.ParseRecord(
                "Ternary",
                compiler.ir.Ternary,
                ({"Column": "a"}, {"Column": "b"}, {"Column": "c"}),
            ),
            valid_ternary_record,
            id="valid_ternary_record",
        ),
        pytest.param(
            compiler.parser.base.ParseRecord(
                "Ternary",
                compiler.ir.Ternary,
                ({"Column": "a"}, {"Column": "b"}),
            ),
            compiler.parser.base.UNSUPPORTED_RECORD,
            id="wrong_children_count",
        ),
        pytest.param(
            compiler.parser.base.ParseRecord(
                "Ternary",
                "not-callable",  # type: ignore[arg-type]
                ({"Column": "a"}, {"Column": "b"}, {"Column": "c"}),
            ),
            compiler.parser.base.UNSUPPORTED_RECORD,
            id="non_callable_node",
        ),
    ],
)
def test_validate_parse_record_ternary(
    record: compiler.parser.base.ParseRecord,
    expected: compiler.parser.base.ParseRecord,
) -> None:
    # Arrange & Act
    actual = compiler.parser.base._validate_parse_record(record)

    # Assert
    assert actual == expected


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p"),
                truthy=compiler.ir.Column("t"),
                falsy=compiler.ir.Column("f"),
            ),
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p"),
                truthy=compiler.ir.Column("t"),
                falsy=compiler.ir.Column("f"),
            ),
            id="supported_exact_boolean_ternary_not_rewritten",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p"),
                truthy=compiler.ir.Column("t"),
                falsy=compiler.ir.BoolLiteral(False),
            ),
            compiler.ir.And(
                left=compiler.ir.Column("p"),
                right=compiler.ir.Column("t"),
            ),
            id="falsy_branch_false_rewritten_to_and",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p"),
                truthy=compiler.ir.BoolLiteral(False),
                falsy=compiler.ir.Column("f"),
            ),
            compiler.ir.And(
                left=compiler.ir.Not(
                    expr=compiler.ir.Coalesce(
                        operands=(
                            compiler.ir.Column("p"),
                            compiler.ir.BoolLiteral(False),
                        )
                    )
                ),
                right=compiler.ir.Column("f"),
            ),
            id="truthy_branch_false_rewritten_to_null_safe_negated_and",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p"),
                truthy=compiler.ir.Column("t"),
                falsy=compiler.ir.And(
                    left=compiler.ir.Column("f"),
                    right=compiler.ir.Unsupported(),
                ),
            ),
            compiler.ir.Or(
                left=compiler.ir.And(
                    left=compiler.ir.Column("p"),
                    right=compiler.ir.Column("t"),
                ),
                right=compiler.ir.And(
                    left=compiler.ir.Not(
                        expr=compiler.ir.Coalesce(
                            operands=(
                                compiler.ir.Column("p"),
                                compiler.ir.BoolLiteral(False),
                            )
                        )
                    ),
                    right=compiler.ir.And(
                        left=compiler.ir.Column("f"),
                        right=compiler.ir.Unsupported(),
                    ),
                ),
            ),
            id="boolean_ternary_with_unsupported_descendant_rewritten_to_or_of_ands",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.NullLiteral(),
                truthy=compiler.ir.BoolLiteral(True),
                falsy=compiler.ir.BoolLiteral(False),
            ),
            compiler.ir.Ternary(
                predicate=compiler.ir.NullLiteral(),
                truthy=compiler.ir.BoolLiteral(True),
                falsy=compiler.ir.BoolLiteral(False),
            ),
            id="null_predicate_ternary_not_rewritten",
        ),
        pytest.param(
            compiler.ir.Eq(
                left=compiler.ir.Ternary(
                    predicate=compiler.ir.Column("p"),
                    truthy=compiler.ir.IntLiteral(10),
                    falsy=compiler.ir.IntLiteral(20),
                ),
                right=compiler.ir.IntLiteral(10),
            ),
            compiler.ir.Eq(
                left=compiler.ir.Ternary(
                    predicate=compiler.ir.Column("p"),
                    truthy=compiler.ir.IntLiteral(10),
                    falsy=compiler.ir.IntLiteral(20),
                ),
                right=compiler.ir.IntLiteral(10),
            ),
            id="scalar_ternary_inside_comparison_not_rewritten",
        ),
    ],
)
def test_rewrite_boolean_when(
    root: compiler.ir.Expr,
    expected: compiler.ir.Expr,
) -> None:
    # Arrange & Act
    actual = compiler.rewriter.boolean.rewrite_boolean_when(root)

    # Assert
    assert actual == expected


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.BoolLiteral(True),
                right=compiler.ir.Column("p"),
            ),
            compiler.ir.Column("p"),
            id="and_left_true_collapses_to_right",
        ),
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.Column("p"),
                right=compiler.ir.BoolLiteral(True),
            ),
            compiler.ir.Column("p"),
            id="and_right_true_collapses_to_left",
        ),
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.BoolLiteral(False),
                right=compiler.ir.Column("p"),
            ),
            compiler.ir.BoolLiteral(False),
            id="and_left_false_collapses_to_false",
        ),
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.Column("p"),
                right=compiler.ir.NullLiteral(),
            ),
            compiler.ir.And(
                left=compiler.ir.Column("p"),
                right=compiler.ir.NullLiteral(),
            ),
            id="and_right_null_preserved",
        ),
        pytest.param(
            compiler.ir.Or(
                left=compiler.ir.BoolLiteral(True),
                right=compiler.ir.Column("p"),
            ),
            compiler.ir.BoolLiteral(True),
            id="or_left_true_collapses_to_true",
        ),
        pytest.param(
            compiler.ir.Or(
                left=compiler.ir.BoolLiteral(False),
                right=compiler.ir.Column("p"),
            ),
            compiler.ir.Column("p"),
            id="or_left_false_collapses_to_right",
        ),
        pytest.param(
            compiler.ir.Or(
                left=compiler.ir.Column("p"),
                right=compiler.ir.NullLiteral(),
            ),
            compiler.ir.Or(
                left=compiler.ir.Column("p"),
                right=compiler.ir.NullLiteral(),
            ),
            id="or_right_null_preserved",
        ),
        pytest.param(
            compiler.ir.Or(
                left=compiler.ir.And(
                    left=compiler.ir.Column("p"),
                    right=compiler.ir.BoolLiteral(True),
                ),
                right=compiler.ir.And(
                    left=compiler.ir.Not(expr=compiler.ir.Column("p")),
                    right=compiler.ir.BoolLiteral(False),
                ),
            ),
            compiler.ir.Column("p"),
            id="nested_or_of_ands_with_true_false_collapses_to_predicate",
        ),
    ],
)
def test_rewrite_boolean_literals(
    root: compiler.ir.Expr,
    expected: compiler.ir.Expr,
) -> None:
    # Arrange & Act
    actual = compiler.rewriter.boolean.rewrite_boolean_literals(root)

    # Assert
    assert actual == expected


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p1"),
                truthy=compiler.ir.Column("t1"),
                falsy=compiler.ir.Column("f"),
            ),
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p1"),
                truthy=compiler.ir.Column("t1"),
                falsy=compiler.ir.Column("f"),
            ),
            id="single_ternary_unchanged",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p1"),
                truthy=compiler.ir.Column("t1"),
                falsy=compiler.ir.Ternary(
                    predicate=compiler.ir.Column("p2"),
                    truthy=compiler.ir.Column("t2"),
                    falsy=compiler.ir.Column("f"),
                ),
            ),
            compiler.ir.When(
                operands=(
                    compiler.ir.Column("p1"),
                    compiler.ir.Column("t1"),
                    compiler.ir.Column("p2"),
                    compiler.ir.Column("t2"),
                    compiler.ir.Column("f"),
                )
            ),
            id="two_chained_ternary_clauses_collapsed_to_when",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p1"),
                truthy=compiler.ir.Column("t1"),
                falsy=compiler.ir.Ternary(
                    predicate=compiler.ir.Column("p2"),
                    truthy=compiler.ir.Column("t2"),
                    falsy=compiler.ir.Ternary(
                        predicate=compiler.ir.Column("p3"),
                        truthy=compiler.ir.Column("t3"),
                        falsy=compiler.ir.Column("f"),
                    ),
                ),
            ),
            compiler.ir.When(
                operands=(
                    compiler.ir.Column("p1"),
                    compiler.ir.Column("t1"),
                    compiler.ir.Column("p2"),
                    compiler.ir.Column("t2"),
                    compiler.ir.Column("p3"),
                    compiler.ir.Column("t3"),
                    compiler.ir.Column("f"),
                )
            ),
            id="three_chained_ternary_clauses_collapsed_to_when",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p1"),
                truthy=compiler.ir.Ternary(
                    predicate=compiler.ir.Column("p2"),
                    truthy=compiler.ir.Column("t2"),
                    falsy=compiler.ir.Ternary(
                        predicate=compiler.ir.Column("p3"),
                        truthy=compiler.ir.Column("t3"),
                        falsy=compiler.ir.Column("f_inner"),
                    ),
                ),
                falsy=compiler.ir.Column("f_outer"),
            ),
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("p1"),
                truthy=compiler.ir.When(
                    operands=(
                        compiler.ir.Column("p2"),
                        compiler.ir.Column("t2"),
                        compiler.ir.Column("p3"),
                        compiler.ir.Column("t3"),
                        compiler.ir.Column("f_inner"),
                    )
                ),
                falsy=compiler.ir.Column("f_outer"),
            ),
            id="chained_ternary_in_truthy_branch_not_merged_into_outer_ternary",
        ),
    ],
)
def test_rewrite_when_flattens_chained_ternary_nodes(
    root: compiler.ir.Expr,
    expected: compiler.ir.Expr,
) -> None:
    # Arrange & Act
    actual = compiler.rewriter.boolean.rewrite_when(root)

    # Assert
    assert actual == expected


@pytest.mark.parametrize(
    ("children", "expected"),
    [
        pytest.param((), compiler.ir.Unsupported(), id="empty_children"),
        pytest.param(
            (compiler.ir.Column("a"),),
            compiler.ir.Column("a"),
            id="single_child",
        ),
        pytest.param(
            (compiler.ir.Column("a"), compiler.ir.Column("b")),
            compiler.ir.And(
                left=compiler.ir.Column("a"),
                right=compiler.ir.Column("b"),
            ),
            id="two_children",
        ),
    ],
)
def test_construct_all_horizontal(
    children: tuple[compiler.ir.Expr, ...],
    expected: compiler.ir.Expr,
) -> None:
    # Arrange & Act
    actual = compiler.parser.boolean.construct_all_horizontal(children)

    # Assert
    assert actual == expected


@pytest.mark.parametrize(
    ("spec", "expr_json"),
    [
        pytest.param(
            {"unexpected": True},
            {"input": [{"Column": "a"}]},
            id="parameterized_spec",
        ),
        pytest.param(
            "AllHorizontal",
            {"input": []},
            id="empty_inputs",
        ),
        pytest.param(
            "AllHorizontal",
            {"input": "not-a-list"},
            id="invalid_inputs_type",
        ),
    ],
)
def test_parse_all_horizontal_rejects_invalid_inputs(
    spec: Any,
    expr_json: Any,
) -> None:
    # Arrange & Act
    actual = compiler.parser.boolean.parse_all_horizontal(spec, expr_json)

    # Assert
    assert actual == compiler.parser.base.UNSUPPORTED_RECORD


@pytest.mark.parametrize(
    ("node", "child_results"),
    [
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("a"),
                truthy=compiler.ir.Column("b"),
                falsy=compiler.ir.Column("c"),
            ),
            [("`a`", True), ("`b`", True)],
            id="ternary_wrong_child_results_length",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.NullLiteral(),
                truthy=compiler.ir.Column("b"),
                falsy=compiler.ir.Column("c"),
            ),
            [("NULL", True), ("`b`", True), ("`c`", True)],
            id="ternary_null_literal_predicate",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.ListLiteral(values=(compiler.ir.IntLiteral(1),)),
                truthy=compiler.ir.Column("b"),
                falsy=compiler.ir.Column("c"),
            ),
            [("(1)", True), ("`b`", True), ("`c`", True)],
            id="ternary_list_literal_predicate",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("a"),
                truthy=compiler.ir.ListLiteral(values=(compiler.ir.IntLiteral(1),)),
                falsy=compiler.ir.Column("c"),
            ),
            [("`a`", True), ("(1)", True), ("`c`", True)],
            id="ternary_list_literal_truthy",
        ),
        pytest.param(
            compiler.ir.Ternary(
                predicate=compiler.ir.Column("a"),
                truthy=compiler.ir.Column("b"),
                falsy=compiler.ir.ListLiteral(values=(compiler.ir.IntLiteral(1),)),
            ),
            [("`a`", True), ("`b`", True), ("(1)", True)],
            id="ternary_list_literal_falsy",
        ),
        pytest.param(
            compiler.ir.When(
                operands=(compiler.ir.Column("a"), compiler.ir.Column("b"))
            ),
            [("`a`", True), ("`b`", True)],
            id="when_too_few_operands",
        ),
        pytest.param(
            compiler.ir.When(
                operands=(
                    compiler.ir.Column("a"),
                    compiler.ir.Column("b"),
                    compiler.ir.Column("c"),
                    compiler.ir.Column("d"),
                )
            ),
            [("`a`", True), ("`b`", True), ("`c`", True), ("`d`", True)],
            id="when_even_number_of_operands",
        ),
        pytest.param(
            compiler.ir.When(
                operands=(
                    compiler.ir.Column("a"),
                    compiler.ir.Column("b"),
                    compiler.ir.Column("c"),
                )
            ),
            [("`a`", True), ("`b`", True), ("`c`", True), ("`d`", True), ("`e`", True)],
            id="when_mismatched_operands_and_child_results_length",
        ),
        pytest.param(
            compiler.ir.When(
                operands=(
                    compiler.ir.Column("a"),
                    compiler.ir.Column("b"),
                    compiler.ir.NullLiteral(),
                    compiler.ir.Column("d"),
                    compiler.ir.Column("e"),
                )
            ),
            [
                ("`a`", True),
                ("`b`", True),
                ("NULL", True),
                ("`d`", True),
                ("`e`", True),
            ],
            id="when_null_literal_predicate",
        ),
        pytest.param(
            compiler.ir.When(
                operands=(
                    compiler.ir.Column("a"),
                    compiler.ir.ListLiteral(values=(compiler.ir.IntLiteral(1),)),
                    compiler.ir.Column("c"),
                )
            ),
            [("`a`", True), ("(1)", True), ("`c`", True)],
            id="when_list_literal_operand",
        ),
    ],
)
def test_emit_ternary_and_when_sql_rejects_invalid_inputs(
    node: compiler.ir.Ternary | compiler.ir.When,
    child_results: list[tuple[str | None, bool]],
) -> None:
    # Arrange & Act
    actual = compiler.sql.emit_node_sql(node, child_results)

    # Assert
    assert actual == (None, False)


@pytest.mark.parametrize(
    ("expr", "expected_sql", "bq_type_overrides"),
    [
        pytest.param(
            pl.col("a").fill_null(0) == 1,
            "(IFNULL(`a`, 0) = 1)",
            None,
            id="fill_with_int_literal",
        ),
        pytest.param(
            pl.col("a").fill_null("default") == "x",
            "(IFNULL(`a`, 'default') = 'x')",
            {"a": BQType.STRING},
            id="fill_with_string_literal",
        ),
        pytest.param(
            pl.col("a").fill_null(pl.col("b")) > 10,
            "(IFNULL(`a`, `b`) > 10)",
            None,
            id="fill_with_column_expr",
        ),
        pytest.param(
            pl.col("flag").fill_null(False),
            "IFNULL(`flag`, FALSE)",
            None,
            id="top_level_boolean_fill_null",
        ),
        pytest.param(
            pl.col("a").fill_null(strategy="zero") == 0,
            "(IFNULL(`a`, 0) = 0)",
            None,
            id="strategy_zero",
        ),
        pytest.param(
            pl.col("a").fill_null(strategy="one") == 1,
            "(IFNULL(`a`, 1) = 1)",
            None,
            id="strategy_one",
        ),
        pytest.param(
            pl.col("a").str.to_lowercase().fill_null(pl.col("b").str.to_uppercase())
            == "abc",
            "(IFNULL(LOWER(`a`), UPPER(`b`)) = 'abc')",
            {"a": BQType.STRING, "b": BQType.STRING},
            id="nested_string_functions_in_fill_null",
        ),
        pytest.param(
            pl.col("a").fill_null(pl.col("b")).fill_null(0) == 5,
            "(IFNULL(IFNULL(`a`, `b`), 0) = 5)",
            None,
            id="chained_fill_null",
        ),
        pytest.param(
            (pl.col("a").fill_null(0) > 5) & (unsupported(pl.col("c")) == 1),
            "(IFNULL(`a`, 0) > 5)",
            None,
            id="fill_null_in_conjunction_with_unsupported_sibling",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (pl.col("b") == 2))).fill_null(pl.col("c")),
            "IFNULL(((NOT (`a` = 1)) AND (NOT (`b` = 2))), `c`)",
            {"c": BQType.BOOL},
            id="de_morgan_rewrite_inside_fill_null_operand",
        ),
    ],
)
def test_fill_null_expression_pushdown(
    expr: pl.Expr,
    expected_sql: str,
    bq_type_overrides: Mapping[str, BQType] | None,
) -> None:
    # Arrange & Act
    bq_types = (
        _DEFAULT_BQ_TYPES
        if bq_type_overrides is None
        else {**_DEFAULT_BQ_TYPES, **bq_type_overrides}
    )
    actual_sql = predicate_to_row_restriction(expr, bq_types=bq_types)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("expr", "expected_sql"),
    [
        pytest.param(
            pl.col("a").fill_null(strategy="forward") == 1,
            "",
            id="unsupported_strategy_forward",
        ),
        pytest.param(
            pl.col("a").fill_null(strategy="forward", limit=2) == 1,
            "",
            id="unsupported_strategy_forward_with_limit",
        ),
        pytest.param(
            pl.col("a").fill_null(strategy="backward") == 1,
            "",
            id="unsupported_strategy_backward",
        ),
        pytest.param(
            pl.col("a").fill_null(strategy="min") == 1,
            "",
            id="unsupported_strategy_min",
        ),
        pytest.param(
            pl.col("a").fill_null(strategy="max") == 1,
            "",
            id="unsupported_strategy_max",
        ),
        pytest.param(
            pl.col("a").fill_null(strategy="mean") == 1,
            "",
            id="unsupported_strategy_mean",
        ),
        pytest.param(
            unsupported(pl.col("a")).fill_null(0) == 1,
            "",
            id="unsupported_first_operand",
        ),
        pytest.param(
            pl.col("a").fill_null(unsupported(pl.col("b"))) == 1,
            "",
            id="unsupported_second_operand",
        ),
        pytest.param(
            unsupported(pl.col("a")).fill_null(strategy="zero") == 0,
            "",
            id="unsupported_operand_with_strategy_zero",
        ),
        pytest.param(
            (unsupported(pl.col("a")).fill_null(0) == 1) & (pl.col("c") == 2),
            "(`c` = 2)",
            id="unsupported_fill_null_operand_preserves_sibling_and_branch",
        ),
        pytest.param(
            (pl.col("a").fill_null(strategy="forward") == 1) & (pl.col("c") == 2),
            "(`c` = 2)",
            id="unsupported_strategy_preserves_sibling_and_branch",
        ),
        pytest.param(
            ((pl.col("a") == 1) & (unsupported(pl.col("b")) == 2)).fill_null(False),
            "",
            id="inexact_conjunction_first_operand_degrades_fill_null",
        ),
        pytest.param(
            pl.col("flag").fill_null(
                (pl.col("a") == 1) & (unsupported(pl.col("b")) == 2)
            ),
            "",
            id="inexact_conjunction_second_operand_degrades_fill_null",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (unsupported(pl.col("b")) == 2))).fill_null(
                pl.col("c") == 3
            )
            & (pl.col("d") == 4),
            "(`d` = 4)",
            id="inexact_de_morgan_operand_inside_fill_null_preserves_outer_and",
        ),
        pytest.param(
            pl.col("a").fill_null(pl.lit(None)) == 1,
            "",
            id="null_literal_fill_value",
        ),
        pytest.param(
            pl.lit(None).fill_null(1) == 1,
            "",
            id="null_literal_target_expr",
        ),
        pytest.param(
            pl.col("a").fill_null(pl.lit([1, 2])) == 1,
            "",
            id="list_literal_fill_value",
        ),
        pytest.param(
            pl.col("a").fill_null(pl.Series("s", [1, 2])) == 1,
            "",
            id="series_literal_fill_value",
        ),
    ],
)
def test_fill_null_unsupported_and_degraded_cases(
    expr: pl.Expr,
    expected_sql: str,
) -> None:
    # Arrange & Act
    actual_sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("parser_fn", "spec", "expr_json"),
    [
        pytest.param(
            compiler.parser.boolean.parse_fill_null,
            {"unexpected": True},
            {"input": [{"Column": "a"}, {"Literal": {"Int64": 0}}]},
            id="fill_null_parameterized_spec",
        ),
        pytest.param(
            compiler.parser.boolean.parse_fill_null,
            "FillNull",
            {"input": [{"Column": "a"}]},
            id="fill_null_wrong_arity",
        ),
        pytest.param(
            compiler.parser.boolean.parse_fill_null_with_strategy,
            "Min",
            {"input": [{"Column": "a"}]},
            id="strategy_unsupported_name",
        ),
        pytest.param(
            compiler.parser.boolean.parse_fill_null_with_strategy,
            {"Forward": None},
            {"input": [{"Column": "a"}]},
            id="strategy_non_string_spec",
        ),
        pytest.param(
            compiler.parser.boolean.parse_fill_null_with_strategy,
            "Zero",
            {"input": []},
            id="strategy_empty_inputs",
        ),
        pytest.param(
            compiler.parser.boolean.parse_fill_null_with_strategy,
            "One",
            {"input": [{"Column": "a"}, {"Column": "b"}]},
            id="strategy_too_many_inputs",
        ),
    ],
)
def test_parse_fill_null_rejects_invalid_inputs(
    parser_fn: Any,
    spec: Any,
    expr_json: Any,
) -> None:
    # Arrange & Act
    actual = parser_fn(spec, expr_json)

    # Assert
    assert actual == compiler.parser.base.UNSUPPORTED_RECORD


@pytest.mark.parametrize(
    ("expr", "expected_sql"),
    [
        pytest.param(
            pl.col("id").is_null(),
            "(`id` IS NULL)",
            id="column_is_null",
        ),
        pytest.param(
            pl.col("id").is_not_null(),
            "(`id` IS NOT NULL)",
            id="column_is_not_null",
        ),
        pytest.param(
            pl.col("name").str.to_lowercase().is_null(),
            "(LOWER(`name`) IS NULL)",
            id="string_function_is_null",
        ),
        pytest.param(
            pl.col("name").str.to_uppercase().is_not_null(),
            "(UPPER(`name`) IS NOT NULL)",
            id="string_function_is_not_null",
        ),
        pytest.param(
            (pl.col("a") == 1).is_null(),
            "((`a` = 1) IS NULL)",
            id="comparison_is_null",
        ),
        pytest.param(
            (pl.col("a") == 1).is_not_null(),
            "((`a` = 1) IS NOT NULL)",
            id="comparison_is_not_null",
        ),
        pytest.param(
            pl.col("a").is_null() & (unsupported(pl.col("b")) == 1),
            "(`a` IS NULL)",
            id="is_null_in_conjunction_with_unsupported_sibling",
        ),
        pytest.param(
            pl.col("a").is_not_null() & (unsupported(pl.col("b")) == 1),
            "(`a` IS NOT NULL)",
            id="is_not_null_in_conjunction_with_unsupported_sibling",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (pl.col("b") == 2))).is_null(),
            "(((NOT (`a` = 1)) AND (NOT (`b` = 2))) IS NULL)",
            id="de_morgan_rewrite_inside_is_null",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (pl.col("b") == 2))).is_not_null(),
            "(((NOT (`a` = 1)) AND (NOT (`b` = 2))) IS NOT NULL)",
            id="de_morgan_rewrite_inside_is_not_null",
        ),
        pytest.param(
            ((pl.col("flag") == True) & pl.lit(None, dtype=pl.Boolean)).is_null(),
            "(((`flag` = TRUE) AND NULL) IS NULL)",
            id="conjunction_with_boolean_null_literal_inside_is_null",
        ),
        pytest.param(
            ((pl.col("flag") == True) & pl.lit(None, dtype=pl.Boolean)).is_not_null(),
            "(((`flag` = TRUE) AND NULL) IS NOT NULL)",
            id="conjunction_with_boolean_null_literal_inside_is_not_null",
        ),
        pytest.param(
            ((pl.col("flag") == False) | pl.lit(None, dtype=pl.Boolean)).is_null(),
            "(((`flag` = FALSE) OR NULL) IS NULL)",
            id="disjunction_with_boolean_null_literal_inside_is_null",
        ),
    ],
)
def test_is_null_and_is_not_null_expression_pushdown(
    expr: pl.Expr,
    expected_sql: str,
) -> None:
    # Arrange & Act
    actual_sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("expr", "expected_sql"),
    [
        pytest.param(
            unsupported(pl.col("a")).is_null(),
            "",
            id="unsupported_operand_is_null",
        ),
        pytest.param(
            unsupported(pl.col("a")).is_not_null(),
            "",
            id="unsupported_operand_is_not_null",
        ),
        pytest.param(
            ((pl.col("a") == 1) & (unsupported(pl.col("b")) == 2)).is_null(),
            "",
            id="inexact_conjunction_inside_is_null",
        ),
        pytest.param(
            ((pl.col("a") == 1) & (unsupported(pl.col("b")) == 2)).is_not_null(),
            "",
            id="inexact_conjunction_inside_is_not_null",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (unsupported(pl.col("b")) == 2))).is_null()
            & (pl.col("c") == 3),
            "(`c` = 3)",
            id="inexact_de_morgan_inside_is_null_preserves_outer_and",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (unsupported(pl.col("b")) == 2))).is_not_null()
            & (pl.col("c") == 3),
            "(`c` = 3)",
            id="inexact_de_morgan_inside_is_not_null_preserves_outer_and",
        ),
        pytest.param(
            pl.lit(None).is_null(),
            "",
            id="null_literal_is_null",
        ),
        pytest.param(
            pl.lit(None).is_not_null(),
            "",
            id="null_literal_is_not_null",
        ),
        pytest.param(
            pl.lit([1, 2]).is_null(),
            "",
            id="list_literal_is_null",
        ),
        pytest.param(
            pl.lit([1, 2]).is_not_null(),
            "",
            id="list_literal_is_not_null",
        ),
    ],
)
def test_is_null_and_is_not_null_unsupported_and_degraded_cases(
    expr: pl.Expr,
    expected_sql: str,
) -> None:
    # Arrange & Act
    actual_sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("expr", "expected_sql", "bq_type_overrides"),
    [
        # `drop_nulls()` changes series length and can broadcast length-1 arrays
        # or raise ShapeError inside Polars `.filter()`, so hoisting `IS NOT NULL`
        # violates the row-restriction superset invariant. Standalone clauses fall
        # back to Polars (`""`), while valid `&` siblings are still pushed down.
        pytest.param(
            pl.col("flag").drop_nulls(),
            "",
            None,
            id="top_level_boolean_drop_nulls",
        ),
        pytest.param(
            pl.col("a").drop_nulls() == 1,
            "",
            None,
            id="drop_nulls_in_equality_comparison",
        ),
        pytest.param(
            pl.col("a").str.to_lowercase().drop_nulls() == "abc",
            "",
            {"a": BQType.STRING},
            id="drop_nulls_on_string_function",
        ),
        pytest.param(
            pl.col("a").drop_nulls().str.to_lowercase() == "abc",
            "",
            {"a": BQType.STRING},
            id="string_function_on_drop_nulls",
        ),
        pytest.param(
            pl.col("a").drop_nulls().str.to_lowercase().drop_nulls() == "abc",
            "",
            {"a": BQType.STRING},
            id="nested_drop_nulls_chain",
        ),
        pytest.param(
            (pl.col("a").drop_nulls() == 1) & (pl.col("b").drop_nulls() == 2),
            "",
            None,
            id="multiple_drop_nulls_in_conjunction",
        ),
        pytest.param(
            (pl.col("a").drop_nulls() > 5) & (pl.col("c") == 1),
            "(`c` = 1)",
            None,
            id="drop_nulls_in_conjunction_preserves_valid_sibling",
        ),
        pytest.param(
            (pl.col("a").drop_nulls() > 5) & (unsupported(pl.col("c")) == 1),
            "",
            None,
            id="drop_nulls_in_conjunction_with_unsupported_sibling",
        ),
        pytest.param(
            pl.col("a").drop_nulls() == unsupported(pl.col("b")),
            "",
            None,
            id="drop_nulls_with_unsupported_comparison_sibling_falls_back",
        ),
        pytest.param(
            ~((pl.col("a").drop_nulls() == 1) | (pl.col("b") == 2)),
            "(NOT (`b` = 2))",
            None,
            id="drop_nulls_in_de_morgan_preserves_valid_sibling",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (pl.col("b") == 2))).drop_nulls(),
            "",
            None,
            id="de_morgan_rewrite_inside_drop_nulls",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1).then(pl.col("b") == 2).drop_nulls(),
            "",
            None,
            id="when_without_otherwise_inside_drop_nulls",
        ),
    ],
)
def test_drop_nulls_expression_pushdown(
    expr: pl.Expr,
    expected_sql: str,
    bq_type_overrides: Mapping[str, BQType] | None,
) -> None:
    # Arrange & Act
    bq_types = (
        _DEFAULT_BQ_TYPES
        if bq_type_overrides is None
        else {**_DEFAULT_BQ_TYPES, **bq_type_overrides}
    )
    actual_sql = predicate_to_row_restriction(expr, bq_types=bq_types)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("expr", "expected_sql"),
    [
        pytest.param(
            unsupported(pl.col("a")).drop_nulls() == 1,
            "",
            id="unsupported_operand_inside_drop_nulls",
        ),
        pytest.param(
            (unsupported(pl.col("a")).drop_nulls() == 1) & (pl.col("c") == 2),
            "(`c` = 2)",
            id="unsupported_operand_inside_drop_nulls_preserves_sibling_and",
        ),
        pytest.param(
            ((pl.col("a") == 1) & (unsupported(pl.col("b")) == 2)).drop_nulls(),
            "",
            id="inexact_conjunction_inside_drop_nulls",
        ),
        pytest.param(
            (
                (pl.col("a").drop_nulls() == 1) & (unsupported(pl.col("b")) == 2)
            ).drop_nulls(),
            "",
            id="nested_drop_nulls_inside_inexact_outer_drop_nulls",
        ),
        pytest.param(
            (~((pl.col("a") == 1) | (unsupported(pl.col("b")) == 2))).drop_nulls()
            & (pl.col("c") == 3),
            "(`c` = 3)",
            id="inexact_de_morgan_inside_drop_nulls_preserves_outer_and",
        ),
        pytest.param(
            pl.lit(None).drop_nulls() == 1,
            "",
            id="null_literal_drop_nulls_in_comparison",
        ),
        pytest.param(
            pl.lit([1, 2]).drop_nulls() == 1,
            "",
            id="list_literal_drop_nulls_in_comparison",
        ),
    ],
)
def test_drop_nulls_unsupported_and_degraded_cases(
    expr: pl.Expr,
    expected_sql: str,
) -> None:
    # Arrange & Act
    actual_sql = predicate_to_row_restriction(expr, bq_types=_DEFAULT_BQ_TYPES)

    # Assert
    assert actual_sql == expected_sql


@pytest.mark.parametrize(
    ("parser_fn", "spec", "expr_json"),
    [
        pytest.param(
            compiler.parser.boolean.parse_is_null,
            {"unexpected": True},
            {"input": [{"Column": "a"}]},
            id="is_null_parameterized_spec",
        ),
        pytest.param(
            compiler.parser.boolean.parse_is_not_null,
            {"unexpected": True},
            {"input": [{"Column": "a"}]},
            id="is_not_null_parameterized_spec",
        ),
    ],
)
def test_parse_null_checks_reject_invalid_inputs(
    parser_fn: Any,
    spec: Any,
    expr_json: Any,
) -> None:
    # Arrange & Act
    actual = parser_fn(spec, expr_json)

    # Assert
    assert actual == compiler.parser.base.UNSUPPORTED_RECORD


@pytest.mark.parametrize(
    ("expr", "node_type", "expected"),
    [
        pytest.param(
            compiler.ir.Unsupported(),
            compiler.ir.Unsupported,
            True,
            id="root_matches_type",
        ),
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.Column("a"),
                right=compiler.ir.Not(expr=compiler.ir.Unsupported()),
            ),
            compiler.ir.Unsupported,
            True,
            id="nested_descendant_matches_type",
        ),
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.Column("a"),
                right=compiler.ir.IntLiteral(1),
            ),
            compiler.ir.Unsupported,
            False,
            id="no_descendant_matches_type",
        ),
        pytest.param(
            compiler.ir.And(
                left=compiler.ir.Column("a"),
                right=compiler.ir.IntLiteral(1),
            ),
            (compiler.ir.Unsupported, compiler.ir.IntLiteral),
            True,
            id="tuple_of_types_matches",
        ),
    ],
)
def test_expr_has_descendant(
    expr: compiler.ir.Expr,
    node_type: type[compiler.ir.Expr] | tuple[type[compiler.ir.Expr], ...],
    expected: bool,
) -> None:
    # Arrange & Act
    actual = expr.has_descendant(node_type)

    # Assert
    assert actual is expected


def test_format_conjuncts_sql() -> None:
    assert compiler.format_conjuncts_sql(()) == ""
    assert compiler.format_conjuncts_sql(["(`a` = 1)"]) == "(`a` = 1)"
    assert (
        compiler.format_conjuncts_sql(["(`a` = 1)", "(`b` = 2)"])
        == "((`a` = 1) AND (`b` = 2))"
    )
    assert (
        compiler.format_conjuncts_sql(["(`a` = 1)", "(`b` = 2)", "(`c` = 3)"])
        == "((`a` = 1) AND (`b` = 2) AND (`c` = 3))"
    )


def test_compile_ir_to_sql_returns_exactness() -> None:
    eq_node = compiler.ir.Eq(
        left=compiler.ir.Column("a"),
        right=compiler.ir.IntLiteral(1),
    )
    assert compiler.sql.compile_ir_to_sql(eq_node) == ("(`a` = 1)", True)

    partial_and = compiler.ir.And(
        left=eq_node,
        right=compiler.ir.Unsupported(),
    )
    assert compiler.sql.compile_ir_to_sql(partial_and) == ("(`a` = 1)", False)


def test_predicate_to_row_restriction_flat_and_true_omission() -> None:
    right_assoc = (pl.col("a") == 1) & ((pl.col("b") == 2) & (pl.col("c") == 3))
    assert (
        predicate_to_row_restriction(right_assoc, bq_types=_DEFAULT_BQ_TYPES)
        == "((`a` = 1) AND (`b` = 2) AND (`c` = 3))"
    )
    assert predicate_to_row_restriction(pl.lit(True), bq_types=_DEFAULT_BQ_TYPES) == ""


def test_compile_predicate_structured_conjuncts_and_exactness() -> None:
    # Single exact comparison
    res_single = compiler.compile_predicate(
        pl.col("a") == 1, bq_types=_DEFAULT_BQ_TYPES
    )
    assert res_single == compiler.CompiledPredicate(
        conjuncts=("(`a` = 1)",), is_exact=True
    )
    assert res_single.sql == "(`a` = 1)"

    # Multi-conjunct flattening (including right-associative nesting)
    expr = (pl.col("a") == 1) & ((pl.col("b") == 2) & (pl.col("c") == 3))
    res_multi = compiler.compile_predicate(expr, bq_types=_DEFAULT_BQ_TYPES)
    assert res_multi == compiler.CompiledPredicate(
        conjuncts=("(`a` = 1)", "(`b` = 2)", "(`c` = 3)"),
        is_exact=True,
    )

    # Conjuncts from pl.all_horizontal
    res_all_h = compiler.compile_predicate(
        pl.all_horizontal(pl.col("a") == 1, pl.col("b") == 2, pl.col("c") == 3),
        bq_types=_DEFAULT_BQ_TYPES,
    )
    assert res_all_h.conjuncts == ("(`a` = 1)", "(`b` = 2)", "(`c` = 3)")
    assert res_all_h.is_exact is True

    # Conjuncts introduced by rewrite_de_morgan: ~(a | b) -> (~a) & (~b)
    res_dm = compiler.compile_predicate(
        ~((pl.col("a") == 1) | (pl.col("b") == 2)), bq_types=_DEFAULT_BQ_TYPES
    )
    assert res_dm.conjuncts == ("(NOT (`a` = 1))", "(NOT (`b` = 2))")
    assert res_dm.is_exact is True

    # DropNulls is unregistered and parses directly to Unsupported (length-1 broadcast safety)
    res_dn = compiler.compile_predicate(
        (pl.col("a") > 1).drop_nulls(), bq_types=_DEFAULT_BQ_TYPES
    )
    assert res_dn == compiler.CompiledPredicate(conjuncts=(), is_exact=False)

    # Trivial TRUE conjunct omitted while keeping is_exact=True
    res_true = compiler.compile_predicate(pl.lit(True), bq_types=_DEFAULT_BQ_TYPES)
    assert res_true == compiler.CompiledPredicate(conjuncts=(), is_exact=True)
    assert res_true.sql == ""

    res_and_true = compiler.compile_predicate(
        (pl.col("a") == 1) & pl.lit(True), bq_types=_DEFAULT_BQ_TYPES
    )
    assert res_and_true == compiler.CompiledPredicate(
        conjuncts=("(`a` = 1)",), is_exact=True
    )

    # Partially pushable supported & unsupported
    res_partial = compiler.compile_predicate(
        (pl.col("a") == 1) & unsupported(pl.col("b")), bq_types=_DEFAULT_BQ_TYPES
    )
    assert res_partial == compiler.CompiledPredicate(
        conjuncts=("(`a` = 1)",), is_exact=False
    )

    # Partially pushable inside a single OR conjunct (sql_str non-None, is_exact=False)
    or_ir = compiler.ir.Or(
        left=compiler.ir.Eq(compiler.ir.Column("a"), compiler.ir.IntLiteral(1)),
        right=compiler.ir.And(
            left=compiler.ir.Eq(compiler.ir.Column("b"), compiler.ir.IntLiteral(2)),
            right=compiler.ir.Unsupported(),
        ),
    )
    assert compiler.sql.compile_ir_conjuncts_to_sql(or_ir) == (
        ("((`a` = 1) OR (`b` = 2))",),
        False,
    )

    # Completely unpushable
    res_unpush = compiler.compile_predicate(
        unsupported(pl.col("a")), bq_types=_DEFAULT_BQ_TYPES
    )
    assert res_unpush == compiler.CompiledPredicate(conjuncts=(), is_exact=False)
    assert res_unpush.sql == ""

    # Deep iterative stack for And chains (> Python default recursion limit)
    deep_ir: compiler.ir.Expr = compiler.ir.Eq(
        compiler.ir.Column("x"), compiler.ir.IntLiteral(0)
    )
    for i in range(1, 1500):
        deep_ir = compiler.ir.And(
            left=deep_ir,
            right=compiler.ir.Eq(compiler.ir.Column("x"), compiler.ir.IntLiteral(i)),
        )
    conjuncts, is_exact = compiler.sql.compile_ir_conjuncts_to_sql(deep_ir)
    assert is_exact is True
    assert len(conjuncts) == 1500
    assert conjuncts[0] == "(`x` = 0)"
    assert conjuncts[-1] == "(`x` = 1499)"


def test_formatted_conjuncts_byte_length_matches_utf8() -> None:
    samples = [
        [],
        ["(`a` = 'é')"],
        ["(`a` = 1)", "(`b` = '🦀')"],
        ["(`a` = 1)", "(`b` = 2)", "(`c` = 'ééé')"],
    ]
    for conjuncts in samples:
        expected = len(compiler.format_conjuncts_sql(conjuncts).encode("utf-8"))
        lengths = [len(c.encode("utf-8")) for c in conjuncts]
        assert compiler.formatted_conjuncts_byte_length(lengths) == expected
        assert (
            compiler.formatted_conjuncts_byte_length_from_stats(
                len(lengths), sum(lengths)
            )
            == expected
        )
    assert compiler.formatted_conjuncts_byte_length_from_stats(0, 0) == 0


def test_compile_predicate_handles_polars_serialization_error_on_udf() -> None:
    from unittest.mock import patch

    with patch.object(
        pl.expr.expr.ExprMetaNameSpace,
        "serialize",
        side_effect=pl.exceptions.ComputeError("cannot serialize UDF"),
    ):
        result = compiler.compile_predicate(
            pl.col("a") == 1, bq_types=_DEFAULT_BQ_TYPES
        )
    assert result == compiler.CompiledPredicate(conjuncts=(), is_exact=False)


@pytest.mark.parametrize(
    "bad_char",
    ["\t", "\x0b", "\x0c", "\x85", "\u2028", "\u2029", "\n", "\r", "\0"],
)
def test_column_to_sql_identifier_rejects_control_and_line_break_whitespace(
    bad_char: str,
) -> None:
    with pytest.raises(ValueError, match="unsupported character"):
        compiler.sql.column_to_sql_identifier(f"col{bad_char}name")


def test_column_to_sql_identifier_allows_unicode_space_separators() -> None:
    assert compiler.sql.column_to_sql_identifier("first name") == "`first name`"
    assert compiler.sql.column_to_sql_identifier("a\u00a0b") == "`a\u00a0b`"
    assert compiler.sql.column_to_sql_identifier("a\u3000b") == "`a\u3000b`"


def test_drop_nulls_broadcast_superset_differential_regression() -> None:
    """Verify drop_nulls() broadcasts length-1 arrays in Polars and falls back safely."""
    df_bool = pl.DataFrame({"flag": [None, True, None]})
    expr_bool_drop_nulls = pl.col("flag").drop_nulls()
    assert df_bool.filter(expr_bool_drop_nulls).height == 3
    assert (
        predicate_to_row_restriction(expr_bool_drop_nulls, bq_types=_DEFAULT_BQ_TYPES)
        == ""
    )

    # 0 or >= 2 non-null values alongside nulls raise ShapeError in Polars.
    df_all_null = pl.DataFrame({"flag": [None, None]}, schema={"flag": pl.Boolean()})
    with pytest.raises(pl.exceptions.ShapeError):
        df_all_null.filter(expr_bool_drop_nulls)

    df_two_non_null = pl.DataFrame({"flag": [None, True, False]})
    with pytest.raises(pl.exceptions.ShapeError):
        df_two_non_null.filter(expr_bool_drop_nulls)

    df = pl.DataFrame({"flag": [True, False], "s": [None, "a"]})
    # When `s` has 1 non-null value, `s.drop_nulls()` has length 1 and Polars broadcasts
    # it across ALL rows, keeping the row where `s` IS NULL!
    expr_broadcast_eq = pl.col("s").drop_nulls() == "a"
    assert df.filter(expr_broadcast_eq).height == 2
    assert (
        predicate_to_row_restriction(expr_broadcast_eq, bq_types=_DEFAULT_BQ_TYPES)
        == ""
    )

    expr_broadcast_or = pl.col("flag") | (pl.col("s").drop_nulls() == "b")
    kept = df.filter(expr_broadcast_or)
    assert kept["flag"].to_list() == [True]
    assert kept["s"].to_list() == [None]
    assert (
        predicate_to_row_restriction(expr_broadcast_or, bq_types=_DEFAULT_BQ_TYPES)
        == ""
    )

    # Conjunction preserves valid sibling while dropping drop_nulls branch.
    expr_compound = (pl.col("s").drop_nulls() == "a") & pl.col("flag")
    assert (
        predicate_to_row_restriction(expr_compound, bq_types=_DEFAULT_BQ_TYPES)
        == "`flag`"
    )

    # Contrast: `LazyFrame.drop_nulls()` / `is_not_null()` checks rows individually
    # and pushes down as `IS NOT NULL`.
    assert df_bool.drop_nulls(subset=["flag"]).height == 1
    assert df_bool.filter(pl.col("flag").is_not_null()).height == 1
    assert (
        predicate_to_row_restriction(
            pl.col("flag").is_not_null(), bq_types=_DEFAULT_BQ_TYPES
        )
        == "(`flag` IS NOT NULL)"
    )


def test_flatten_expr_bfs_maintains_parent_before_child_invariant() -> None:
    """`flatten_expr_bfs` returns nodes/edges with `parent < child` without recursion."""
    from polars_bigquery.core.compiler._traversal import flatten_expr_bfs

    deep: compiler.ir.Expr = compiler.ir.Column("z")
    for _ in range(1_200):
        deep = compiler.ir.And(left=compiler.ir.Column("a"), right=deep)

    nodes, children_map = flatten_expr_bfs(deep)
    assert len(nodes) == 2_401
    assert len(children_map) == len(nodes)
    for parent_idx, child_indices in enumerate(children_map):
        for child_idx in child_indices:
            assert parent_idx < child_idx


def test_rewrite_boolean_when_expansion_cap_degrades_to_unsupported(
    monkeypatch,
) -> None:
    """Bounding `MAX_BOOLEAN_WHEN_REWRITE_NODES` degrades huge `Ternary` rewrites."""
    from polars_bigquery.core.compiler.rewriter import boolean as boolean_rewriter

    nested = compiler.ir.Ternary(
        predicate=compiler.ir.Eq(compiler.ir.Column("a"), compiler.ir.IntLiteral(1)),
        truthy=compiler.ir.Eq(compiler.ir.Column("b"), compiler.ir.IntLiteral(2)),
        falsy=compiler.ir.Unsupported(),
    )
    monkeypatch.setattr(boolean_rewriter, "MAX_BOOLEAN_WHEN_REWRITE_NODES", 5)
    assert boolean_rewriter.rewrite_boolean_when(nested) == compiler.ir.Unsupported()

    # `truthy` falsy (`Ternary(p, False, f)` -> `And(Not(Coalesce(p, False)), f)`)
    # adds 2 nodes (`extra_cost = 2`); degrade when budget is insufficient.
    truthy_false = compiler.ir.Ternary(
        predicate=compiler.ir.Column("a"),
        truthy=compiler.ir.BoolLiteral(False),
        falsy=compiler.ir.Column("b"),
    )
    monkeypatch.setattr(boolean_rewriter, "MAX_BOOLEAN_WHEN_REWRITE_NODES", 5)
    assert (
        boolean_rewriter.rewrite_boolean_when(truthy_false) == compiler.ir.Unsupported()
    )
    monkeypatch.setattr(boolean_rewriter, "MAX_BOOLEAN_WHEN_REWRITE_NODES", 6)
    assert boolean_rewriter.rewrite_boolean_when(truthy_false) == compiler.ir.And(
        left=compiler.ir.Not(
            expr=compiler.ir.Coalesce(
                operands=(compiler.ir.Column("a"), compiler.ir.BoolLiteral(False))
            )
        ),
        right=compiler.ir.Column("b"),
    )


def test_rewrite_boolean_when_suppresses_tautology_and_scales_linearly() -> None:
    """Boolean `when` chains with only trivial branches omit tautological SQL and stay O(N)."""
    import time

    from polars_bigquery.core.compiler.rewriter import boolean as boolean_rewriter

    # Two-branch chain where the fallback branch becomes Unsupported must NOT emit
    # `((`good` = 1) OR (NOT COALESCE((`good` = 1), FALSE)))`.
    taut_chain = (
        pl.when(pl.col("good") == 1)
        .then(True)
        .when(pl.col("i") * 2 == 4)
        .then(True)
        .otherwise(False)
    )
    assert predicate_to_row_restriction(taut_chain, bq_types=_DEFAULT_BQ_TYPES) == ""
    assert compiler.compile_predicate(
        taut_chain, bq_types=_DEFAULT_BQ_TYPES
    ) == compiler.CompiledPredicate(conjuncts=(), is_exact=False)

    # Both branches Unsupported (e.g. non-boolean expressions) degrades immediately.
    unsup_both = (
        pl.when(pl.col("good") == 1).then(pl.col("i") * 2).otherwise(pl.col("i") * 3)
    )
    assert predicate_to_row_restriction(unsup_both, bq_types=_DEFAULT_BQ_TYPES) == ""

    # When both branches are `True`, an exact predicate simplifies to `TRUE` (`is_exact=True`),
    # whereas an `Unsupported` predicate degrades to `Unsupported()` (`is_exact=False`).
    assert compiler.compile_predicate(
        pl.when(pl.col("good") == 1).then(True).otherwise(True),
        bq_types=_DEFAULT_BQ_TYPES,
    ) == compiler.CompiledPredicate(conjuncts=(), is_exact=True)
    assert compiler.compile_predicate(
        pl.when(pl.col("i") * 2 == 4).then(True).otherwise(True),
        bq_types=_DEFAULT_BQ_TYPES,
    ) == compiler.CompiledPredicate(conjuncts=(), is_exact=False)

    # `Not(Or(...))` and negated `when(Or(...)).then(False).otherwise(True)` branches split
    # via De Morgan's law must NOT be dropped as unconstrained tautologies.
    de_morgan_chain = (
        pl.when(pl.col("good") == 1)
        .then(True)
        .otherwise(~((pl.col("a") == 2) | (pl.col("i") * 2 == 4)))
    )
    assert (
        predicate_to_row_restriction(de_morgan_chain, bq_types=_DEFAULT_BQ_TYPES)
        == "((`good` = 1) OR ((NOT COALESCE((`good` = 1), FALSE)) AND (NOT (`a` = 2))))"
    )
    de_morgan_when_chain = (
        pl.when(pl.col("good") == 1)
        .then(True)
        .when((pl.col("a") == 2) | (pl.col("i") * 2 == 4))
        .then(False)
        .otherwise(True)
    )
    assert (
        predicate_to_row_restriction(de_morgan_when_chain, bq_types=_DEFAULT_BQ_TYPES)
        == "((`good` = 1) OR ((NOT COALESCE((`good` = 1), FALSE)) AND (NOT COALESCE((`a` = 2), FALSE))))"
    )

    # `rewrite_boolean_when_node` and `rewrite_boolean_when` share the same tautology rule.
    ir_taut = compiler.ir.Ternary(
        predicate=compiler.ir.Eq(compiler.ir.Column("good"), compiler.ir.IntLiteral(1)),
        truthy=compiler.ir.BoolLiteral(True),
        falsy=compiler.ir.Unsupported(),
    )
    assert (
        boolean_rewriter.rewrite_boolean_when_node(ir_taut) == compiler.ir.Unsupported()
    )
    assert boolean_rewriter.rewrite_boolean_when(ir_taut) == compiler.ir.Unsupported()

    ir_taut_eq_unsup = compiler.ir.Ternary(
        predicate=compiler.ir.Eq(compiler.ir.Column("good"), compiler.ir.IntLiteral(1)),
        truthy=compiler.ir.BoolLiteral(True),
        falsy=compiler.ir.Eq(compiler.ir.Unsupported(), compiler.ir.IntLiteral(4)),
    )
    assert (
        boolean_rewriter.rewrite_boolean_when_node(ir_taut_eq_unsup)
        == compiler.ir.Unsupported()
    )
    assert (
        boolean_rewriter.rewrite_boolean_when(ir_taut_eq_unsup)
        == compiler.ir.Unsupported()
    )

    ir_pred_unsup_true = compiler.ir.Ternary(
        predicate=compiler.ir.Unsupported(),
        truthy=compiler.ir.BoolLiteral(True),
        falsy=compiler.ir.BoolLiteral(True),
    )
    assert (
        boolean_rewriter.rewrite_boolean_when_node(ir_pred_unsup_true)
        == compiler.ir.Unsupported()
    )
    assert (
        boolean_rewriter.rewrite_boolean_when(ir_pred_unsup_true)
        == compiler.ir.Unsupported()
    )

    # Verify linear O(N) runtime on a 1,600-deep chained Ternary (was ~1.45s quadratic).
    deep_chain: compiler.ir.Expr = compiler.ir.Column("z")
    for _ in range(1_600):
        deep_chain = compiler.ir.Ternary(
            predicate=compiler.ir.Column("p"),
            truthy=compiler.ir.Column("t"),
            falsy=deep_chain,
        )
    t0 = time.perf_counter()
    rewritten = boolean_rewriter.rewrite_boolean_when(deep_chain)
    elapsed = time.perf_counter() - t0
    assert isinstance(rewritten, compiler.ir.Ternary)
    assert elapsed < 0.5, f"expected linear rewrite, took {elapsed:.3f}s"


def test_rewrite_boolean_when_weights_list_literals_against_budget(monkeypatch) -> None:
    """Large `ListLiteral` predicates must count toward the expansion budget."""
    from polars_bigquery.core.compiler.rewriter import boolean as boolean_rewriter

    big_list = compiler.ir.ListLiteral(
        values=tuple(compiler.ir.IntLiteral(i) for i in range(50))
    )
    nested = compiler.ir.Ternary(
        predicate=compiler.ir.IsIn(compiler.ir.Column("a"), big_list),
        truthy=compiler.ir.Eq(compiler.ir.Column("b"), compiler.ir.IntLiteral(2)),
        falsy=compiler.ir.And(compiler.ir.Column("c"), compiler.ir.Unsupported()),
    )
    monkeypatch.setattr(boolean_rewriter, "MAX_BOOLEAN_WHEN_REWRITE_NODES", 80)
    assert boolean_rewriter.rewrite_boolean_when(nested) == compiler.ir.Unsupported()


def test_compile_ir_conjuncts_to_sql_skips_null_literal() -> None:
    """Bare top-level `NullLiteral` conjuncts are omitted with `is_exact=False`."""
    assert compiler.sql.compile_ir_conjuncts_to_sql(compiler.ir.NullLiteral()) == (
        (),
        False,
    )
    assert compiler.sql.compile_ir_conjuncts_to_sql(
        compiler.ir.And(
            left=compiler.ir.Eq(compiler.ir.Column("a"), compiler.ir.IntLiteral(1)),
            right=compiler.ir.NullLiteral(),
        )
    ) == (("(`a` = 1)",), False)
    assert compiler.compile_predicate(
        pl.lit(None), bq_types=_DEFAULT_BQ_TYPES
    ) == compiler.CompiledPredicate(conjuncts=(), is_exact=False)
    assert compiler.compile_predicate(
        pl.lit(True) & pl.lit(None), bq_types=_DEFAULT_BQ_TYPES
    ) == compiler.CompiledPredicate(conjuncts=(), is_exact=False)
    assert compiler.compile_predicate(
        (pl.col("a") == 1) & pl.lit(None), bq_types=_DEFAULT_BQ_TYPES
    ) == compiler.CompiledPredicate(conjuncts=("(`a` = 1)",), is_exact=False)


def test_float32_literal_widens_through_ieee754_binary32() -> None:
    """Float32 literal 0.1 must match Polars' f32->f64 widened value, not f64 0.1."""
    import math
    import struct

    expected_val = struct.unpack("<f", struct.pack("<f", 0.1))[0]
    assert expected_val != 0.1

    sql = predicate_to_row_restriction(
        pl.col("f") == pl.lit(0.1, dtype=pl.Float32),
        bq_types=_DEFAULT_BQ_TYPES,
    )
    assert sql == f"(`f` = {expected_val!r})"

    # Exact dyadic rationals remain unchanged through binary32 packing
    for exact in (0.25, 0.5, 1.5):
        assert (
            predicate_to_row_restriction(
                pl.col("f") == pl.lit(exact, dtype=pl.Float32),
                bq_types=_DEFAULT_BQ_TYPES,
            )
            == f"(`f` = {exact!r})"
        )

    # Subnormal binary32 value preserves single-precision rounding
    subnormal_expected = struct.unpack("<f", struct.pack("<f", 1e-40))[0]
    assert compiler.parser.numeric.parse_float32_literal(
        1e-40
    ) == compiler.ir.FloatLiteral(value=subnormal_expected)

    # Special IEEE-754 float32 values round-trip cleanly
    nan_ir = compiler.parser.numeric.parse_float32_literal(float("nan"))
    assert isinstance(nan_ir, compiler.ir.FloatLiteral) and math.isnan(nan_ir.value)
    assert compiler.parser.numeric.parse_float32_literal(
        float("inf")
    ) == compiler.ir.FloatLiteral(value=float("inf"))
    assert compiler.parser.numeric.parse_float32_literal(
        float("-inf")
    ) == compiler.ir.FloatLiteral(value=float("-inf"))

    # bool and float64/float32 overflows degrade cleanly to Unsupported
    assert (
        compiler.parser.numeric.parse_float32_literal(True) == compiler.ir.Unsupported()
    )
    assert (
        compiler.parser.numeric.parse_float32_literal(False)
        == compiler.ir.Unsupported()
    )
    assert (
        compiler.parser.numeric.parse_float32_literal(10**400)
        == compiler.ir.Unsupported()
    )
    assert (
        compiler.parser.numeric.parse_float32_literal("1e500")
        == compiler.ir.Unsupported()
    )
    assert (
        compiler.parser.numeric.parse_float32_literal(-1e50)
        == compiler.ir.Unsupported()
    )

    # Out-of-range float32 value overflows binary32 -> falls back to Unsupported ("")
    assert compiler._json_expr_to_compiled_predicate(
        {
            "BinaryExpr": {
                "left": {"Column": "f"},
                "op": "Eq",
                "right": {"Literal": {"Scalar": {"Float32": 1e50}}},
            }
        },
        bq_types={"f": BQType.FLOAT64},
    ) == compiler.CompiledPredicate(conjuncts=(), is_exact=False)


def test_nanosecond_datetime_literals_preserve_unit_and_reject_submicrosecond() -> None:
    """Exact-microsecond `ns` literals preserve `TimestampUnit.NANOSECONDS`; inexact ones degrade."""
    import datetime as dt

    ts_us_2024 = 1_704_067_200_000_000
    ts_ns_2024 = ts_us_2024 * 1_000

    # IR preserves `TimestampUnit.NANOSECONDS` (does NOT collapse to `MICROSECONDS`)
    # so downstream unit-sensitive passes (e.g. `fill_null(strategy="one")`) keep
    # the original `"ns"` unit.
    assert compiler.json_to_ir(
        {"Literal": {"Scalar": {"Datetime": [ts_ns_2024, "Nanoseconds", None]}}}
    ) == compiler.ir.TimestampLiteral(
        ticks=ts_ns_2024,
        unit=compiler.ir.TimestampUnit.NANOSECONDS,
        tz=None,
    )
    assert compiler.json_to_ir(
        {"Literal": {"Scalar": {"Datetime": [-1000, "Nanoseconds", "UTC"]}}}
    ) == compiler.ir.TimestampLiteral(
        ticks=-1000,
        unit=compiler.ir.TimestampUnit.NANOSECONDS,
        tz="UTC",
    )

    # Exact-microsecond scalar `ns` literals push down to BigQuery `TIMESTAMP_MICROS`.
    assert (
        predicate_to_row_restriction(
            pl.col("dt_us") == pl.lit(dt.datetime(2024, 1, 1), dtype=pl.Datetime("ns")),  # noqa: DTZ001
            bq_types=_DEFAULT_BQ_TYPES,
        )
        == f"(`dt_us` = DATETIME(TIMESTAMP_MICROS({ts_us_2024})))"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("ts_us")
            == pl.lit(
                dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc),
                dtype=pl.Datetime("ns", "UTC"),
            ),
            bq_types=_DEFAULT_BQ_TYPES,
        )
        == f"(`ts_us` = TIMESTAMP_MICROS({ts_us_2024}))"
    )
    # Pre-1970 exact-microsecond `ns` literal (`-1000 ns` == `-1 us`).
    assert (
        predicate_to_row_restriction(
            pl.col("dt_us")
            == pl.lit(
                dt.datetime(1969, 12, 31, 23, 59, 59, 999999),  # noqa: DTZ001
                dtype=pl.Datetime("ns"),
            ),
            bq_types=_DEFAULT_BQ_TYPES,
        )
        == "(`dt_us` = DATETIME(TIMESTAMP_MICROS(-1)))"
    )

    # Sub-microsecond scalar `ns` literals (`ticks % 1000 != 0`) degrade to Unsupported.
    for bad_ns in (1, 500, -1, -1500):
        assert compiler._json_expr_to_compiled_predicate(
            {
                "BinaryExpr": {
                    "left": {"Column": "ts_us"},
                    "op": "Eq",
                    "right": {
                        "Literal": {
                            "Scalar": {"Datetime": [bad_ns, "Nanoseconds", "UTC"]}
                        }
                    },
                }
            },
            bq_types={"ts_us": BQType.TIMESTAMP},
        ) == compiler.CompiledPredicate(conjuncts=(), is_exact=False)

    # Defensive guard inside SQL emitter for manually constructed inexact `ns` IR nodes.
    with pytest.raises(ValueError, match="Sub-microsecond nanosecond timestamp"):
        compiler.ir_to_sql(
            compiler.ir.TimestampLiteral(
                ticks=5555, unit=compiler.ir.TimestampUnit.NANOSECONDS, tz="UTC"
            )
        )

    # Verify `when(...).then(<ns literal>).otherwise(None)` retains `NANOSECONDS` on the
    # IR branch so downstream unit-sensitive lowering passes (e.g. `fill_null(strategy="one")`)
    # do not mistake a `Datetime("ns")` literal for `"us"`.
    when_ns_naive = (
        pl.when(pl.col("flag"))
        .then(pl.lit(dt.datetime(2024, 1, 1), dtype=pl.Datetime("ns")))  # noqa: DTZ001
        .otherwise(None)
    )
    when_buf = io.BytesIO()
    when_ns_naive.meta.serialize(when_buf, format="json")
    when_ir = compiler.json_to_ir(json.loads(when_buf.getvalue()))
    assert isinstance(when_ir, compiler.ir.Ternary)
    assert when_ir.truthy == compiler.ir.TimestampLiteral(
        ticks=ts_ns_2024,
        unit=compiler.ir.TimestampUnit.NANOSECONDS,
        tz=None,
    )

    when_ns_utc = (
        pl.when(pl.col("flag"))
        .then(
            pl.lit(
                dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc),
                dtype=pl.Datetime("ns", "UTC"),
            )
        )
        .otherwise(None)
    )
    when_utc_buf = io.BytesIO()
    when_ns_utc.meta.serialize(when_utc_buf, format="json")
    when_utc_ir = compiler.json_to_ir(json.loads(when_utc_buf.getvalue()))
    assert isinstance(when_utc_ir, compiler.ir.Ternary)
    assert when_utc_ir.truthy == compiler.ir.TimestampLiteral(
        ticks=ts_ns_2024,
        unit=compiler.ir.TimestampUnit.NANOSECONDS,
        tz="UTC",
    )

    # `is_in` with an exact-microsecond `Datetime("ns")` Series pushes down.
    ns_series = pl.Series(
        [dt.datetime(2024, 1, 1)],  # noqa: DTZ001
        dtype=pl.Datetime("ns"),
    )
    assert (
        predicate_to_row_restriction(
            pl.col("dt_us").is_in(ns_series), bq_types=_DEFAULT_BQ_TYPES
        )
        == f"(`dt_us` IN (DATETIME(TIMESTAMP_MICROS({ts_us_2024}))))"
    )

    ns_utc_series = pl.Series(
        [dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)],
        dtype=pl.Datetime("ns", "UTC"),
    )
    assert (
        predicate_to_row_restriction(
            pl.col("ts_us").is_in(ns_utc_series), bq_types=_DEFAULT_BQ_TYPES
        )
        == f"(`ts_us` IN (TIMESTAMP_MICROS({ts_us_2024})))"
    )

    # `is_in` IPC Series also preserves `TimestampUnit.NANOSECONDS` in the IR.
    ipc_buf = io.BytesIO()
    ns_utc_series.to_frame().write_ipc_stream(ipc_buf)
    assert compiler.parser.list_.parse_ipc_series_to_list_literal(
        ipc_buf.getvalue()
    ) == compiler.ir.ListLiteral(
        values=(
            compiler.ir.TimestampLiteral(
                ticks=ts_ns_2024,
                unit=compiler.ir.TimestampUnit.NANOSECONDS,
                tz="UTC",
            ),
        )
    )

    # `is_in` with ANY sub-microsecond `Datetime("ns")` element degrades to Unsupported.
    inexact_ns_series = pl.Series([0, 500], dtype=pl.Int64).cast(pl.Datetime("ns"))
    assert (
        predicate_to_row_restriction(
            pl.col("dt_us").is_in(inexact_ns_series), bq_types=_DEFAULT_BQ_TYPES
        )
        == ""
    )
    inexact_ns_utc_series = pl.Series([0, -1500], dtype=pl.Int64).cast(
        pl.Datetime("ns", "UTC")
    )
    assert (
        predicate_to_row_restriction(
            pl.col("ts_us").is_in(inexact_ns_utc_series), bq_types=_DEFAULT_BQ_TYPES
        )
        == ""
    )

    # Exact sibling conjunct survives partial pushdown alongside an unsupported `ns` branch.
    inexact_partial = pl.col("dt_us").is_in(inexact_ns_series) & pl.col("flag")
    assert (
        predicate_to_row_restriction(inexact_partial, bq_types=_DEFAULT_BQ_TYPES)
        == "`flag`"
    )


def test_is_in_series_excludes_float16_and_uint128() -> None:
    """`parser/list_.py` must reject `Float16` and `UInt128` Series like `core/types.py`."""
    import struct
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        f16_expr = pl.col("f").is_in(pl.Series([0.1], dtype=pl.Float16))
        u128_expr = pl.col("i").is_in(pl.Series([1, 2], dtype=pl.UInt128))
    assert predicate_to_row_restriction(f16_expr, bq_types=_DEFAULT_BQ_TYPES) == ""
    assert predicate_to_row_restriction(u128_expr, bq_types=_DEFAULT_BQ_TYPES) == ""

    # Supported Float32/Int128 Series still compile (with Float32 rounded to binary32).
    expected_f32 = struct.unpack("<f", struct.pack("<f", 0.1))[0]
    assert (
        predicate_to_row_restriction(
            pl.col("f").is_in(pl.Series([0.1], dtype=pl.Float32)),
            bq_types=_DEFAULT_BQ_TYPES,
        )
        == f"(`f` IN ({expected_f32!r}))"
    )
    assert (
        predicate_to_row_restriction(
            pl.col("i").is_in(pl.Series([1, 2], dtype=pl.Int128)),
            bq_types=_DEFAULT_BQ_TYPES,
        )
        == "(`i` IN (1, 2))"
    )


def test_legacy_predicate_to_row_restriction_removed() -> None:
    assert not hasattr(compiler, "predicate_to_row_restriction")


@pytest.mark.parametrize(
    ("func", "args", "kwargs", "match"),
    [
        pytest.param(
            compiler.compile_predicate,
            (pl.col("a") == 1,),
            {},
            None,
            id="compile_predicate_missing_bq_types",
        ),
        pytest.param(
            compiler.compile_predicate,
            (pl.col("a") == 1, {"a": BQType.INT64}),
            {},
            None,
            id="compile_predicate_positional_bq_types",
        ),
        pytest.param(
            compiler.compile_predicate,
            (pl.col("a") == 1,),
            {"bq_types": None},
            "Mapping",
            id="compile_predicate_none_bq_types",
        ),
        pytest.param(
            compiler._json_expr_to_compiled_predicate,
            ({"Column": "a"},),
            {},
            None,
            id="json_expr_missing_bq_types",
        ),
        pytest.param(
            compiler._json_expr_to_compiled_predicate,
            ({"Column": "a"}, {"a": BQType.INT64}),
            {},
            None,
            id="json_expr_positional_bq_types",
        ),
        pytest.param(
            compiler._json_expr_to_compiled_predicate,
            ({"Column": "a"},),
            {"bq_types": []},
            "Mapping",
            id="json_expr_list_bq_types",
        ),
    ],
)
def test_compile_predicate_requires_mapping_bq_types(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    match: str | None,
) -> None:
    with pytest.raises(TypeError, match=match):
        func(*args, **kwargs)
