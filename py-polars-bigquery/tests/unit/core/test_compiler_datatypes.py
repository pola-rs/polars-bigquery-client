from __future__ import annotations

import ast
import dataclasses
import datetime
import decimal
import functools
import logging
import math
import pathlib
import types
from collections.abc import Mapping
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
from polars_expressions_testing import unsupported

from polars_bigquery.core import compiler
from polars_bigquery.core.compiler._literals import (
    list_literal_element_type,
    scalar_literal_bq_type,
)
from polars_bigquery.core.compiler._traversal import (
    flatten_expr_bfs,
    replace_children,
)
from polars_bigquery.core.compiler.datatypes import (
    _COMMON_SUPERTYPE_CASTS,
    _IS_IN_IMPLICIT_CASTS,
    _resolve_implicit_cast,
    _validate_node,
    validate_ir_types,
)
from polars_bigquery.core.compiler.ir import (
    And,
    BinaryExpr,
    BoolLiteral,
    Coalesce,
    Column,
    Contains,
    DateLiteral,
    EndsWith,
    Eq,
    Expr,
    FillNull,
    FloatLiteral,
    Gt,
    GtEq,
    IntLiteral,
    IsFinite,
    IsIn,
    IsInfinite,
    IsNan,
    IsNotNan,
    IsNotNull,
    IsNull,
    ListLiteral,
    Literal,
    Lowercase,
    Lt,
    LtEq,
    Not,
    NotEq,
    NullLiteral,
    Or,
    StartsWith,
    StringLiteral,
    Ternary,
    TernaryExpr,
    TimestampLiteral,
    TimestampUnit,
    UnaryExpr,
    Unsupported,
    Uppercase,
    VariadicExpr,
    When,
)
from polars_bigquery.core.compiler.parser.list_ import construct_list_literal
from polars_bigquery.core.compiler.rewriter import rewrite_ir
from polars_bigquery.core.compiler.sql import compile_ir_conjuncts_to_sql
from polars_bigquery.core.types import OPAQUE_BQ_TYPES, BQType

_DATATYPES_LOGGER = "polars_bigquery.core.compiler.datatypes"
_ALL_BQ_TYPES = tuple(BQType)
_ALL_COMPARISON_CLASSES = (Eq, NotEq, Gt, GtEq, Lt, LtEq)
_INTERMEDIATE_IR_BASES = {UnaryExpr, BinaryExpr, VariadicExpr, TernaryExpr, Literal}
_NON_OPAQUE_BQ_TYPES = tuple(t for t in _ALL_BQ_TYPES if t not in OPAQUE_BQ_TYPES)
_OPAQUE_BQ_TYPE_PAIRS = tuple(
    (left, right)
    for left in _ALL_BQ_TYPES
    for right in _ALL_BQ_TYPES
    if left in OPAQUE_BQ_TYPES or right in OPAQUE_BQ_TYPES
)
_NON_FLOAT_PREDICATE_BQ_TYPES = tuple(
    t for t in _ALL_BQ_TYPES if t not in (BQType.FLOAT64, BQType.INT64)
)
_NUMERIC_FILL_NULL_BQ_TYPES = (BQType.INT64, BQType.FLOAT64, BQType.NUMERIC)
_NON_NUMERIC_FILL_NULL_BQ_TYPES = tuple(
    t for t in _ALL_BQ_TYPES if t not in _NUMERIC_FILL_NULL_BQ_TYPES
)
_NON_STRING_BQ_TYPES = tuple(t for t in _ALL_BQ_TYPES if t is not BQType.STRING)

_EXPECTED_COMMON_SUPERTYPE_CROSS_CASTS: dict[tuple[BQType, BQType], BQType] = {
    (BQType.INT64, BQType.FLOAT64): BQType.FLOAT64,
    (BQType.FLOAT64, BQType.INT64): BQType.FLOAT64,
    (BQType.INT64, BQType.NUMERIC): BQType.NUMERIC,
    (BQType.NUMERIC, BQType.INT64): BQType.NUMERIC,
    (BQType.DATE, BQType.DATETIME): BQType.DATETIME,
    (BQType.DATETIME, BQType.DATE): BQType.DATETIME,
}
_EXPECTED_IS_IN_CROSS_CASTS: dict[tuple[BQType, BQType], BQType] = {
    (BQType.NUMERIC, BQType.INT64): BQType.NUMERIC,
}
_CAST_TABLES = (
    pytest.param({}, id="empty"),
    pytest.param(_COMMON_SUPERTYPE_CASTS, id="common_supertype"),
    pytest.param(_IS_IN_IMPLICIT_CASTS, id="is_in"),
)
_DISALLOWED_CROSS_TYPE_CAST_CASES = [
    pytest.param(table, left, right, id=f"{table_name}-{left.name}-{right.name}")
    for table_name, table, allowed in (
        ("empty", {}, {}),
        (
            "common_supertype",
            _COMMON_SUPERTYPE_CASTS,
            _EXPECTED_COMMON_SUPERTYPE_CROSS_CASTS,
        ),
        ("is_in", _IS_IN_IMPLICIT_CASTS, _EXPECTED_IS_IN_CROSS_CASTS),
    )
    for left in _NON_OPAQUE_BQ_TYPES
    for right in _NON_OPAQUE_BQ_TYPES
    if left is not right and (left, right) not in allowed
]
_NON_NAN_FLOAT_COMPARISON_LITERALS = (
    pytest.param(IntLiteral(10), id="int64_10"),
    pytest.param(FloatLiteral(10.0), id="float64_10"),
    pytest.param(FloatLiteral(math.inf), id="float64_pos_inf"),
    pytest.param(FloatLiteral(-math.inf), id="float64_neg_inf"),
)


@pytest.fixture
def datatypes_caplog(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """Capture DEBUG logs emitted by `polars_bigquery.core.compiler.datatypes`."""
    caplog.set_level(logging.DEBUG, logger=_DATATYPES_LOGGER)
    return caplog


@pytest.fixture
def bool_bq_types() -> Mapping[str, BQType]:
    """Minimal schema with a BOOL column for tests not exercising column typing."""
    return {"flag": BQType.BOOL}


@pytest.fixture
def int_pair_bq_types() -> Mapping[str, BQType]:
    """Minimal schema with INT64 columns `a` and `b` for predicate expressions."""
    return {"a": BQType.INT64, "b": BQType.INT64}


def _compile_ir(
    root: Expr, *, bq_types: Mapping[str, BQType]
) -> compiler.CompiledPredicate:
    validated = validate_ir_types(root, bq_types=bq_types)
    rewritten = rewrite_ir(validated)
    conjuncts, is_exact = compile_ir_conjuncts_to_sql(rewritten)
    return compiler.CompiledPredicate(conjuncts=conjuncts, is_exact=is_exact)


def _unsupported_expr(name: str = "x") -> pl.Expr:
    return unsupported(pl.col(name)) > 0


def _collect_concrete_ir_subclasses() -> set[type[Expr]]:
    found: set[type[Expr]] = set()
    stack: list[type[Expr]] = list(Expr.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if cls.__module__.startswith("polars_bigquery.core.compiler.ir.") and (
            cls not in _INTERMEDIATE_IR_BASES
        ):
            found.add(cls)
    return found


def _build_deep_and_chain(leaf: Expr, sibling: Expr, depth: int = 2_500) -> Expr:
    expr: Expr = leaf
    for _ in range(depth):
        expr = And(expr, sibling)
    return expr


def _build_deep_ternary_chain(
    leaf: Expr, predicate: Expr, truthy: Expr, depth: int = 2_500
) -> Expr:
    expr: Expr = leaf
    for _ in range(depth):
        expr = Ternary(predicate, truthy, expr)
    return expr


@pytest.mark.parametrize("bad_bq_types", [None, [], [("a", BQType.INT64)], 123, "a"])
def test_non_mapping_bq_types_raises_type_error(bad_bq_types) -> None:
    with pytest.raises(TypeError, match="Mapping"):
        compiler.compile_predicate(pl.col("a") == 1, bq_types=bad_bq_types)
    # Must raise before predicate serialization/parsing so errors cannot mask TypeError.
    with (
        patch.object(
            pl.expr.expr.ExprMetaNameSpace,
            "serialize",
            side_effect=pl.exceptions.ComputeError("cannot serialize UDF"),
        ) as mock_serialize,
        pytest.raises(TypeError, match="Mapping"),
    ):
        compiler.compile_predicate(pl.col("a") == 1, bq_types=bad_bq_types)
    mock_serialize.assert_not_called()
    with (
        patch.object(
            compiler,
            "json_to_ir",
            side_effect=AssertionError("json_to_ir should not run"),
        ),
        pytest.raises(TypeError, match="Mapping"),
    ):
        compiler._json_expr_to_compiled_predicate(
            {"Column": "a"}, bq_types=bad_bq_types
        )


@pytest.mark.parametrize(
    "bad_bq_types",
    [
        pytest.param(None, id="none"),
        pytest.param([], id="empty_list"),
        pytest.param([("a", BQType.INT64)], id="pair_list"),
        pytest.param(123, id="int"),
        pytest.param("a", id="str"),
    ],
)
def test_validate_ir_types_non_mapping_bq_types_raises_type_error(
    bad_bq_types: Any,
) -> None:
    with pytest.raises(TypeError, match="Mapping"):
        validate_ir_types(BoolLiteral(True), bq_types=bad_bq_types)


@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param("INT64", id="str"),
        pytest.param(None, id="none"),
        pytest.param(1, id="int"),
        pytest.param(pl.Int64, id="polars_dtype"),
    ],
)
def test_non_bq_type_column_value_raises_type_error(bad_value: Any) -> None:
    with pytest.raises(TypeError, match="BQType"):
        validate_ir_types(
            Eq(Column("a"), IntLiteral(1)),
            bq_types={"a": bad_value},  # type: ignore[dict-item]
        )


@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param("INT64", id="str"),
        pytest.param(None, id="none"),
        pytest.param(1, id="int"),
        pytest.param(pl.Int64, id="polars_dtype"),
    ],
)
def test_compile_predicate_non_bq_type_column_value_raises_type_error(
    bad_value: Any,
) -> None:
    with pytest.raises(TypeError, match="BQType"):
        compiler.compile_predicate(
            pl.col("a") == 1,
            bq_types={"a": bad_value},  # type: ignore[dict-item]
        )


def _collect_imported_modules(
    path: pathlib.Path, package_root: pathlib.Path
) -> set[str]:
    rel_parts = path.relative_to(package_root.parent).with_suffix("").parts
    pkg_parts = rel_parts[:-1]
    imported: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                if node.module:
                    base_parts = (*base_parts, *node.module.split("."))
                base = ".".join(base_parts)
            else:
                base = node.module or ""
            if base:
                imported.add(base)
            for alias in node.names:
                if alias.name != "*":
                    imported.add(f"{base}.{alias.name}" if base else alias.name)
    return imported


def test_compiler_import_boundaries() -> None:
    assert compiler.__file__ is not None
    compiler_root = pathlib.Path(compiler.__file__).resolve().parent
    package_root = compiler_root.parent.parent

    schema_free_files = [
        compiler_root / "_traversal.py",
        *(compiler_root / "ir").rglob("*.py"),
        *(compiler_root / "rewriter").rglob("*.py"),
        *(compiler_root / "sql").rglob("*.py"),
    ]
    assert len(schema_free_files) > 4
    forbidden_prefixes = (
        "polars",
        "polars_bigquery.core.types",
        "polars_bigquery.core.schema",
        "polars_bigquery.core.compiler.parser",
    )
    for path in schema_free_files:
        imported = _collect_imported_modules(path, package_root)
        violations = sorted(
            mod
            for mod in imported
            if any(
                mod == prefix or mod.startswith(f"{prefix}.")
                for prefix in forbidden_prefixes
            )
        )
        assert not violations, f"{path} imported forbidden module(s): {violations}"

    literals_module = "polars_bigquery.core.compiler._literals"
    literals_importers = {
        path
        for path in package_root.rglob("*.py")
        if any(
            mod == literals_module or mod.startswith(f"{literals_module}.")
            for mod in _collect_imported_modules(path, package_root)
        )
    }
    assert literals_importers == {
        compiler_root / "parser" / "list_.py",
        compiler_root / "datatypes.py",
    }


@pytest.mark.parametrize(
    "cast_table",
    [
        pytest.param(_COMMON_SUPERTYPE_CASTS, id="common_supertype"),
        pytest.param(_IS_IN_IMPLICIT_CASTS, id="is_in"),
    ],
)
def test_cast_tables_are_frozen(
    cast_table: Mapping[tuple[BQType, BQType], BQType],
) -> None:
    assert isinstance(cast_table, types.MappingProxyType)
    with pytest.raises(TypeError):
        cast_table[(BQType.BOOL, BQType.INT64)] = BQType.INT64  # type: ignore[index]


@pytest.mark.parametrize("implicit_casts", _CAST_TABLES)
@pytest.mark.parametrize("bq_type", _NON_OPAQUE_BQ_TYPES, ids=lambda t: t.name)
def test_resolve_implicit_cast_same_non_opaque_type(
    implicit_casts: Mapping[tuple[BQType, BQType], BQType],
    bq_type: BQType,
) -> None:
    assert (
        _resolve_implicit_cast(bq_type, bq_type, implicit_casts=implicit_casts)
        is bq_type
    )


@pytest.mark.parametrize("implicit_casts", _CAST_TABLES)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        pytest.param(left, right, id=f"{left.name}-{right.name}")
        for left, right in _OPAQUE_BQ_TYPE_PAIRS
    ],
)
def test_resolve_implicit_cast_rejects_opaque_operands(
    implicit_casts: Mapping[tuple[BQType, BQType], BQType],
    left: BQType,
    right: BQType,
) -> None:
    assert _resolve_implicit_cast(left, right, implicit_casts=implicit_casts) is None


@pytest.mark.parametrize(
    ("implicit_casts", "left", "right", "expected"),
    [
        *[
            pytest.param(
                _COMMON_SUPERTYPE_CASTS,
                left,
                right,
                expected,
                id=f"common_supertype-{left.name}-{right.name}",
            )
            for (left, right), expected in (
                _EXPECTED_COMMON_SUPERTYPE_CROSS_CASTS.items()
            )
        ],
        *[
            pytest.param(
                _IS_IN_IMPLICIT_CASTS,
                left,
                right,
                expected,
                id=f"is_in-{left.name}-{right.name}",
            )
            for (left, right), expected in _EXPECTED_IS_IN_CROSS_CASTS.items()
        ],
    ],
)
def test_resolve_implicit_cast_allowed_cross_type_pairs(
    implicit_casts: Mapping[tuple[BQType, BQType], BQType],
    left: BQType,
    right: BQType,
    expected: BQType,
) -> None:
    assert (
        _resolve_implicit_cast(left, right, implicit_casts=implicit_casts) is expected
    )


@pytest.mark.parametrize(
    ("implicit_casts", "left", "right"),
    _DISALLOWED_CROSS_TYPE_CAST_CASES,
)
def test_resolve_implicit_cast_disallowed_cross_type_pairs(
    implicit_casts: Mapping[tuple[BQType, BQType], BQType],
    left: BQType,
    right: BQType,
) -> None:
    assert _resolve_implicit_cast(left, right, implicit_casts=implicit_casts) is None


def test_all_concrete_ir_subclasses_are_registered_in_validate_node() -> None:
    concrete = _collect_concrete_ir_subclasses()
    assert len(concrete) == 35
    assert concrete <= set(_validate_node.registry)


def test_unknown_ir_subclass_fails_closed(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    @dataclasses.dataclass(frozen=True)
    class _SyntheticExpr(Expr):
        def children(self) -> tuple[Expr, ...]:
            return ()

    result = validate_ir_types(_SyntheticExpr(), bq_types={})
    assert isinstance(result, Unsupported) and result.operands == ()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): _SyntheticExpr:type_mismatch x 1"
    ]


def test_shared_literal_helpers_and_stage1_stage2_parity() -> None:
    naive_ts = TimestampLiteral(ticks=1000, unit=TimestampUnit.MICROSECONDS, tz=None)
    utc_ts = TimestampLiteral(ticks=1000, unit=TimestampUnit.MICROSECONDS, tz="UTC")
    offset_ts = TimestampLiteral(
        ticks=2000, unit=TimestampUnit.MILLISECONDS, tz="+00:00"
    )

    assert scalar_literal_bq_type(BoolLiteral(True)) is BQType.BOOL
    assert scalar_literal_bq_type(IntLiteral(42)) is BQType.INT64
    assert scalar_literal_bq_type(FloatLiteral(1.5)) is BQType.FLOAT64
    assert scalar_literal_bq_type(FloatLiteral(math.inf)) is BQType.FLOAT64
    assert scalar_literal_bq_type(FloatLiteral(-math.inf)) is BQType.FLOAT64
    assert scalar_literal_bq_type(StringLiteral("")) is BQType.STRING
    assert scalar_literal_bq_type(DateLiteral(10)) is BQType.DATE
    assert scalar_literal_bq_type(naive_ts) is BQType.DATETIME
    assert scalar_literal_bq_type(utc_ts) is BQType.TIMESTAMP
    assert scalar_literal_bq_type(offset_ts) is BQType.TIMESTAMP

    for invalid_node in (
        NullLiteral(),
        ListLiteral(values=(IntLiteral(1),)),
        FloatLiteral(math.nan),
        Column("a"),
        Unsupported(),
    ):
        assert scalar_literal_bq_type(invalid_node) is None

    valid_lists: list[tuple[tuple[Literal, ...], BQType]] = [
        ((BoolLiteral(True), BoolLiteral(False)), BQType.BOOL),
        ((IntLiteral(1), IntLiteral(2)), BQType.INT64),
        ((FloatLiteral(1.0), FloatLiteral(math.inf)), BQType.FLOAT64),
        ((StringLiteral(""), StringLiteral("x")), BQType.STRING),
        ((DateLiteral(1), DateLiteral(2)), BQType.DATE),
        ((naive_ts, naive_ts), BQType.DATETIME),
        ((utc_ts, offset_ts), BQType.TIMESTAMP),
    ]
    for values, expected_type in valid_lists:
        assert list_literal_element_type(values) is expected_type
        assert construct_list_literal(values) == ListLiteral(values=values)
        is_in_node = IsIn(Column("c"), ListLiteral(values=values))
        assert validate_ir_types(is_in_node, bq_types={"c": expected_type}) == (
            is_in_node
        )

    invalid_lists: list[tuple[Expr, ...]] = [
        (),
        (IntLiteral(1), FloatLiteral(1.0)),
        (IntLiteral(1), StringLiteral("1")),
        (IntLiteral(1), NullLiteral()),
        (ListLiteral(values=(IntLiteral(1),)),),
        (FloatLiteral(1.0), FloatLiteral(math.nan)),
        (naive_ts, utc_ts),
        (Column("x"),),
    ]
    for values in invalid_lists:
        assert list_literal_element_type(values) is None
        assert construct_list_literal(values) == Unsupported()
        if all(isinstance(v, Literal) for v in values):
            lit_values = tuple(v for v in values if isinstance(v, Literal))
            for col_type in (BQType.INT64, BQType.FLOAT64, BQType.TIMESTAMP):
                assert (
                    validate_ir_types(
                        IsIn(Column("c"), ListLiteral(values=lit_values)),
                        bq_types={"c": col_type},
                    )
                    == Unsupported()
                )


def test_coalesce_empty_operands_degrades() -> None:
    assert validate_ir_types(Coalesce(operands=()), bq_types={}) == Unsupported()


def test_coalesce_single_opaque_operand_degrades() -> None:
    assert (
        validate_ir_types(
            Coalesce(operands=(Column("j"),)), bq_types={"j": BQType.JSON}
        )
        == Unsupported()
    )


def test_coalesce_triple_numeric_mismatch_logs_type_mismatch(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    bq_types = {
        "i": BQType.INT64,
        "f": BQType.FLOAT64,
        "n": BQType.NUMERIC,
    }
    res = validate_ir_types(
        Eq(
            Coalesce(operands=(Column("i"), Column("f"), Column("n"))),
            IntLiteral(1),
        ),
        bq_types=bq_types,
    )
    assert res == Unsupported()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): Coalesce:type_mismatch[FLOAT64,NUMERIC] x 1"
    ]


@pytest.mark.parametrize(
    ("raw_root", "bq_types"),
    [
        pytest.param(NullLiteral(), {}, id="null_literal"),
        pytest.param(ListLiteral(values=(IntLiteral(1),)), {}, id="list_literal"),
        pytest.param(Column("c"), {"c": BQType.INT64}, id="int64_column"),
        pytest.param(Column("c"), {"c": BQType.STRING}, id="string_column"),
        pytest.param(Column("c"), {"c": BQType.JSON}, id="json_column"),
        pytest.param(Column("c"), {"c": BQType.ARRAY}, id="array_column"),
    ],
)
def test_non_bool_root_degrades(raw_root: Expr, bq_types: Mapping[str, BQType]) -> None:
    assert validate_ir_types(raw_root, bq_types=bq_types) == Unsupported()
    assert _compile_ir(raw_root, bq_types=bq_types) == compiler.CompiledPredicate(
        (), False
    )


@pytest.mark.parametrize(
    ("expr", "bq_types"),
    [
        pytest.param((pl.col("i") & 1) == 1, {"i": BQType.INT64}, id="bitwise_and"),
        pytest.param((pl.col("i") | 1) == 1, {"i": BQType.INT64}, id="bitwise_or"),
        pytest.param(~pl.col("i"), {"i": BQType.INT64}, id="bitwise_not"),
        pytest.param(
            pl.lit(True) | pl.col("i"), {"i": BQType.INT64}, id="or_with_int64"
        ),
        pytest.param(
            pl.lit(False) & pl.col("i"), {"i": BQType.INT64}, id="and_with_int64"
        ),
        pytest.param(pl.col("i"), {"i": BQType.INT64}, id="int64_col"),
        pytest.param(pl.col("s"), {"s": BQType.STRING}, id="string_col"),
        pytest.param(pl.col("j"), {"j": BQType.JSON}, id="json_col"),
        pytest.param(pl.col("arr"), {"arr": BQType.ARRAY}, id="array_col"),
    ],
)
def test_compile_predicate_degrades_bitwise_and_non_bool_roots(
    expr: pl.Expr, bq_types: Mapping[str, BQType]
) -> None:
    assert compiler.compile_predicate(expr, bq_types=bq_types) == (
        compiler.CompiledPredicate((), False)
    )


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        pytest.param(
            pl.lit(True) & pl.lit(None),
            compiler.CompiledPredicate((), False),
            id="and_true_null_degrades",
        ),
        pytest.param(
            pl.lit(True) & pl.when(pl.col("b") == 2).then(None),
            compiler.CompiledPredicate((), False),
            id="and_true_when_null_degrades",
        ),
        pytest.param(
            (pl.lit(True) & pl.lit(None)) | (pl.lit(True) & pl.lit(None)),
            compiler.CompiledPredicate(("(NULL OR NULL)",), True),
            id="or_null_null_kept_after_rewrite",
        ),
        pytest.param(
            ((pl.lit(True) & pl.lit(None)) & (pl.lit(True) & pl.lit(None))).is_null(),
            compiler.CompiledPredicate(("((NULL AND NULL) IS NULL)",), True),
            id="is_null_over_and_null_null_kept",
        ),
    ],
)
def test_compile_predicate_post_rewrite_null_guards(
    expr: pl.Expr,
    expected: compiler.CompiledPredicate,
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    assert compiler.compile_predicate(expr, bq_types=int_pair_bq_types) == expected


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(Or(BoolLiteral(True), Column("i")), id="or_with_int64"),
        pytest.param(And(BoolLiteral(False), Column("i")), id="and_with_int64"),
    ],
)
def test_boolean_op_with_non_bool_operand_degrades(expr: Expr) -> None:
    bq_types = {"i": BQType.INT64}
    assert validate_ir_types(expr, bq_types=bq_types) == Unsupported()
    assert _compile_ir(expr, bq_types=bq_types) == compiler.CompiledPredicate((), False)


def test_and_with_unsupported_preserves_partial_pushdown(
    bool_bq_types: Mapping[str, BQType],
) -> None:
    expr = And(Column("flag"), Unsupported())
    assert validate_ir_types(expr, bq_types=bool_bq_types) == expr
    assert _compile_ir(expr, bq_types=bool_bq_types) == compiler.CompiledPredicate(
        ("`flag`",), False
    )


def test_not_or_with_unsupported_preserves_de_morgan_partial_pushdown(
    bool_bq_types: Mapping[str, BQType],
) -> None:
    expr = Not(Or(Column("flag"), Unsupported()))
    assert _compile_ir(expr, bq_types=bool_bq_types) == compiler.CompiledPredicate(
        ("(NOT `flag`)",), False
    )


@pytest.mark.parametrize(
    ("op_cls", "left", "right"),
    [
        pytest.param(And, Column("flag"), NullLiteral(), id="and_bool_null"),
        pytest.param(And, NullLiteral(), Column("flag"), id="and_null_bool"),
        pytest.param(Or, Column("flag"), NullLiteral(), id="or_bool_null"),
        pytest.param(Or, NullLiteral(), Column("flag"), id="or_null_bool"),
    ],
)
def test_boolean_op_with_bool_and_null_is_retained(
    op_cls: type[And | Or],
    left: Expr,
    right: Expr,
    bool_bq_types: Mapping[str, BQType],
) -> None:
    expr = op_cls(left, right)
    assert validate_ir_types(expr, bq_types=bool_bq_types) == expr


@pytest.mark.parametrize("op_cls", [And, Or], ids=lambda cls: cls.__name__)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        pytest.param(Unsupported(), Unsupported(), id="unsupported_unsupported"),
        pytest.param(Unsupported(), NullLiteral(), id="unsupported_null"),
        pytest.param(NullLiteral(), Unsupported(), id="null_unsupported"),
    ],
)
def test_boolean_op_without_bool_and_with_unsupported_degrades_silently(
    op_cls: type[And | Or],
    left: Expr,
    right: Expr,
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert validate_ir_types(op_cls(left, right), bq_types={}) == Unsupported()
    assert datatypes_caplog.messages == []


@pytest.mark.parametrize("op_cls", [And, Or], ids=lambda cls: cls.__name__)
def test_boolean_op_with_two_nulls_degrades_with_type_mismatch(
    op_cls: type[And | Or],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert (
        validate_ir_types(op_cls(NullLiteral(), NullLiteral()), bq_types={})
        == Unsupported()
    )
    assert datatypes_caplog.messages == [
        f"Predicate type validation degraded 1 node(s): {op_cls.__name__}:type_mismatch[NULL,NULL] x 1"
    ]


def test_not_unsupported_degrades_silently(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert validate_ir_types(Not(Unsupported()), bq_types={}) == Unsupported()
    assert datatypes_caplog.messages == []


def test_not_null_degrades_with_type_mismatch(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert validate_ir_types(Not(NullLiteral()), bq_types={}) == Unsupported()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): Not:type_mismatch[NULL] x 1"
    ]


@pytest.mark.parametrize("null_cls", [IsNull, IsNotNull], ids=lambda cls: cls.__name__)
def test_null_check_over_bool_with_unsupported_degrades_silently(
    null_cls: type[IsNull | IsNotNull],
    bool_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    expr = null_cls(And(Column("flag"), Unsupported()))
    assert validate_ir_types(expr, bq_types=bool_bq_types) == Unsupported()
    assert datatypes_caplog.messages == []


@pytest.mark.parametrize(
    ("bad_pred", "bq_types"),
    [
        pytest.param(Column("a"), {"a": BQType.INT64}, id="int64_predicate"),
        pytest.param(NullLiteral(), {}, id="null_predicate"),
        pytest.param(Column("j"), {"j": BQType.JSON}, id="json_predicate"),
    ],
)
def test_ternary_rejects_non_bool_predicate(
    bad_pred: Expr, bq_types: Mapping[str, BQType]
) -> None:
    assert (
        validate_ir_types(
            Ternary(bad_pred, BoolLiteral(True), BoolLiteral(False)),
            bq_types=bq_types,
        )
        == Unsupported()
    )


def test_ternary_case1_opaque_branch_logs_type_mismatch(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    bq_types = {"a": BQType.INT64, "j": BQType.JSON}
    assert (
        validate_ir_types(
            Ternary(Eq(Column("a"), IntLiteral(1)), Unsupported(), Column("j")),
            bq_types=bq_types,
        )
        == Unsupported()
    )
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): Ternary:type_mismatch[JSON] x 1"
    ]


def test_ternary_case2_both_unsupported_degrades_silently(
    int_pair_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert (
        validate_ir_types(
            Ternary(Eq(Column("a"), IntLiteral(1)), Unsupported(), Unsupported()),
            bq_types=int_pair_bq_types,
        )
        == Unsupported()
    )
    assert datatypes_caplog.messages == []


def test_ternary_case3_all_null_root_compiles_to_empty(
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    expr = Ternary(
        Eq(Column("a"), IntLiteral(1)),
        NullLiteral(),
        Ternary(Eq(Column("b"), IntLiteral(2)), NullLiteral(), NullLiteral()),
    )
    assert _compile_ir(expr, bq_types=int_pair_bq_types) == compiler.CompiledPredicate(
        (), False
    )


def test_compile_predicate_ternary_all_null_chain_degrades(
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    expr = pl.when(pl.col("a") == 1).then(None).when(pl.col("b") == 2).then(None)
    assert compiler.compile_predicate(
        expr, bq_types=int_pair_bq_types
    ) == compiler.CompiledPredicate((), False)


@pytest.mark.parametrize(
    ("truthy", "falsy"),
    [
        pytest.param(Unsupported(), BoolLiteral(True), id="unsupported_bool"),
        pytest.param(BoolLiteral(True), Unsupported(), id="bool_unsupported"),
        pytest.param(Unsupported(), NullLiteral(), id="unsupported_null"),
        pytest.param(NullLiteral(), Unsupported(), id="null_unsupported"),
    ],
)
def test_ternary_case4_bool_or_null_with_unsupported_is_retained(
    truthy: Expr,
    falsy: Expr,
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    node = Ternary(Eq(Column("a"), IntLiteral(1)), truthy, falsy)
    assert validate_ir_types(node, bq_types=int_pair_bq_types) == node


def test_ternary_case4_unsupported_predicate_preserves_partial_pushdown(
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    node = Ternary(
        Unsupported(),
        Eq(Column("a"), IntLiteral(1)),
        Eq(Column("b"), IntLiteral(2)),
    )
    assert validate_ir_types(node, bq_types=int_pair_bq_types) == node


@pytest.mark.parametrize(
    ("truthy", "falsy"),
    [
        pytest.param(Unsupported(), StringLiteral("ok"), id="unsupported_string"),
        pytest.param(StringLiteral("ok"), Unsupported(), id="string_unsupported"),
    ],
)
def test_ternary_case5_non_bool_scalar_with_unsupported_degrades_silently(
    truthy: Expr,
    falsy: Expr,
    int_pair_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    node = Ternary(Eq(Column("a"), IntLiteral(1)), truthy, falsy)
    assert validate_ir_types(node, bq_types=int_pair_bq_types) == Unsupported()
    assert datatypes_caplog.messages == []


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.lit("ok"))
            .when(_unsupported_expr())
            .then(None)
            == "ok",
            id="case3_inner_unsupported_pred",
        ),
        pytest.param(
            pl.when(pl.col("a") == 1)
            .then(pl.lit("ok"))
            .when(pl.col("b") == 2)
            .then(_unsupported_expr())
            .otherwise(None)
            == "ok",
            id="case6_inner_unsupported_branch",
        ),
    ],
)
def test_compile_predicate_ternary_non_bool_chain_with_unsupported_degrades_silently(
    expr: pl.Expr,
    int_pair_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert compiler.compile_predicate(
        expr, bq_types=int_pair_bq_types
    ) == compiler.CompiledPredicate((), False)
    assert datatypes_caplog.messages == []


def test_compile_predicate_ternary_bool_chain_with_unsupported_is_inexact(
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    expr = pl.when(pl.col("a") == 1).then(True).when(_unsupported_expr()).then(None)
    assert (
        compiler.compile_predicate(expr, bq_types=int_pair_bq_types).is_exact is False
    )


def test_ternary_case3_inner_null_with_unsupported_propagates_has_unsupported(
    int_pair_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    expr = IsNull(
        Ternary(
            Eq(Column("a"), IntLiteral(1)),
            BoolLiteral(True),
            Ternary(Unsupported(), NullLiteral(), NullLiteral()),
        )
    )
    assert validate_ir_types(expr, bq_types=int_pair_bq_types) == Unsupported()
    assert datatypes_caplog.messages == []


def test_ternary_wrapped_non_bool_chain_with_all_null_tail_compiles_case_when(
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    compiled = _compile_ir(
        Eq(
            Ternary(
                Eq(Column("a"), IntLiteral(1)),
                StringLiteral("ok"),
                Ternary(Eq(Column("b"), IntLiteral(2)), NullLiteral(), NullLiteral()),
            ),
            StringLiteral("ok"),
        ),
        bq_types=int_pair_bq_types,
    )
    assert compiled.is_exact is True
    assert "CASE WHEN" in compiled.sql


def test_compile_predicate_ternary_wrapped_non_bool_chain_compiles_case_when(
    int_pair_bq_types: Mapping[str, BQType],
) -> None:
    expr = (
        pl.when(pl.col("a") == 1).then(pl.lit("ok")).when(pl.col("b") == 2).then(None)
        == "ok"
    )
    compiled = compiler.compile_predicate(expr, bq_types=int_pair_bq_types)
    assert compiled.is_exact is True
    assert "CASE WHEN" in compiled.sql


def test_ternary_case6_mismatched_scalars_logs_type_mismatch(
    int_pair_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    expr = Ternary(Eq(Column("a"), IntLiteral(1)), StringLiteral("ok"), IntLiteral(1))
    assert validate_ir_types(expr, bq_types=int_pair_bq_types) == Unsupported()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): Ternary:type_mismatch[STRING,INT64] x 1"
    ]


def test_when_is_explicitly_registered_in_validate_node() -> None:
    assert When in _validate_node.registry


def test_when_node_degrades_with_type_mismatch(
    bool_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    expr = When(operands=(Column("flag"), BoolLiteral(True), BoolLiteral(False)))
    assert validate_ir_types(expr, bq_types=bool_bq_types) == Unsupported()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): When:type_mismatch x 1"
    ]


@pytest.mark.parametrize(
    ("null_cls", "sql_op"),
    [
        pytest.param(IsNull, "IS NULL", id="is_null"),
        pytest.param(IsNotNull, "IS NOT NULL", id="is_not_null"),
    ],
)
@pytest.mark.parametrize(
    "bq_type",
    [BQType.JSON, BQType.GEOGRAPHY, BQType.STRUCT],
    ids=lambda t: t.name,
)
def test_null_check_allows_non_array_opaque_column(
    null_cls: type[IsNull | IsNotNull],
    sql_op: str,
    bq_type: BQType,
) -> None:
    assert _compile_ir(
        null_cls(Column("c")), bq_types={"c": bq_type}
    ) == compiler.CompiledPredicate((f"(`c` {sql_op})",), True)


@pytest.mark.parametrize(
    ("expr", "bq_types"),
    [
        pytest.param(
            IsNull(Column("arr")), {"arr": BQType.ARRAY}, id="is_null_array_column"
        ),
        pytest.param(
            IsNotNull(Column("arr")),
            {"arr": BQType.ARRAY},
            id="is_not_null_array_column",
        ),
        pytest.param(
            IsNull(ListLiteral(values=(IntLiteral(1),))),
            {},
            id="is_null_list_literal",
        ),
        pytest.param(
            IsNotNull(ListLiteral(values=(IntLiteral(1),))),
            {},
            id="is_not_null_list_literal",
        ),
    ],
)
def test_null_check_degrades_array_and_list_literal(
    expr: Expr,
    bq_types: Mapping[str, BQType],
) -> None:
    assert validate_ir_types(expr, bq_types=bq_types) == Unsupported()


@pytest.mark.parametrize(
    ("expr", "sql_op"),
    [
        pytest.param(pl.col("c").is_null(), "IS NULL", id="is_null"),
        pytest.param(pl.col("c").is_not_null(), "IS NOT NULL", id="is_not_null"),
    ],
)
@pytest.mark.parametrize(
    "bq_type",
    [BQType.JSON, BQType.GEOGRAPHY, BQType.STRUCT],
    ids=lambda t: t.name,
)
def test_compile_predicate_null_check_allows_non_array_opaque_column(
    expr: pl.Expr,
    sql_op: str,
    bq_type: BQType,
) -> None:
    assert compiler.compile_predicate(
        expr, bq_types={"c": bq_type}
    ) == compiler.CompiledPredicate((f"(`c` {sql_op})",), True)


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pl.col("arr").is_null(), id="is_null"),
        pytest.param(pl.col("arr").is_not_null(), id="is_not_null"),
    ],
)
def test_compile_predicate_null_check_degrades_array_column(expr: pl.Expr) -> None:
    assert compiler.compile_predicate(
        expr, bq_types={"arr": BQType.ARRAY}
    ) == compiler.CompiledPredicate((), False)


@pytest.mark.parametrize("bq_type", tuple(OPAQUE_BQ_TYPES), ids=lambda t: t.name)
@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pl.col("c") == "x", id="eq_literal"),
        pytest.param(pl.col("c") == pl.col("c"), id="eq_self"),
        pytest.param(pl.col("c").is_in(["x"]), id="is_in"),
        pytest.param(pl.col("c").str.contains("x", literal=True), id="str_contains"),
        pytest.param(pl.coalesce([pl.col("c"), pl.col("c")]) == "x", id="coalesce"),
        pytest.param(pl.col("c").fill_null("x") == "x", id="fill_null"),
        pytest.param(
            pl.when(pl.col("flag")).then(pl.col("c")).otherwise(None) == "x",
            id="when_then",
        ),
    ],
)
def test_compile_predicate_degrades_opaque_column_operations(
    bq_type: BQType, expr: pl.Expr
) -> None:
    assert compiler.compile_predicate(
        expr, bq_types={"c": bq_type, "flag": BQType.BOOL}
    ) == compiler.CompiledPredicate((), False)


@pytest.mark.parametrize(
    "cmp_cls", _ALL_COMPARISON_CLASSES, ids=lambda cls: cls.__name__
)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        pytest.param(Column("d"), Column("dt"), id="date_datetime"),
        pytest.param(Column("dt"), Column("d"), id="datetime_date"),
    ],
)
def test_date_datetime_comparison_implicitly_casts(
    cmp_cls: type[BinaryExpr],
    left: Expr,
    right: Expr,
) -> None:
    res = _compile_ir(
        cmp_cls(left, right), bq_types={"d": BQType.DATE, "dt": BQType.DATETIME}
    )
    assert res.is_exact is True and res.sql


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(
            Eq(Coalesce(operands=(Column("d"), Column("dt"))), Column("dt")),
            id="coalesce",
        ),
        pytest.param(
            Eq(FillNull(Column("d"), Column("dt")), Column("dt")),
            id="fill_null",
        ),
        pytest.param(
            Eq(Ternary(Column("flag"), Column("d"), Column("dt")), Column("dt")),
            id="ternary",
        ),
    ],
)
def test_date_datetime_supertype_operators_implicitly_cast(expr: Expr) -> None:
    bq_types = {"d": BQType.DATE, "dt": BQType.DATETIME, "flag": BQType.BOOL}
    assert _compile_ir(expr, bq_types=bq_types).is_exact is True


def test_is_in_rejects_date_datetime_cross_type() -> None:
    assert (
        validate_ir_types(
            IsIn(Column("dt"), ListLiteral(values=(DateLiteral(1),))),
            bq_types={"dt": BQType.DATETIME},
        )
        == Unsupported()
    )


@pytest.mark.parametrize(
    ("left_type", "right_type"),
    [
        pytest.param(BQType.DATE, BQType.TIMESTAMP, id="date_timestamp"),
        pytest.param(BQType.DATETIME, BQType.TIMESTAMP, id="datetime_timestamp"),
        pytest.param(BQType.DATE, BQType.TIME, id="date_time"),
        pytest.param(BQType.DATETIME, BQType.TIME, id="datetime_time"),
        pytest.param(BQType.TIMESTAMP, BQType.TIME, id="timestamp_time"),
    ],
)
def test_comparison_degrades_incompatible_temporal_types(
    left_type: BQType, right_type: BQType
) -> None:
    assert (
        validate_ir_types(
            Eq(Column("a"), Column("b")),
            bq_types={"a": left_type, "b": right_type},
        )
        == Unsupported()
    )


@pytest.mark.parametrize(
    "cmp_cls", _ALL_COMPARISON_CLASSES, ids=lambda cls: cls.__name__
)
@pytest.mark.parametrize(
    "lit",
    [
        pytest.param(FloatLiteral(10.0), id="float64_10"),
        pytest.param(FloatLiteral(math.inf), id="float64_pos_inf"),
        pytest.param(FloatLiteral(-math.inf), id="float64_neg_inf"),
    ],
)
@pytest.mark.parametrize("col_on_left", [True, False], ids=["col_lhs", "col_rhs"])
def test_float64_case1_int64_vs_non_nan_float_literal_is_exact(
    cmp_cls: type[BinaryExpr],
    lit: Expr,
    col_on_left: bool,
) -> None:
    expr = cmp_cls(Column("i"), lit) if col_on_left else cmp_cls(lit, Column("i"))
    res = _compile_ir(expr, bq_types={"i": BQType.INT64})
    assert res.is_exact is True and "IS_NAN" not in res.sql


def test_float64_case1_composite_non_nan_fill_null_is_exact() -> None:
    res = _compile_ir(
        Gt(FillNull(Column("i"), FloatLiteral(1.0)), FloatLiteral(0.0)),
        bq_types={"i": BQType.INT64},
    )
    assert res.is_exact is True


@pytest.mark.parametrize(
    "left_expr",
    [
        pytest.param(Column("f"), id="float_column"),
        pytest.param(FillNull(Column("f"), FloatLiteral(0.0)), id="float_fill_null"),
    ],
)
@pytest.mark.parametrize("lit", _NON_NAN_FLOAT_COMPARISON_LITERALS)
@pytest.mark.parametrize("safe_cls", [Eq, NotEq, Lt, LtEq], ids=lambda c: c.__name__)
def test_float64_case2_left_can_be_nan_safe_ops_are_exact(
    left_expr: Expr,
    lit: Expr,
    safe_cls: type[BinaryExpr],
) -> None:
    assert (
        _compile_ir(safe_cls(left_expr, lit), bq_types={"f": BQType.FLOAT64}).is_exact
        is True
    )


@pytest.mark.parametrize(
    "left_expr",
    [
        pytest.param(Column("f"), id="float_column"),
        pytest.param(FillNull(Column("f"), FloatLiteral(0.0)), id="float_fill_null"),
    ],
)
@pytest.mark.parametrize("lit", _NON_NAN_FLOAT_COMPARISON_LITERALS)
@pytest.mark.parametrize("unsafe_cls", [Gt, GtEq], ids=lambda c: c.__name__)
def test_float64_case2_left_can_be_nan_unsafe_ops_degrade(
    left_expr: Expr,
    lit: Expr,
    unsafe_cls: type[BinaryExpr],
) -> None:
    assert (
        validate_ir_types(unsafe_cls(left_expr, lit), bq_types={"f": BQType.FLOAT64})
        == Unsupported()
    )


@pytest.mark.parametrize(
    "right_expr",
    [
        pytest.param(Column("f"), id="float_column"),
        pytest.param(FillNull(Column("f"), FloatLiteral(0.0)), id="float_fill_null"),
    ],
)
@pytest.mark.parametrize("lit", _NON_NAN_FLOAT_COMPARISON_LITERALS)
@pytest.mark.parametrize("safe_cls", [Eq, NotEq, Gt, GtEq], ids=lambda c: c.__name__)
def test_float64_case3_right_can_be_nan_safe_ops_are_exact(
    right_expr: Expr,
    lit: Expr,
    safe_cls: type[BinaryExpr],
) -> None:
    assert (
        _compile_ir(safe_cls(lit, right_expr), bq_types={"f": BQType.FLOAT64}).is_exact
        is True
    )


@pytest.mark.parametrize(
    "right_expr",
    [
        pytest.param(Column("f"), id="float_column"),
        pytest.param(FillNull(Column("f"), FloatLiteral(0.0)), id="float_fill_null"),
    ],
)
@pytest.mark.parametrize("lit", _NON_NAN_FLOAT_COMPARISON_LITERALS)
@pytest.mark.parametrize("unsafe_cls", [Lt, LtEq], ids=lambda c: c.__name__)
def test_float64_case3_right_can_be_nan_unsafe_ops_degrade(
    right_expr: Expr,
    lit: Expr,
    unsafe_cls: type[BinaryExpr],
) -> None:
    assert (
        validate_ir_types(unsafe_cls(lit, right_expr), bq_types={"f": BQType.FLOAT64})
        == Unsupported()
    )


@pytest.mark.parametrize(
    ("left_type", "right_type"),
    [
        pytest.param(BQType.FLOAT64, BQType.FLOAT64, id="float64_float64"),
        pytest.param(BQType.FLOAT64, BQType.INT64, id="float64_int64"),
        pytest.param(BQType.INT64, BQType.FLOAT64, id="int64_float64"),
    ],
)
@pytest.mark.parametrize(
    "cmp_cls", _ALL_COMPARISON_CLASSES, ids=lambda cls: cls.__name__
)
def test_float64_case4_non_literal_comparisons_degrade_and_log(
    left_type: BQType,
    right_type: BQType,
    cmp_cls: type[BinaryExpr],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert (
        validate_ir_types(
            cmp_cls(Column("lhs"), Column("rhs")),
            bq_types={"lhs": left_type, "rhs": right_type},
        )
        == Unsupported()
    )
    assert datatypes_caplog.messages == [
        f"Predicate type validation degraded 1 node(s): {cmp_cls.__name__}:float64_comparison[{left_type.name},{right_type.name}] x 1"
    ]


@pytest.mark.parametrize(
    "pred_cls",
    [IsNan, IsNotNan, IsInfinite, IsFinite],
    ids=lambda cls: cls.__name__,
)
@pytest.mark.parametrize(
    "bq_type", [BQType.FLOAT64, BQType.INT64], ids=lambda t: t.name
)
def test_float_predicate_accepts_float64_and_int64(
    pred_cls: type[IsNan | IsNotNan | IsInfinite | IsFinite],
    bq_type: BQType,
) -> None:
    node = pred_cls(Column("c"))
    assert validate_ir_types(node, bq_types={"c": bq_type}) == node


@pytest.mark.parametrize(
    "pred_cls",
    [IsNan, IsNotNan, IsInfinite, IsFinite],
    ids=lambda cls: cls.__name__,
)
@pytest.mark.parametrize("bq_type", _NON_FLOAT_PREDICATE_BQ_TYPES, ids=lambda t: t.name)
def test_float_predicate_degrades_other_types(
    pred_cls: type[IsNan | IsNotNan | IsInfinite | IsFinite],
    bq_type: BQType,
) -> None:
    assert validate_ir_types(pred_cls(Column("c")), bq_types={"c": bq_type}) == (
        Unsupported()
    )


@pytest.mark.parametrize(
    ("node", "bq_types"),
    [
        pytest.param(IsNan(FloatLiteral(math.nan)), {}, id="is_nan"),
        pytest.param(
            Eq(FillNull(Column("i"), FloatLiteral(math.nan)), FloatLiteral(5.0)),
            {"i": BQType.INT64},
            id="fill_null",
        ),
        pytest.param(
            Eq(Column("f"), FloatLiteral(math.nan)),
            {"f": BQType.FLOAT64},
            id="eq",
        ),
    ],
)
def test_float_nan_literal_degrades_at_leaf(
    node: Expr,
    bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert validate_ir_types(node, bq_types=bq_types) == Unsupported()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): FloatLiteral:type_mismatch[FLOAT64] x 1"
    ]


@pytest.mark.parametrize("fill_val", [0, 1], ids=["zero", "one"])
@pytest.mark.parametrize("bq_type", _NUMERIC_FILL_NULL_BQ_TYPES, ids=lambda t: t.name)
def test_fill_null_int_literal_accepts_numeric_types(
    fill_val: int, bq_type: BQType
) -> None:
    compiled = _compile_ir(
        Eq(FillNull(Column("c"), IntLiteral(fill_val)), IntLiteral(0)),
        bq_types={"c": bq_type},
    )
    assert compiled.is_exact is True and "IFNULL" in compiled.sql


@pytest.mark.parametrize("fill_val", [0, 1], ids=["zero", "one"])
@pytest.mark.parametrize(
    "bq_type", _NON_NUMERIC_FILL_NULL_BQ_TYPES, ids=lambda t: t.name
)
def test_fill_null_int_literal_degrades_non_numeric_types(
    fill_val: int, bq_type: BQType
) -> None:
    compiled = _compile_ir(
        Eq(FillNull(Column("c"), IntLiteral(fill_val)), IntLiteral(0)),
        bq_types={"c": bq_type},
    )
    assert compiled == compiler.CompiledPredicate((), False)


@pytest.mark.parametrize(
    ("expr", "bq_types"),
    [
        pytest.param(
            Eq(FillNull(Column("s"), StringLiteral("fallback")), StringLiteral("x")),
            {"s": BQType.STRING},
            id="string",
        ),
        pytest.param(
            Eq(FillNull(Column("b"), BoolLiteral(False)), BoolLiteral(True)),
            {"b": BQType.BOOL},
            id="bool",
        ),
    ],
)
def test_fill_null_matching_scalar_compiles_exact(
    expr: Expr, bq_types: Mapping[str, BQType]
) -> None:
    assert _compile_ir(expr, bq_types=bq_types).is_exact is True


def test_fill_null_with_null_fallback_degrades() -> None:
    assert (
        validate_ir_types(
            Eq(FillNull(Column("s"), NullLiteral()), StringLiteral("x")),
            bq_types={"s": BQType.STRING},
        )
        == Unsupported()
    )


@pytest.mark.parametrize("strategy", ["zero", "one"])
@pytest.mark.parametrize("bq_type", _NUMERIC_FILL_NULL_BQ_TYPES, ids=lambda t: t.name)
def test_compile_predicate_fill_null_strategy_accepts_numeric_types(
    strategy: str, bq_type: BQType
) -> None:
    compiled = compiler.compile_predicate(
        pl.col("c").fill_null(strategy=strategy) == 0,  # type: ignore[arg-type]
        bq_types={"c": bq_type},
    )
    assert compiled.is_exact is True and "IFNULL" in compiled.sql


@pytest.mark.parametrize("strategy", ["zero", "one"])
@pytest.mark.parametrize(
    "bq_type", _NON_NUMERIC_FILL_NULL_BQ_TYPES, ids=lambda t: t.name
)
def test_compile_predicate_fill_null_strategy_degrades_non_numeric_types(
    strategy: str, bq_type: BQType
) -> None:
    compiled = compiler.compile_predicate(
        pl.col("c").fill_null(strategy=strategy) == 0,  # type: ignore[arg-type]
        bq_types={"c": bq_type},
    )
    assert compiled == compiler.CompiledPredicate((), False)


@pytest.mark.parametrize(
    ("expr", "bq_types"),
    [
        pytest.param(
            pl.col("s").fill_null("fallback") == "x",
            {"s": BQType.STRING},
            id="string",
        ),
        pytest.param(
            pl.col("b").fill_null(False) == True,
            {"b": BQType.BOOL},
            id="bool",
        ),
    ],
)
def test_compile_predicate_fill_null_matching_scalar_compiles_exact(
    expr: pl.Expr, bq_types: Mapping[str, BQType]
) -> None:
    assert compiler.compile_predicate(expr, bq_types=bq_types).is_exact is True


@pytest.mark.parametrize(
    "unary_cls", [Uppercase, Lowercase], ids=lambda cls: cls.__name__
)
def test_string_unary_op_accepts_string(
    unary_cls: type[Uppercase | Lowercase],
) -> None:
    node = Eq(unary_cls(Column("c")), StringLiteral("X"))
    assert validate_ir_types(node, bq_types={"c": BQType.STRING}) == node


@pytest.mark.parametrize(
    "unary_cls", [Uppercase, Lowercase], ids=lambda cls: cls.__name__
)
@pytest.mark.parametrize("bq_type", _NON_STRING_BQ_TYPES, ids=lambda t: t.name)
def test_string_unary_op_degrades_non_string(
    unary_cls: type[Uppercase | Lowercase],
    bq_type: BQType,
) -> None:
    node = Eq(unary_cls(Column("c")), StringLiteral("X"))
    assert validate_ir_types(node, bq_types={"c": bq_type}) == Unsupported()


@pytest.mark.parametrize(
    "bin_cls", [StartsWith, EndsWith, Contains], ids=lambda cls: cls.__name__
)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        pytest.param(Column("c"), StringLiteral("x"), id="column_lhs"),
        pytest.param(StringLiteral("x"), Column("c"), id="column_rhs"),
    ],
)
def test_string_binary_op_accepts_string(
    bin_cls: type[StartsWith | EndsWith | Contains],
    left: Expr,
    right: Expr,
) -> None:
    node = bin_cls(left, right)
    assert validate_ir_types(node, bq_types={"c": BQType.STRING}) == node


@pytest.mark.parametrize(
    "bin_cls", [StartsWith, EndsWith, Contains], ids=lambda cls: cls.__name__
)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        pytest.param(Column("c"), StringLiteral("x"), id="column_lhs"),
        pytest.param(StringLiteral("x"), Column("c"), id="column_rhs"),
    ],
)
@pytest.mark.parametrize("bq_type", _NON_STRING_BQ_TYPES, ids=lambda t: t.name)
def test_string_binary_op_degrades_non_string(
    bin_cls: type[StartsWith | EndsWith | Contains],
    left: Expr,
    right: Expr,
    bq_type: BQType,
) -> None:
    assert validate_ir_types(bin_cls(left, right), bq_types={"c": bq_type}) == (
        Unsupported()
    )


def test_is_in_allows_numeric_column_with_int64_list() -> None:
    node = IsIn(Column("n"), ListLiteral(values=(IntLiteral(1), IntLiteral(2))))
    assert validate_ir_types(node, bq_types={"n": BQType.NUMERIC}) == node


@pytest.mark.parametrize(
    ("col_type", "values"),
    [
        pytest.param(BQType.FLOAT64, (IntLiteral(1),), id="float64_in_int64"),
        pytest.param(BQType.INT64, (FloatLiteral(1.0),), id="int64_in_float64"),
        pytest.param(BQType.NUMERIC, (FloatLiteral(1.0),), id="numeric_in_float64"),
        pytest.param(BQType.JSON, (StringLiteral("a"),), id="json_in_string"),
        pytest.param(BQType.ARRAY, (IntLiteral(1),), id="array_in_int64"),
    ],
)
def test_is_in_degrades_incompatible_or_opaque_lhs(
    col_type: BQType,
    values: tuple[Literal, ...],
) -> None:
    assert (
        validate_ir_types(
            IsIn(Column("c"), ListLiteral(values=values)),
            bq_types={"c": col_type},
        )
        == Unsupported()
    )


def test_is_in_degrades_non_list_literal_rhs_and_logs_tags(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert (
        validate_ir_types(
            IsIn(Column("a"), Column("arr")),
            bq_types={"a": BQType.INT64, "arr": BQType.ARRAY},
        )
        == Unsupported()
    )
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): IsIn:type_mismatch[INT64,ARRAY] x 1"
    ]


def test_is_in_degrades_null_lhs() -> None:
    assert (
        validate_ir_types(
            IsIn(NullLiteral(), ListLiteral(values=(IntLiteral(1),))),
            bq_types={},
        )
        == Unsupported()
    )


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pl.col("a").is_in([]), id="empty_list"),
        pytest.param(pl.col("a").is_in([1.0, float("nan")]), id="nan_list"),
    ],
)
def test_compile_predicate_stage1_degraded_is_in_propagates_silently(
    expr: pl.Expr,
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert compiler.compile_predicate(
        expr, bq_types={"a": BQType.FLOAT64}
    ) == compiler.CompiledPredicate((), False)
    assert datatypes_caplog.messages == []


def test_column_lookup_is_case_sensitive(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    res = validate_ir_types(IsNull(Column("Id")), bq_types={"id": BQType.INT64})
    assert isinstance(res, Unsupported) and res.operands == ()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): Column:unknown_column x 1"
    ]


def test_preexisting_unsupported_prunes_operands_without_descending(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    pre = Unsupported(operands=(Column("bad"), Column("secret_col")))
    norm = validate_ir_types(
        pre,
        bq_types={"bad": "NOT_A_BQ_TYPE"},  # type: ignore[dict-item]
    )
    assert isinstance(norm, Unsupported) and norm.operands == ()
    assert datatypes_caplog.messages == []


def test_deep_and_chain_unchanged_preserves_identity(
    bool_bq_types: Mapping[str, BQType],
) -> None:
    deep_and = _build_deep_and_chain(Column("flag"), Column("flag"))
    assert validate_ir_types(deep_and, bq_types=bool_bq_types) is deep_and


def test_deep_and_chain_rebuilds_spine_when_leaf_pruned(
    bool_bq_types: Mapping[str, BQType],
) -> None:
    sibling = Column("flag")
    deep_and_unsup = _build_deep_and_chain(
        Unsupported(operands=(Column("secret_col"),)), sibling
    )
    rebuilt_and = validate_ir_types(deep_and_unsup, bq_types=bool_bq_types)
    assert rebuilt_and is not deep_and_unsup
    # Walk iteratively so Python's recursive dataclass __eq__ is never invoked.
    curr: Expr = rebuilt_and
    for _ in range(2_500):
        assert isinstance(curr, And)
        assert curr.right is sibling
        curr = curr.left
    assert isinstance(curr, Unsupported) and curr.operands == ()


def test_deep_ternary_chain_unchanged_preserves_identity() -> None:
    deep_ternary = _build_deep_ternary_chain(
        BoolLiteral(False), Eq(Column("id"), IntLiteral(1)), BoolLiteral(True)
    )
    assert (
        validate_ir_types(deep_ternary, bq_types={"id": BQType.INT64}) is deep_ternary
    )


def test_deep_ternary_chain_rebuilds_spine_when_leaf_pruned() -> None:
    pred_id = Eq(Column("id"), IntLiteral(1))
    true_lit = BoolLiteral(True)
    deep_ternary_unsup = _build_deep_ternary_chain(
        Unsupported(operands=(Column("secret_col"),)), pred_id, true_lit
    )
    rebuilt_ternary = validate_ir_types(
        deep_ternary_unsup, bq_types={"id": BQType.INT64}
    )
    assert rebuilt_ternary is not deep_ternary_unsup
    curr: Expr = rebuilt_ternary
    for _ in range(2_500):
        assert isinstance(curr, Ternary)
        assert curr.predicate is pred_id
        assert curr.truthy is true_lit
        curr = curr.falsy
    assert isinstance(curr, Unsupported) and curr.operands == ()


def test_debug_logging_counts_single_root_cause_in_deep_tree_without_pii(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    nested_not: Expr = Column("secret_missing")
    for _ in range(2_500):
        nested_not = Not(nested_not)

    assert validate_ir_types(nested_not, bq_types={}) == Unsupported()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): Column:unknown_column x 1"
    ]
    assert "secret_missing" not in datatypes_caplog.messages[0]


def test_debug_logging_omits_column_and_literal_pii_on_type_mismatch(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    result = validate_ir_types(
        StartsWith(Column("secret_col"), StringLiteral("secret_val_123")),
        bq_types={"secret_col": BQType.INT64},
    )
    assert result == Unsupported()
    assert len(datatypes_caplog.messages) == 1
    msg = datatypes_caplog.messages[0]
    assert "secret_col" not in msg
    assert "secret_val_123" not in msg
    assert "StartsWith:type_mismatch[INT64] x 1" in msg


def test_debug_logging_omits_pii_on_eq_type_mismatch_and_float64_comparison(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    bq_types = {"secret_col": BQType.INT64, "f1": BQType.FLOAT64, "f2": BQType.FLOAT64}
    result = validate_ir_types(
        And(
            Eq(Column("secret_col"), StringLiteral("secret_val_123")),
            Eq(Column("f1"), Column("f2")),
        ),
        bq_types=bq_types,
    )
    assert result == Unsupported()
    assert len(datatypes_caplog.messages) == 1
    msg = datatypes_caplog.messages[0]
    assert "secret_col" not in msg
    assert "secret_val_123" not in msg
    assert "degraded 2 node(s):" in msg
    assert "Eq:float64_comparison[FLOAT64,FLOAT64] x 1" in msg
    assert "Eq:type_mismatch[INT64,STRING] x 1" in msg


def test_debug_logging_omits_column_name_on_non_bool_root(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    result = validate_ir_types(
        Column("secret_col"), bq_types={"secret_col": BQType.INT64}
    )
    assert result == Unsupported()
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): Column:non_bool_root[INT64] x 1"
    ]
    assert "secret_col" not in datatypes_caplog.messages[0]


def test_debug_logging_silent_for_valid_predicate(
    bool_bq_types: Mapping[str, BQType],
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert validate_ir_types(Column("flag"), bq_types=bool_bq_types) == Column("flag")
    assert datatypes_caplog.messages == []


def test_debug_logging_truncates_summary_after_ten_unique_keys(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    bq_types = {"secret_col": BQType.INT64}
    terms: list[Expr] = [
        Column("missing_1"),
        Not(Column("secret_col")),
        And(Column("secret_col"), BoolLiteral(True)),
        Or(Column("secret_col"), BoolLiteral(True)),
        IsNull(NullLiteral()),
        IsNotNull(NullLiteral()),
        IsNan(StringLiteral("a")),
        IsNotNan(StringLiteral("a")),
        IsInfinite(StringLiteral("a")),
        IsFinite(StringLiteral("a")),
        StartsWith(Column("secret_col"), StringLiteral("a")),
        EndsWith(Column("secret_col"), StringLiteral("a")),
    ]
    tree: Expr = functools.reduce(And, terms)

    assert validate_ir_types(tree, bq_types=bq_types) == Unsupported()
    assert len(datatypes_caplog.messages) == 1
    assert "degraded 12 node(s):" in datatypes_caplog.messages[0]
    assert datatypes_caplog.messages[0].endswith(", +2 more")


def test_polars_runtime_parity_invariants() -> None:
    # Int64 is_nan / is_infinite
    df_int = pl.DataFrame({"i": pl.Series([1, None], dtype=pl.Int64)})
    assert df_int.select(pl.col("i").is_nan())["i"].to_list() == [False, None]
    assert df_int.select(pl.col("i").is_infinite())["i"].to_list() == [False, None]

    # {INT64, NUMERIC} exact Decimal(38, s) widening, including > 2**53 and INT64 bounds
    big_int = 2**53 + 1
    i64_max = 2**63 - 1
    df_num = pl.DataFrame(
        {
            "n": pl.Series(
                [decimal.Decimal(big_int), decimal.Decimal(i64_max), None],
                dtype=pl.Decimal(38, 9),
            ),
            "i": pl.Series([big_int - 1, i64_max, 5], dtype=pl.Int64),
        }
    )
    assert df_num.filter(pl.col("n") == big_int).height == 1
    assert df_num.filter(pl.col("n") == big_int - 1).height == 0
    assert df_num.filter(pl.col("n") == i64_max).height == 1
    assert df_num.filter(pl.col("n") > pl.col("i")).height == 1
    assert df_num.filter(pl.coalesce([pl.col("n"), pl.col("i")]) == 5).height == 1
    assert df_num.filter(pl.col("n").fill_null(5) == 5).height == 1
    assert (
        df_num.filter(
            pl.when(pl.col("i") == 5).then(pl.col("i")).otherwise(pl.col("n")) == 5
        ).height
        == 1
    )
    assert df_num.filter(pl.col("n").is_in([big_int, i64_max])).height == 2

    # {INT64, FLOAT64} at 2**53
    df_if = pl.DataFrame(
        {
            "i": pl.Series([9007199254740993], dtype=pl.Int64),
            "f": pl.Series([9007199254740992.0], dtype=pl.Float64),
        }
    )
    assert df_if.filter(pl.col("i") == pl.col("f")).height == 1
    assert df_if.filter(pl.col("i") > pl.col("f")).height == 0

    # {DATE, DATETIME} widening
    d = datetime.date(2026, 1, 2)
    dt = datetime.datetime(2026, 1, 2, 0, 0, 0)  # noqa: DTZ001
    df_dt = pl.DataFrame({"d": [d], "dt": [dt]})
    assert df_dt.filter(pl.col("d") == pl.col("dt")).height == 1

    # FLOAT64 NaN total-order comparisons
    df_f = pl.DataFrame({"x": [1.0, 20.0, float("nan"), None]})
    assert df_f.filter(pl.col("x") < 10.0)["x"].to_list() == [1.0]
    assert df_f.filter(pl.col("x") <= 10.0)["x"].to_list() == [1.0]
    assert df_f.filter(pl.col("x") == 20.0)["x"].to_list() == [20.0]
    assert len(df_f.filter(pl.col("x") > 10.0)) == 2  # 20.0 and NaN
    assert len(df_f.filter(pl.col("x") >= 10.0)) == 2
    assert len(df_f.filter(pl.col("x") != 1.0)) == 2  # 20.0 and NaN

    # BOOL & NULL / BOOL | NULL
    df_b = pl.DataFrame({"b": [True, False, None]})
    assert df_b.select(pl.col("b") & pl.lit(None, dtype=pl.Boolean))["b"].to_list() == [
        None,
        False,
        None,
    ]
    assert df_b.select(pl.col("b") | pl.lit(None, dtype=pl.Boolean))["b"].to_list() == [
        True,
        None,
        None,
    ]


def test_flatten_expr_bfs_descend_unsupported_false() -> None:
    unsupported = Unsupported(operands=(Column("a"), Column("b")))
    all_nodes, all_children = flatten_expr_bfs(unsupported)
    assert len(all_nodes) == 3
    assert all_children[0] == (1, 2)

    pruned_nodes, pruned_children = flatten_expr_bfs(
        unsupported, descend_unsupported=False
    )
    assert pruned_nodes == [unsupported]
    assert pruned_children == [()]

    sibling_child = Column("c")
    sibling = Not(expr=sibling_child)
    branching_root = And(left=unsupported, right=sibling)
    branching_nodes, branching_children = flatten_expr_bfs(
        branching_root, descend_unsupported=False
    )
    assert branching_nodes == [branching_root, unsupported, sibling, sibling_child]
    assert branching_children == [(1, 2), (), (3,), ()]


def test_replace_children_leaf_error_omits_node_contents() -> None:
    with pytest.raises(
        TypeError,
        match=r"^Cannot replace children on leaf or unhandled IR node: Column$",
    ):
        replace_children(Column("secret_col"), (Column("other"),))
