from __future__ import annotations

import ast
import dataclasses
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
    BoolLiteral,
    Column,
    Contains,
    DateLiteral,
    EndsWith,
    Expr,
    FloatLiteral,
    IntLiteral,
    IsFinite,
    IsInfinite,
    IsNan,
    IsNotNan,
    IsNotNull,
    IsNull,
    ListLiteral,
    Literal,
    Lowercase,
    Not,
    NullLiteral,
    Or,
    StartsWith,
    StringLiteral,
    TimestampLiteral,
    TimestampUnit,
    Unsupported,
    Uppercase,
    When,
)
from polars_bigquery.core.compiler.parser.list_ import construct_list_literal
from polars_bigquery.core.compiler.rewriter import rewrite_ir
from polars_bigquery.core.compiler.sql import compile_ir_conjuncts_to_sql
from polars_bigquery.core.types import OPAQUE_BQ_TYPES, BQType

_DATATYPES_LOGGER = "polars_bigquery.core.compiler.datatypes"
_ALL_BQ_TYPES = tuple(BQType)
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


@pytest.fixture
def datatypes_caplog(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """Capture DEBUG logs emitted by `polars_bigquery.core.compiler.datatypes`."""
    caplog.set_level(logging.DEBUG, logger=_DATATYPES_LOGGER)
    return caplog


@pytest.fixture
def bool_bq_types() -> Mapping[str, BQType]:
    """Minimal schema with a BOOL column for tests not exercising column typing."""
    return {"flag": BQType.BOOL}


def _compile_ir(
    root: Expr, *, bq_types: Mapping[str, BQType]
) -> compiler.CompiledPredicate:
    validated = validate_ir_types(root, bq_types=bq_types)
    rewritten = rewrite_ir(validated)
    conjuncts, is_exact = compile_ir_conjuncts_to_sql(rewritten)
    return compiler.CompiledPredicate(conjuncts=conjuncts, is_exact=is_exact)


def _build_deep_and_chain(leaf: Expr, sibling: Expr, depth: int = 2_500) -> Expr:
    expr: Expr = leaf
    for _ in range(depth):
        expr = And(expr, sibling)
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
            Column("a"),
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


def test_shared_literal_helpers_and_stage1_parity() -> None:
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


def test_float_nan_literal_degrades_at_leaf(
    datatypes_caplog: pytest.LogCaptureFixture,
) -> None:
    assert validate_ir_types(IsNan(FloatLiteral(math.nan)), bq_types={}) == (
        Unsupported()
    )
    assert datatypes_caplog.messages == [
        "Predicate type validation degraded 1 node(s): FloatLiteral:type_mismatch[FLOAT64] x 1"
    ]


@pytest.mark.parametrize(
    "unary_cls", [Uppercase, Lowercase], ids=lambda cls: cls.__name__
)
def test_string_unary_op_accepts_string(
    unary_cls: type[Uppercase | Lowercase],
) -> None:
    node = StartsWith(unary_cls(Column("c")), StringLiteral("X"))
    assert validate_ir_types(node, bq_types={"c": BQType.STRING}) == node


@pytest.mark.parametrize(
    "unary_cls", [Uppercase, Lowercase], ids=lambda cls: cls.__name__
)
@pytest.mark.parametrize("bq_type", _NON_STRING_BQ_TYPES, ids=lambda t: t.name)
def test_string_unary_op_degrades_non_string(
    unary_cls: type[Uppercase | Lowercase],
    bq_type: BQType,
) -> None:
    node = StartsWith(unary_cls(Column("c")), StringLiteral("X"))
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
