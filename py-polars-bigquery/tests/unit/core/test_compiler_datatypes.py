from __future__ import annotations

import ast
import dataclasses
import datetime
import decimal
import logging
import math
import pathlib
import types
from collections.abc import Mapping
from unittest.mock import patch

import polars as pl
import pytest
from polars_bigquery.core import compiler
from polars_bigquery.core.compiler._literals import (
    list_literal_element_type,
    scalar_literal_bq_type,
)
from polars_bigquery.core.compiler._traversal import flatten_expr_bfs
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
from polars_expressions_testing import unsupported

_DATATYPES_LOGGER = "polars_bigquery.core.compiler.datatypes"
_ALL_BQ_TYPES = tuple(BQType)
_ALL_COMPARISON_CLASSES = (Eq, NotEq, Gt, GtEq, Lt, LtEq)
_INTERMEDIATE_IR_BASES = {UnaryExpr, BinaryExpr, VariadicExpr, TernaryExpr, Literal}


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


def test_reflection_completeness_and_unknown_subclass_fails_closed(caplog) -> None:
    concrete = _collect_concrete_ir_subclasses()
    assert concrete
    assert len(concrete) == 35
    assert concrete <= set(_validate_node.registry)
    assert When in _validate_node.registry

    @dataclasses.dataclass(frozen=True)
    class _SyntheticExpr(Expr):
        def children(self) -> tuple[Expr, ...]:
            return ()

    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        result = validate_ir_types(_SyntheticExpr(), bq_types={})
    assert result == Unsupported()
    assert isinstance(result, Unsupported) and result.operands == ()
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): _SyntheticExpr:type_mismatch x 1"
    ]


@pytest.mark.parametrize("bad_bq_types", [None, [], [("a", BQType.INT64)], 123, "a"])
def test_non_mapping_bq_types_raises_type_error(bad_bq_types) -> None:
    with pytest.raises(TypeError, match="Mapping"):
        validate_ir_types(BoolLiteral(True), bq_types=bad_bq_types)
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


@pytest.mark.parametrize("bad_value", ["INT64", None, 1, pl.Int64])
def test_non_bq_type_column_value_raises_type_error(bad_value) -> None:
    with pytest.raises(TypeError, match="BQType"):
        validate_ir_types(
            Eq(Column("a"), IntLiteral(1)),
            bq_types={"a": bad_value},  # type: ignore[dict-item]
        )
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


def test_compiler_import_boundaries_and_frozen_cast_tables() -> None:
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
    forbidden_prefixes = ("polars", "polars_bigquery.core.types")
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

    for table in (_COMMON_SUPERTYPE_CASTS, _IS_IN_IMPLICIT_CASTS):
        assert isinstance(table, types.MappingProxyType)
        with pytest.raises(TypeError):
            table[(BQType.BOOL, BQType.INT64)] = BQType.INT64  # type: ignore[index]


def test_implicit_cast_14x14_matrices() -> None:
    tables = [
        ({}, set()),
        (
            _COMMON_SUPERTYPE_CASTS,
            {
                (BQType.INT64, BQType.FLOAT64),
                (BQType.FLOAT64, BQType.INT64),
                (BQType.INT64, BQType.NUMERIC),
                (BQType.NUMERIC, BQType.INT64),
                (BQType.DATE, BQType.DATETIME),
                (BQType.DATETIME, BQType.DATE),
            },
        ),
        (_IS_IN_IMPLICIT_CASTS, {(BQType.NUMERIC, BQType.INT64)}),
    ]
    for table, expected_cross_pairs in tables:
        for left in _ALL_BQ_TYPES:
            for right in _ALL_BQ_TYPES:
                actual = _resolve_implicit_cast(left, right, implicit_casts=table)
                if left in OPAQUE_BQ_TYPES or right in OPAQUE_BQ_TYPES:
                    assert actual is None, (left, right, table)
                elif left is right:
                    assert actual is left, (left, right, table)
                elif (left, right) in expected_cross_pairs:
                    assert actual is table[(left, right)], (left, right, table)
                else:
                    assert actual is None, (left, right, table)

    # Explicit sanity checks for key cross-type boundaries.
    assert (
        _resolve_implicit_cast(
            BQType.NUMERIC, BQType.FLOAT64, implicit_casts=_COMMON_SUPERTYPE_CASTS
        )
        is None
    )
    assert (
        _resolve_implicit_cast(
            BQType.INT64, BQType.NUMERIC, implicit_casts=_IS_IN_IMPLICIT_CASTS
        )
        is None
    )
    for other in (BQType.DATE, BQType.DATETIME, BQType.TIME):
        assert (
            _resolve_implicit_cast(
                BQType.TIMESTAMP, other, implicit_casts=_COMMON_SUPERTYPE_CASTS
            )
            is None
        )
        assert (
            _resolve_implicit_cast(
                other, BQType.TIMESTAMP, implicit_casts=_COMMON_SUPERTYPE_CASTS
            )
            is None
        )


def test_coalesce_empty_single_opaque_and_triple_numeric(caplog) -> None:
    bq_types = {
        "j": BQType.JSON,
        "i": BQType.INT64,
        "f": BQType.FLOAT64,
        "n": BQType.NUMERIC,
    }
    assert validate_ir_types(Coalesce(operands=()), bq_types=bq_types) == Unsupported()
    assert (
        validate_ir_types(Coalesce(operands=(Column("j"),)), bq_types=bq_types)
        == Unsupported()
    )
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        res = validate_ir_types(
            Eq(
                Coalesce(operands=(Column("i"), Column("f"), Column("n"))),
                IntLiteral(1),
            ),
            bq_types=bq_types,
        )
    assert res == Unsupported()
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): Coalesce:type_mismatch[FLOAT64,NUMERIC] x 1"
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


def test_bitwise_roots_and_post_rewrite_null_guards() -> None:
    bq_types = {
        "i": BQType.INT64,
        "s": BQType.STRING,
        "j": BQType.JSON,
        "arr": BQType.ARRAY,
        "b": BQType.INT64,
    }
    for expr in (
        (pl.col("i") & 1) == 1,
        (pl.col("i") | 1) == 1,
        ~pl.col("i"),
        pl.lit(True) | pl.col("i"),
        pl.lit(False) & pl.col("i"),
        pl.col("i"),
        pl.col("s"),
        pl.col("j"),
        pl.col("arr"),
    ):
        compiled = compiler.compile_predicate(expr, bq_types=bq_types)
        assert compiled == compiler.CompiledPredicate((), False), expr

    for raw_root in (
        NullLiteral(),
        ListLiteral(values=(IntLiteral(1),)),
        Column("i"),
        Column("s"),
        Column("j"),
        Column("arr"),
        Or(BoolLiteral(True), Column("i")),
        And(BoolLiteral(False), Column("i")),
    ):
        assert validate_ir_types(raw_root, bq_types=bq_types) == Unsupported()
        assert _compile_ir(raw_root, bq_types=bq_types) == compiler.CompiledPredicate(
            (), False
        )

    assert compiler.compile_predicate(
        pl.lit(True) & pl.lit(None), bq_types=bq_types
    ) == compiler.CompiledPredicate((), False)
    assert compiler.compile_predicate(
        pl.lit(True) & pl.when(pl.col("b") == 2).then(None), bq_types=bq_types
    ) == compiler.CompiledPredicate((), False)

    assert compiler.compile_predicate(
        (pl.lit(True) & pl.lit(None)) | (pl.lit(True) & pl.lit(None)),
        bq_types=bq_types,
    ) == compiler.CompiledPredicate(("(NULL OR NULL)",), True)
    assert compiler.compile_predicate(
        ((pl.lit(True) & pl.lit(None)) & (pl.lit(True) & pl.lit(None))).is_null(),
        bq_types=bq_types,
    ) == compiler.CompiledPredicate(("((NULL AND NULL) IS NULL)",), True)


def test_boolean_partial_pushdown_and_null_combinations(caplog) -> None:
    bq_types = {"a": BQType.INT64, "b": BQType.INT64, "flag": BQType.BOOL}
    a_eq_1 = Eq(Column("a"), IntLiteral(1))

    # And partial pushdown & De Morgan Not(Or(bool, Unsupported))
    assert validate_ir_types(And(a_eq_1, Unsupported()), bq_types=bq_types) == And(
        a_eq_1, Unsupported()
    )
    assert _compile_ir(
        And(a_eq_1, Unsupported()), bq_types=bq_types
    ) == compiler.CompiledPredicate(("(`a` = 1)",), False)
    assert _compile_ir(
        Not(Or(a_eq_1, Unsupported())), bq_types=bq_types
    ) == compiler.CompiledPredicate(("(NOT (`a` = 1))",), False)

    # (BOOL, NULL) in either order kept
    for op in (And, Or):
        assert validate_ir_types(op(a_eq_1, NullLiteral()), bq_types=bq_types) == op(
            a_eq_1, NullLiteral()
        )
        assert validate_ir_types(op(NullLiteral(), a_eq_1), bq_types=bq_types) == op(
            NullLiteral(), a_eq_1
        )

    # (UNSUPPORTED, UNSUPPORTED) and (UNSUPPORTED, NULL) degrade silently
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        for op in (And, Or):
            assert (
                validate_ir_types(op(Unsupported(), Unsupported()), bq_types=bq_types)
                == Unsupported()
            )
            assert (
                validate_ir_types(op(Unsupported(), NullLiteral()), bq_types=bq_types)
                == Unsupported()
            )
            assert (
                validate_ir_types(op(NullLiteral(), Unsupported()), bq_types=bq_types)
                == Unsupported()
            )
    assert caplog.messages == []

    # (NULL, NULL) logs type_mismatch[NULL,NULL]
    for op in (And, Or):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
            assert (
                validate_ir_types(op(NullLiteral(), NullLiteral()), bq_types=bq_types)
                == Unsupported()
            )
        assert caplog.messages == [
            f"Predicate type validation degraded 1 node(s): {op.__name__}:type_mismatch[NULL,NULL] x 1"
        ]

    # Not on NULL degrades as type_mismatch[NULL]; Not on Unsupported is silent
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert validate_ir_types(Not(Unsupported()), bq_types=bq_types) == Unsupported()
    assert caplog.messages == []
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert validate_ir_types(Not(NullLiteral()), bq_types=bq_types) == Unsupported()
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): Not:type_mismatch[NULL] x 1"
    ]

    # IsNull / IsNotNull over a BOOL containing Unsupported degrades silently
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        for null_cls in (IsNull, IsNotNull):
            assert (
                validate_ir_types(
                    null_cls(And(a_eq_1, Unsupported())), bq_types=bq_types
                )
                == Unsupported()
            )
    assert caplog.messages == []


def test_ternary_six_cases_and_when_degradation(caplog) -> None:
    bq_types = {
        "a": BQType.INT64,
        "b": BQType.INT64,
        "flag": BQType.BOOL,
        "j": BQType.JSON,
        "s": BQType.STRING,
        "x": BQType.FLOAT64,
    }
    a_eq_1 = Eq(Column("a"), IntLiteral(1))
    b_eq_2 = Eq(Column("b"), IntLiteral(2))

    # Bad predicates
    for bad_pred in (Column("a"), NullLiteral(), Column("j")):
        assert (
            validate_ir_types(
                Ternary(bad_pred, BoolLiteral(True), BoolLiteral(False)),
                bq_types=bq_types,
            )
            == Unsupported()
        )

    # Case 1: opaque branch (even alongside Unsupported)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                Ternary(a_eq_1, Unsupported(), Column("j")), bq_types=bq_types
            )
            == Unsupported()
        )
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): Ternary:type_mismatch[JSON] x 1"
    ]

    # Case 2: both UNSUPPORTED (silent)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                Ternary(a_eq_1, Unsupported(), Unsupported()), bq_types=bq_types
            )
            == Unsupported()
        )
    assert caplog.messages == []

    # Case 3: both NULL -> root non_bool_root, compiles to ""
    assert compiler.compile_predicate(
        pl.when(pl.col("a") == 1).then(None).when(pl.col("b") == 2).then(None),
        bq_types=bq_types,
    ) == compiler.CompiledPredicate((), False)

    # Case 4: one UNSUPPORTED, other BOOL or NULL -> kept with BOOL + has_unsupported
    for t_node, f_node in (
        (Unsupported(), BoolLiteral(True)),
        (BoolLiteral(True), Unsupported()),
        (Unsupported(), NullLiteral()),
        (NullLiteral(), Unsupported()),
    ):
        node = Ternary(a_eq_1, t_node, f_node)
        assert validate_ir_types(node, bq_types=bq_types) == node

    # Case 4 boolean Ternary with Unsupported predicate preserves partial pushdown
    pred_unsup = Ternary(Unsupported(), a_eq_1, b_eq_2)
    assert validate_ir_types(pred_unsup, bq_types=bq_types) == pred_unsup

    # Case 5: one UNSUPPORTED, other non-BOOL scalar (silent)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                Ternary(a_eq_1, Unsupported(), StringLiteral("ok")), bq_types=bq_types
            )
            == Unsupported()
        )
        assert (
            validate_ir_types(
                Ternary(a_eq_1, StringLiteral("ok"), Unsupported()), bq_types=bq_types
            )
            == Unsupported()
        )
    assert caplog.messages == []

    # Nested Case 3 and Case 6 non-BOOL chains: no synthetic STRING/BOOL mismatch
    for expr in (
        pl.when(pl.col("a") == 1)
        .then(pl.lit("ok"))
        .when(_unsupported_expr())
        .then(None)
        == "ok",
        pl.when(pl.col("a") == 1)
        .then(pl.lit("ok"))
        .when(pl.col("b") == 2)
        .then(_unsupported_expr())
        .otherwise(None)
        == "ok",
    ):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
            compiled = compiler.compile_predicate(expr, bq_types=bq_types)
        assert compiled == compiler.CompiledPredicate((), False)
        assert caplog.messages == []

    # Boolean chain with Case 3 inner NULL + unsupported preserves has_unsupported=True
    bool_chain = (
        pl.when(pl.col("a") == 1).then(True).when(_unsupported_expr()).then(None)
    )
    compiled_bool_chain = compiler.compile_predicate(bool_chain, bq_types=bq_types)
    assert compiled_bool_chain.is_exact is False
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                IsNull(
                    Ternary(
                        a_eq_1,
                        BoolLiteral(True),
                        Ternary(Unsupported(), NullLiteral(), NullLiteral()),
                    )
                ),
                bq_types=bq_types,
            )
            == Unsupported()
        )
    assert caplog.messages == []

    # Valid wrapped non-BOOL chain with all-NULL inner tail keeps CASE WHEN
    valid_wrapped = (
        pl.when(pl.col("a") == 1).then(pl.lit("ok")).when(pl.col("b") == 2).then(None)
        == "ok"
    )
    compiled_wrapped = compiler.compile_predicate(valid_wrapped, bq_types=bq_types)
    assert compiled_wrapped.is_exact is True
    assert "CASE WHEN" in compiled_wrapped.sql

    # Case 6 mismatched scalars without unsupported log type_mismatch[STRING,INT64]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                Ternary(a_eq_1, StringLiteral("ok"), IntLiteral(1)), bq_types=bq_types
            )
            == Unsupported()
        )
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): Ternary:type_mismatch[STRING,INT64] x 1"
    ]

    # Hand-built When always degrades with type_mismatch
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                When(operands=(a_eq_1, BoolLiteral(True), BoolLiteral(False))),
                bq_types=bq_types,
            )
            == Unsupported()
        )
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): When:type_mismatch x 1"
    ]


def test_opaque_types_and_date_datetime_implicit_casting() -> None:
    bq_types = {
        "j": BQType.JSON,
        "g": BQType.GEOGRAPHY,
        "st": BQType.STRUCT,
        "arr": BQType.ARRAY,
        "d": BQType.DATE,
        "dt": BQType.DATETIME,
        "ts": BQType.TIMESTAMP,
        "t": BQType.TIME,
        "flag": BQType.BOOL,
    }
    for col in ("j", "g", "st"):
        assert compiler.compile_predicate(
            pl.col(col).is_null(), bq_types=bq_types
        ) == compiler.CompiledPredicate((f"(`{col}` IS NULL)",), True)
        assert compiler.compile_predicate(
            pl.col(col).is_not_null(), bq_types=bq_types
        ) == compiler.CompiledPredicate((f"(`{col}` IS NOT NULL)",), True)

    assert compiler.compile_predicate(
        pl.col("arr").is_null(), bq_types=bq_types
    ) == compiler.CompiledPredicate((), False)
    assert compiler.compile_predicate(
        pl.col("arr").is_not_null(), bq_types=bq_types
    ) == compiler.CompiledPredicate((), False)
    assert (
        validate_ir_types(
            IsNull(ListLiteral(values=(IntLiteral(1),))), bq_types=bq_types
        )
        == Unsupported()
    )

    for col in ("j", "g", "st", "arr"):
        for expr in (
            pl.col(col) == "x",
            pl.col(col) == pl.col(col),
            pl.col(col).is_in(["x"]),
            pl.col(col).str.contains("x", literal=True),
            pl.coalesce([pl.col(col), pl.col(col)]) == "x",
            pl.col(col).fill_null("x") == "x",
            pl.when(pl.col("flag")).then(pl.col(col)).otherwise(None) == "x",
        ):
            assert compiler.compile_predicate(
                expr, bq_types=bq_types
            ) == compiler.CompiledPredicate((), False), (col, expr)

    # DATE + DATETIME implicit casting across comparisons, Coalesce, FillNull, Ternary
    for cmp_cls in _ALL_COMPARISON_CLASSES:
        res = _compile_ir(cmp_cls(Column("d"), Column("dt")), bq_types=bq_types)
        assert res.is_exact is True and res.sql
        res_rev = _compile_ir(cmp_cls(Column("dt"), Column("d")), bq_types=bq_types)
        assert res_rev.is_exact is True and res_rev.sql

    assert (
        _compile_ir(
            Eq(Coalesce(operands=(Column("d"), Column("dt"))), Column("dt")),
            bq_types=bq_types,
        ).is_exact
        is True
    )
    assert (
        _compile_ir(
            Eq(FillNull(Column("d"), Column("dt")), Column("dt")), bq_types=bq_types
        ).is_exact
        is True
    )
    assert (
        _compile_ir(
            Eq(Ternary(Column("flag"), Column("d"), Column("dt")), Column("dt")),
            bq_types=bq_types,
        ).is_exact
        is True
    )

    # IsIn stays same-type for DATE/DATETIME
    assert (
        validate_ir_types(
            IsIn(Column("dt"), ListLiteral(values=(DateLiteral(1),))),
            bq_types=bq_types,
        )
        == Unsupported()
    )
    # Mixes with TIMESTAMP or TIME degrade
    for left, right in (
        ("d", "ts"),
        ("dt", "ts"),
        ("d", "t"),
        ("dt", "t"),
        ("ts", "t"),
    ):
        assert (
            validate_ir_types(Eq(Column(left), Column(right)), bq_types=bq_types)
            == Unsupported()
        )


def test_float64_four_case_rule_and_special_float_leaves(caplog) -> None:
    bq_types = {
        "f": BQType.FLOAT64,
        "f2": BQType.FLOAT64,
        "i": BQType.INT64,
        "n": BQType.NUMERIC,
    }
    non_nan_lits: tuple[Expr, ...] = (
        IntLiteral(10),
        FloatLiteral(10.0),
        FloatLiteral(math.inf),
        FloatLiteral(-math.inf),
    )

    # Case 1: neither side can be NaN (INT64 vs non-NaN float literal, composite non-NaN)
    for cmp_cls in _ALL_COMPARISON_CLASSES:
        for lit in non_nan_lits[1:]:
            res = _compile_ir(cmp_cls(Column("i"), lit), bq_types=bq_types)
            assert res.is_exact is True and "IS_NAN" not in res.sql
            res_rev = _compile_ir(cmp_cls(lit, Column("i")), bq_types=bq_types)
            assert res_rev.is_exact is True and "IS_NAN" not in res_rev.sql
    assert (
        _compile_ir(
            Gt(FillNull(Column("i"), FloatLiteral(1.0)), FloatLiteral(0.0)),
            bq_types=bq_types,
        ).is_exact
        is True
    )

    # Case 2: only left can be NaN (leaf and composite fill_null(0.0)) vs literal
    for left_expr in (Column("f"), FillNull(Column("f"), FloatLiteral(0.0))):
        for lit in non_nan_lits:
            for safe_cls in (Eq, NotEq, Lt, LtEq):
                assert (
                    _compile_ir(safe_cls(left_expr, lit), bq_types=bq_types).is_exact
                    is True
                )
            for unsafe_cls in (Gt, GtEq):
                assert (
                    validate_ir_types(unsafe_cls(left_expr, lit), bq_types=bq_types)
                    == Unsupported()
                )

    # Case 3: literal on left, only right can be NaN
    for right_expr in (Column("f"), FillNull(Column("f"), FloatLiteral(0.0))):
        for lit in non_nan_lits:
            for safe_cls in (Eq, NotEq, Gt, GtEq):
                assert (
                    _compile_ir(safe_cls(lit, right_expr), bq_types=bq_types).is_exact
                    is True
                )
            for unsafe_cls in (Lt, LtEq):
                assert (
                    validate_ir_types(unsafe_cls(lit, right_expr), bq_types=bq_types)
                    == Unsupported()
                )

    # Case 4: non-literal FLOAT64 comparisons degrade with float64_comparison
    for left_name, right_name in (("f", "f2"), ("f", "i"), ("i", "f")):
        for cmp_cls in _ALL_COMPARISON_CLASSES:
            caplog.clear()
            with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
                assert (
                    validate_ir_types(
                        cmp_cls(Column(left_name), Column(right_name)),
                        bq_types=bq_types,
                    )
                    == Unsupported()
                )
            l_tag = bq_types[left_name].name
            r_tag = bq_types[right_name].name
            assert caplog.messages == [
                f"Predicate type validation degraded 1 node(s): {cmp_cls.__name__}:float64_comparison[{l_tag},{r_tag}] x 1"
            ]

    # FloatLiteral(nan) degrades at the leaf across IsNan, FillNull, Eq
    nan_lit = FloatLiteral(math.nan)
    for node in (
        IsNan(nan_lit),
        Eq(FillNull(Column("i"), nan_lit), FloatLiteral(5.0)),
        Eq(Column("f"), nan_lit),
    ):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
            assert validate_ir_types(node, bq_types=bq_types) == Unsupported()
        assert caplog.messages == [
            "Predicate type validation degraded 1 node(s): FloatLiteral:type_mismatch[FLOAT64] x 1"
        ]


def test_float_predicates_fill_null_string_ops_and_is_in(caplog) -> None:
    # Float predicates accept only FLOAT64 and INT64
    for bq_type in _ALL_BQ_TYPES:
        for pred_cls in (IsNan, IsNotNan, IsInfinite, IsFinite):
            node = pred_cls(Column("c"))
            res = validate_ir_types(node, bq_types={"c": bq_type})
            if bq_type in (BQType.FLOAT64, BQType.INT64):
                assert res == node
            else:
                assert res == Unsupported()

    # fill_null(strategy="zero"|"one") accepts only INT64, FLOAT64, NUMERIC
    for bq_type in _ALL_BQ_TYPES:
        for strategy in ("zero", "one"):
            compiled = compiler.compile_predicate(
                pl.col("c").fill_null(strategy=strategy) == 0,  # type: ignore[arg-type]
                bq_types={"c": bq_type},
            )
            if bq_type in (BQType.INT64, BQType.FLOAT64, BQType.NUMERIC):
                assert compiled.is_exact is True and "IFNULL" in compiled.sql
            else:
                assert compiled == compiler.CompiledPredicate((), False)

    # Value-based FillNull on compatible non-opaque scalars
    assert (
        compiler.compile_predicate(
            pl.col("s").fill_null("fallback") == "x", bq_types={"s": BQType.STRING}
        ).is_exact
        is True
    )
    assert (
        compiler.compile_predicate(
            pl.col("b").fill_null(False) == True,
            bq_types={"b": BQType.BOOL},
        ).is_exact
        is True
    )
    assert (
        validate_ir_types(
            Eq(FillNull(Column("s"), NullLiteral()), StringLiteral("x")),
            bq_types={"s": BQType.STRING},
        )
        == Unsupported()
    )

    # String operators require STRING
    for bq_type in _ALL_BQ_TYPES:
        for unary_cls in (Uppercase, Lowercase):
            node = Eq(unary_cls(Column("c")), StringLiteral("X"))
            res = validate_ir_types(node, bq_types={"c": bq_type})
            assert (res == node) == (bq_type is BQType.STRING)
        for bin_cls in (StartsWith, EndsWith, Contains):
            node = bin_cls(Column("c"), StringLiteral("x"))
            assert (validate_ir_types(node, bq_types={"c": bq_type}) == node) == (
                bq_type is BQType.STRING
            )
            node_rhs = bin_cls(StringLiteral("x"), Column("c"))
            assert (
                validate_ir_types(node_rhs, bq_types={"c": bq_type}) == node_rhs
            ) == (bq_type is BQType.STRING)

    # IsIn: exact non-opaque scalars + NUMERIC IN (INT64)
    assert (
        validate_ir_types(
            IsIn(Column("n"), ListLiteral(values=(IntLiteral(1), IntLiteral(2)))),
            bq_types={"n": BQType.NUMERIC},
        )
        != Unsupported()
    )
    for col_type, values in (
        (BQType.FLOAT64, (IntLiteral(1),)),
        (BQType.INT64, (FloatLiteral(1.0),)),
        (BQType.NUMERIC, (FloatLiteral(1.0),)),
        (BQType.JSON, (StringLiteral("a"),)),
        (BQType.ARRAY, (IntLiteral(1),)),
    ):
        assert (
            validate_ir_types(
                IsIn(Column("c"), ListLiteral(values=values)),
                bq_types={"c": col_type},
            )
            == Unsupported()
        )
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                IsIn(Column("a"), Column("arr")),
                bq_types={"a": BQType.INT64, "arr": BQType.ARRAY},
            )
            == Unsupported()
        )
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): IsIn:type_mismatch[INT64,ARRAY] x 1"
    ]
    assert (
        validate_ir_types(
            IsIn(NullLiteral(), ListLiteral(values=(IntLiteral(1),))),
            bq_types={},
        )
        == Unsupported()
    )

    # Stage 1 degrades is_in([]) and is_in([1.0, nan]) -> Stage 2 propagates silently
    for expr in (pl.col("a").is_in([]), pl.col("a").is_in([1.0, float("nan")])):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
            compiled = compiler.compile_predicate(expr, bq_types={"a": BQType.FLOAT64})
        assert compiled == compiler.CompiledPredicate((), False)
        assert caplog.messages == []


def test_case_sensitivity_deep_trees_and_operand_pruning(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        res = validate_ir_types(
            Eq(Column("Id"), IntLiteral(1)), bq_types={"id": BQType.INT64}
        )
    assert isinstance(res, Unsupported) and res.operands == ()
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): Column:unknown_column x 1"
    ]

    # Pre-existing Unsupported with operands is normalized to bare Unsupported()
    # without traversing its children (even if a child has an invalid bq_types entry).
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        pre = Unsupported(operands=(Column("bad"), Column("secret_col")))
        norm = validate_ir_types(
            pre,
            bq_types={"bad": "NOT_A_BQ_TYPE"},  # type: ignore[dict-item]
        )
    assert isinstance(norm, Unsupported) and norm.operands == ()
    assert caplog.messages == []

    # 2,500-deep And chain (unchanged -> identity fast path)
    deep_and: Expr = Eq(Column("id"), IntLiteral(1))
    for _ in range(2_500):
        deep_and = And(deep_and, Eq(Column("id"), IntLiteral(1)))
    assert validate_ir_types(deep_and, bq_types={"id": BQType.INT64}) is deep_and

    # 2,500-deep And chain with a pruned leaf (forces full spine rebuild; checked
    # iteratively so Python's recursive dataclass __eq__ is never invoked).
    sibling = Eq(Column("id"), IntLiteral(1))
    deep_and_unsup: Expr = Unsupported(operands=(Column("secret_col"),))
    for _ in range(2_500):
        deep_and_unsup = And(deep_and_unsup, sibling)
    rebuilt_and = validate_ir_types(deep_and_unsup, bq_types={"id": BQType.INT64})
    assert rebuilt_and is not deep_and_unsup
    curr: Expr = rebuilt_and
    for _ in range(2_500):
        assert isinstance(curr, And)
        assert curr.right is sibling
        curr = curr.left
    assert isinstance(curr, Unsupported) and curr.operands == ()

    # 2,500-deep Ternary chain (unchanged -> identity fast path)
    deep_ternary: Expr = BoolLiteral(False)
    for _ in range(2_500):
        deep_ternary = Ternary(
            Eq(Column("id"), IntLiteral(1)), BoolLiteral(True), deep_ternary
        )
    assert (
        validate_ir_types(deep_ternary, bq_types={"id": BQType.INT64}) is deep_ternary
    )

    # 2,500-deep Ternary chain with a pruned leaf (forces full spine rebuild).
    pred_id = Eq(Column("id"), IntLiteral(1))
    true_lit = BoolLiteral(True)
    deep_ternary_unsup: Expr = Unsupported(operands=(Column("secret_col"),))
    for _ in range(2_500):
        deep_ternary_unsup = Ternary(pred_id, true_lit, deep_ternary_unsup)
    rebuilt_ternary = validate_ir_types(
        deep_ternary_unsup, bq_types={"id": BQType.INT64}
    )
    assert rebuilt_ternary is not deep_ternary_unsup
    curr = rebuilt_ternary
    for _ in range(2_500):
        assert isinstance(curr, Ternary)
        assert curr.predicate is pred_id
        assert curr.truthy is true_lit
        curr = curr.falsy
    assert isinstance(curr, Unsupported) and curr.operands == ()


def test_debug_summary_logging_bounded_and_pii_safe(caplog) -> None:
    bq_types = {"secret_col": BQType.INT64, "f1": BQType.FLOAT64, "f2": BQType.FLOAT64}

    # 2,500 nested Not over a single unknown_column -> count is 1, no PII leaked
    nested_not: Expr = Column("secret_missing")
    for _ in range(2_500):
        nested_not = Not(nested_not)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert validate_ir_types(nested_not, bq_types=bq_types) == Unsupported()
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): Column:unknown_column x 1"
    ]
    assert "secret_missing" not in caplog.messages[0]

    # No literal value or column name leaked on type_mismatch, non_bool_root, float64_comparison
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                And(
                    Eq(Column("secret_col"), StringLiteral("secret_val_123")),
                    Eq(Column("f1"), Column("f2")),
                ),
                bq_types=bq_types,
            )
            == Unsupported()
        )
    assert len(caplog.messages) == 1
    msg = caplog.messages[0]
    assert "secret_col" not in msg
    assert "secret_val_123" not in msg
    assert "degraded 2 node(s):" in msg
    assert "Eq:float64_comparison[FLOAT64,FLOAT64] x 1" in msg
    assert "Eq:type_mismatch[INT64,STRING] x 1" in msg

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert validate_ir_types(Column("secret_col"), bq_types=bq_types) == (
            Unsupported()
        )
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): Column:non_bool_root[INT64] x 1"
    ]

    # Valid predicate produces zero log lines
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                Eq(Column("secret_col"), IntLiteral(1)), bq_types=bq_types
            )
            != Unsupported()
        )
    assert caplog.messages == []

    # Truncation at 10 unique keys (+N more)
    terms: list[Expr] = [
        Column("missing_1"),
        Eq(Column("secret_col"), StringLiteral("a")),
        NotEq(Column("secret_col"), StringLiteral("a")),
        Gt(Column("secret_col"), StringLiteral("a")),
        GtEq(Column("secret_col"), StringLiteral("a")),
        Lt(Column("secret_col"), StringLiteral("a")),
        LtEq(Column("secret_col"), StringLiteral("a")),
        Eq(Column("f1"), Column("f2")),
        NotEq(Column("f1"), Column("f2")),
        IsNan(StringLiteral("a")),
        StartsWith(Column("secret_col"), StringLiteral("a")),
        EndsWith(Column("secret_col"), StringLiteral("a")),
    ]
    tree: Expr = terms[0]
    for term in terms[1:]:
        tree = And(tree, term)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert validate_ir_types(tree, bq_types=bq_types) == Unsupported()
    assert len(caplog.messages) == 1
    assert "degraded 12 node(s):" in caplog.messages[0]
    assert caplog.messages[0].endswith(", +2 more")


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
    root = Unsupported(operands=(Column("a"), Column("b")))
    all_nodes, all_children = flatten_expr_bfs(root)
    assert len(all_nodes) == 3
    assert all_children[0] == (1, 2)

    pruned_nodes, pruned_children = flatten_expr_bfs(root, descend_unsupported=False)
    assert pruned_nodes == [root]
    assert pruned_children == [()]
