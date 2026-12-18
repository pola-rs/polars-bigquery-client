from __future__ import annotations

import ast
import dataclasses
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


def _compile_ir(
    root: Expr, *, bq_types: Mapping[str, BQType]
) -> compiler.CompiledPredicate:
    validated = validate_ir_types(root, bq_types=bq_types)
    rewritten = rewrite_ir(validated)
    conjuncts, is_exact = compile_ir_conjuncts_to_sql(rewritten)
    return compiler.CompiledPredicate(conjuncts=conjuncts, is_exact=is_exact)


def test_unknown_subclass_fails_closed(caplog) -> None:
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


def test_non_bool_roots_degrade() -> None:
    bq_types = {
        "i": BQType.INT64,
        "s": BQType.STRING,
        "j": BQType.JSON,
        "arr": BQType.ARRAY,
    }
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


def test_boolean_partial_pushdown_and_null_combinations(caplog) -> None:
    bq_types = {"flag": BQType.BOOL}
    flag = Column("flag")

    # And partial pushdown & De Morgan Not(Or(bool, Unsupported))
    assert validate_ir_types(And(flag, Unsupported()), bq_types=bq_types) == And(
        flag, Unsupported()
    )
    assert _compile_ir(
        And(flag, Unsupported()), bq_types=bq_types
    ) == compiler.CompiledPredicate(("`flag`",), False)
    assert _compile_ir(
        Not(Or(flag, Unsupported())), bq_types=bq_types
    ) == compiler.CompiledPredicate(("(NOT `flag`)",), False)

    # (BOOL, NULL) in either order kept
    for op in (And, Or):
        assert validate_ir_types(op(flag, NullLiteral()), bq_types=bq_types) == op(
            flag, NullLiteral()
        )
        assert validate_ir_types(op(NullLiteral(), flag), bq_types=bq_types) == op(
            NullLiteral(), flag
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
                validate_ir_types(null_cls(And(flag, Unsupported())), bq_types=bq_types)
                == Unsupported()
            )
    assert caplog.messages == []


def test_when_and_opaque_null_checks_and_core_ops(caplog) -> None:
    bq_types = {
        "flag": BQType.BOOL,
        "j": BQType.JSON,
        "g": BQType.GEOGRAPHY,
        "st": BQType.STRUCT,
        "arr": BQType.ARRAY,
    }

    # Hand-built When always degrades with type_mismatch
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                When(operands=(Column("flag"), BoolLiteral(True), BoolLiteral(False))),
                bq_types=bq_types,
            )
            == Unsupported()
        )
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): When:type_mismatch x 1"
    ]

    # Opaque null checks: JSON/GEOGRAPHY/STRUCT allowed; ARRAY and ListLiteral degraded
    for col in ("j", "g", "st"):
        assert _compile_ir(
            IsNull(Column(col)), bq_types=bq_types
        ) == compiler.CompiledPredicate((f"(`{col}` IS NULL)",), True)
        assert _compile_ir(
            IsNotNull(Column(col)), bq_types=bq_types
        ) == compiler.CompiledPredicate((f"(`{col}` IS NOT NULL)",), True)
    assert validate_ir_types(IsNull(Column("arr")), bq_types=bq_types) == Unsupported()
    assert (
        validate_ir_types(IsNotNull(Column("arr")), bq_types=bq_types) == Unsupported()
    )
    assert (
        validate_ir_types(
            IsNull(ListLiteral(values=(IntLiteral(1),))), bq_types=bq_types
        )
        == Unsupported()
    )

    # Float predicates accept only FLOAT64 and INT64
    for bq_type in _ALL_BQ_TYPES:
        for pred_cls in (IsNan, IsNotNan, IsInfinite, IsFinite):
            node = pred_cls(Column("c"))
            res = validate_ir_types(node, bq_types={"c": bq_type})
            if bq_type in (BQType.FLOAT64, BQType.INT64):
                assert res == node
            else:
                assert res == Unsupported()

    # FloatLiteral(nan) degrades at the leaf
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert validate_ir_types(IsNan(FloatLiteral(math.nan)), bq_types={}) == (
            Unsupported()
        )
    assert caplog.messages == [
        "Predicate type validation degraded 1 node(s): FloatLiteral:type_mismatch[FLOAT64] x 1"
    ]

    # String operators require STRING
    for bq_type in _ALL_BQ_TYPES:
        for unary_cls in (Uppercase, Lowercase):
            node = StartsWith(unary_cls(Column("c")), StringLiteral("X"))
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


def test_case_sensitivity_deep_trees_and_operand_pruning(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        res = validate_ir_types(IsNull(Column("Id")), bq_types={"id": BQType.INT64})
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
    deep_and: Expr = Column("flag")
    for _ in range(2_500):
        deep_and = And(deep_and, Column("flag"))
    assert validate_ir_types(deep_and, bq_types={"flag": BQType.BOOL}) is deep_and

    # 2,500-deep And chain with a pruned leaf (forces full spine rebuild; checked
    # iteratively so Python's recursive dataclass __eq__ is never invoked).
    sibling = Column("flag")
    deep_and_unsup: Expr = Unsupported(operands=(Column("secret_col"),))
    for _ in range(2_500):
        deep_and_unsup = And(deep_and_unsup, sibling)
    rebuilt_and = validate_ir_types(deep_and_unsup, bq_types={"flag": BQType.BOOL})
    assert rebuilt_and is not deep_and_unsup
    curr: Expr = rebuilt_and
    for _ in range(2_500):
        assert isinstance(curr, And)
        assert curr.right is sibling
        curr = curr.left
    assert isinstance(curr, Unsupported) and curr.operands == ()


def test_debug_summary_logging_bounded_and_pii_safe(caplog) -> None:
    bq_types = {"secret_col": BQType.INT64, "flag": BQType.BOOL}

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

    # No literal value or column name leaked on type_mismatch or non_bool_root
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert (
            validate_ir_types(
                StartsWith(Column("secret_col"), StringLiteral("secret_val_123")),
                bq_types=bq_types,
            )
            == Unsupported()
        )
    assert len(caplog.messages) == 1
    msg = caplog.messages[0]
    assert "secret_col" not in msg
    assert "secret_val_123" not in msg
    assert "StartsWith:type_mismatch[INT64] x 1" in msg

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
        assert validate_ir_types(Column("flag"), bq_types=bq_types) != Unsupported()
    assert caplog.messages == []

    # Truncation at 10 unique keys (+N more)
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
    tree: Expr = terms[0]
    for term in terms[1:]:
        tree = And(tree, term)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_DATATYPES_LOGGER):
        assert validate_ir_types(tree, bq_types=bq_types) == Unsupported()
    assert len(caplog.messages) == 1
    assert "degraded 12 node(s):" in caplog.messages[0]
    assert caplog.messages[0].endswith(", +2 more")


def test_flatten_expr_bfs_descend_unsupported_false() -> None:
    root = Unsupported(operands=(Column("a"), Column("b")))
    all_nodes, all_children = flatten_expr_bfs(root)
    assert len(all_nodes) == 3
    assert all_children[0] == (1, 2)

    pruned_nodes, pruned_children = flatten_expr_bfs(root, descend_unsupported=False)
    assert pruned_nodes == [root]
    assert pruned_children == [()]
