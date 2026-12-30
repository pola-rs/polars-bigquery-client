from __future__ import annotations

import ast
import math
import pathlib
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
from polars_bigquery.core.compiler.ir import (
    And,
    BoolLiteral,
    Column,
    DateLiteral,
    Expr,
    FloatLiteral,
    IntLiteral,
    ListLiteral,
    Literal,
    Not,
    NullLiteral,
    StringLiteral,
    TimestampLiteral,
    TimestampUnit,
    Unsupported,
)
from polars_bigquery.core.compiler.parser.list_ import construct_list_literal
from polars_bigquery.core.types import BQType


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
    }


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
