"""Predicate compiler pipeline translating Polars filter expressions to BigQuery SQL.

`compile_predicate` runs a four-stage pipeline (see
`docs/designs/polars_bigquery_schema_aware_predicate_compiler.md` for full
design details):

1. **Parse** (`core/compiler/parser/`): `json_to_ir` parses serialized Polars
   expression JSON into an `ir.Expr` tree.
2. **Validate** (`core/compiler/datatypes.py`): `validate_ir_types` performs
   schema-aware validation of the IR against BigQuery column types
   (`bq_types`), degrading invalid or unsafe subtrees to bare `Unsupported()`.
3. **Rewrite** (`core/compiler/rewriter/`): `rewrite_ir` applies schema-free
   IR rewrites (`Expr -> Expr`) while preserving partial pushdown.
4. **Emit SQL** (`core/compiler/sql/`): `compile_ir_conjuncts_to_sql` lowers
   the rewritten IR into BigQuery SQL `AND` conjuncts and an `is_exact` flag.

Executors (`core/executors/read_api.py` and `core/executors/query.py`) then
apply query-size guardrails and combine pushed-down SQL with local Polars
filtering whenever `is_exact` is `False`.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

from polars_bigquery.core.compiler import datatypes, ir, parser, rewriter, sql
from polars_bigquery.core.compiler.datatypes import validate_ir_types
from polars_bigquery.core.compiler.parser import json_to_ir
from polars_bigquery.core.compiler.rewriter import rewrite_ir
from polars_bigquery.core.compiler.sql import ir_to_sql
from polars_bigquery.core.types import BQType

logger = logging.getLogger(__name__)

__all__ = [
    "CompiledPredicate",
    "compile_predicate",
    "datatypes",
    "format_conjuncts_sql",
    "formatted_conjuncts_byte_length",
    "formatted_conjuncts_byte_length_from_stats",
    "ir",
    "ir_to_sql",
    "json_to_ir",
    "parser",
    "rewrite_ir",
    "rewriter",
    "sql",
    "validate_ir_types",
]


def format_conjuncts_sql(conjuncts: Sequence[str]) -> str:
    """Join SQL conjuncts with flat, single-pass parenthesized `AND`.

    Emits `""` for 0 conjuncts, `conjuncts[0]` for 1 conjunct, and
    `({c0} AND {c1} AND ...)` for 2+ conjuncts using a single `O(N)` join so
    large conjunctions avoid `O(N^2)` string reallocation and `(N-1)`-deep
    parenthesis nesting in BigQuery's SQL parser.

    Precondition: each item in `conjuncts` MUST be an atomic or already
    parenthesized SQL boolean expression that binds at least as tightly as
    `AND` (for example, conjuncts produced by `compile_ir_conjuncts_to_sql`).
    Passing an unparenthesized `OR` expression (such as ``"a = 1 OR b = 2"``)
    would change operator precedence relative to `AND`.
    """
    if not conjuncts:
        return ""
    if len(conjuncts) == 1:
        return conjuncts[0]
    return f"({' AND '.join(conjuncts)})"


def formatted_conjuncts_byte_length_from_stats(count: int, total_bytes: int) -> int:
    """Return the exact UTF-8 byte length of `format_conjuncts_sql(...)` from `(count, total_bytes)`."""
    if count <= 0:
        return 0
    if count == 1:
        return total_bytes
    # "(" + c0 + " AND " + c1 + ... + ")"  -> 5 bytes per " AND " + 2 outer parens
    return total_bytes + 5 * (count - 1) + 2


def formatted_conjuncts_byte_length(conjunct_byte_lengths: Sequence[int]) -> int:
    """Return the exact UTF-8 byte length of `format_conjuncts_sql(...)` in `O(1)` memory."""
    return formatted_conjuncts_byte_length_from_stats(
        len(conjunct_byte_lengths),
        sum(conjunct_byte_lengths),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class CompiledPredicate:
    """Structured result of compiling a Polars filter expression into SQL."""

    conjuncts: tuple[str, ...]
    is_exact: bool

    @property
    def sql(self) -> str:
        """Combined BigQuery SQL boolean expression for all conjuncts."""
        return format_conjuncts_sql(self.conjuncts)


def _require_bq_types_mapping(bq_types: object) -> None:
    """Raise `TypeError` unless `bq_types` is a `Mapping`."""
    if not isinstance(bq_types, Mapping):
        msg = f"bq_types must be a Mapping[str, BQType], got {type(bq_types).__name__}."
        raise TypeError(msg)


def _json_expr_to_compiled_predicate(
    expr_json: dict[str, Any], *, bq_types: Mapping[str, BQType]
) -> CompiledPredicate:
    """Compile a Polars expression JSON dict into structured `AND` conjuncts.

    `validate_ir_types` is the sole schema-aware compiler stage (currently
    rewrite-free): it retains existing well-typed `Unsupported()` and
    `NullLiteral()` nodes (such as `And(BOOL, NULL)`), relying on `rewrite_ir`
    and `sql.compile_ir_conjuncts_to_sql` to lower `Unsupported()` for partial
    pushdown and drop bare top-level `NullLiteral()` conjuncts.
    """
    _require_bq_types_mapping(bq_types)
    ir_tree = json_to_ir(expr_json)
    ir_tree = validate_ir_types(ir_tree, bq_types=bq_types)
    ir_tree = rewrite_ir(ir_tree)
    conjuncts, is_exact = sql.compile_ir_conjuncts_to_sql(ir_tree)
    return CompiledPredicate(conjuncts=conjuncts, is_exact=is_exact)


def compile_predicate(
    predicate: pl.Expr, *, bq_types: Mapping[str, BQType]
) -> CompiledPredicate:
    """Compile a Polars filter expression into structured SQL conjuncts and exactness."""
    _require_bq_types_mapping(bq_types)
    predicate_json_file = io.BytesIO()
    try:
        predicate.meta.serialize(predicate_json_file, format="json")
        predicate_json_file.seek(0)
        predicate_json = json.load(predicate_json_file)
        return _json_expr_to_compiled_predicate(predicate_json, bq_types=bq_types)
    except (RecursionError, json.JSONDecodeError, pl.exceptions.PolarsError):
        logger.debug(
            "Predicate could not be serialized or parsed; falling back to local filtering.",
        )
        return CompiledPredicate(conjuncts=(), is_exact=False)
