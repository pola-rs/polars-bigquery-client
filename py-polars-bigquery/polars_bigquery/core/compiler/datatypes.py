"""Iterative schema-aware predicate IR validation pass (Stage 2 of the compiler pipeline).

The predicate compiler pipeline (orchestrated by `polars_bigquery.core.compiler`;
see `docs/designs/polars_bigquery_schema_aware_predicate_compiler.md` for full
design details) runs four stages:

1. **Parse** (`core/compiler/parser/`): Polars expression JSON -> `ir.Expr`.
2. **Validate** (`core/compiler/datatypes.py`, this module): schema-aware type
   validation of `ir.Expr` against BigQuery column types (`bq_types`).
3. **Rewrite** (`core/compiler/rewriter/`): schema-free IR rewrites (`Expr -> Expr`).
4. **Emit SQL** (`core/compiler/sql/`): `ir.Expr` -> BigQuery SQL `AND` conjuncts.

Contract for the validation stage:

1. **Currently rewrite-free:** Never synthesizes new IR operators or rewrites
   IR expressions; invalid, unsupported, or unsafe subtrees are only replaced
   with bare `Unsupported()` (with empty `operands`).
2. **Sole schema-aware pass:** Downstream stages (`rewriter/` and `sql/`) have
   no access to `bq_types`, so this module rejects all type mismatches and
   unsafe type combinations. Existing IR nodes containing `Unsupported()` or
   `NullLiteral()` that are well-typed in context (such as `And(BOOL, NULL)` or
   a `Ternary` with a `NullLiteral()` branch) are retained as-is; the returned
   IR is guaranteed to emit valid BigQuery SQL when run through the rest of the
   pipeline (`rewrite_ir` and `sql.compile_ir_conjuncts_to_sql`, which lower
   `Unsupported()` for partial pushdown and drop bare top-level `NullLiteral()`
   conjuncts that would otherwise emit invalid `WHERE NULL`).
3. **Extension seam for future schema-dependent IR rewrites:** Any future
   bounded IR-to-IR rewrites that depend on BigQuery column types (such as
   rewriting `FLOAT64` `Gt(x, c)` to `Or(Gt(x, c), IsNan(x))`, capped against
   the `20_000`-node ceiling before `rewrite_ir`) belong inside this stage
   rather than in a new pipeline stage or in schema-free `rewriter/`, so
   downstream `rewriter/` and `sql/` remain free of
   `polars_bigquery.core.types` and `polars`.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import logging
import math
import types
from collections.abc import Mapping
from typing import Literal, cast

from polars_bigquery.core.compiler._literals import (
    list_literal_element_type,
    scalar_literal_bq_type,
)
from polars_bigquery.core.compiler._traversal import flatten_expr_bfs, replace_children
from polars_bigquery.core.compiler.ir.base import (
    Column,
    Expr,
    NullLiteral,
    Unsupported,
)
from polars_bigquery.core.compiler.ir.boolean import (
    And,
    BoolLiteral,
    Coalesce,
    FillNull,
    IsNotNull,
    IsNull,
    Not,
    Or,
    Ternary,
    When,
)
from polars_bigquery.core.compiler.ir.comparison import (
    Eq,
    Gt,
    GtEq,
    Lt,
    LtEq,
    NotEq,
)
from polars_bigquery.core.compiler.ir.list_ import IsIn, ListLiteral
from polars_bigquery.core.compiler.ir.numeric import (
    FloatLiteral,
    IntLiteral,
    IsFinite,
    IsInfinite,
    IsNan,
    IsNotNan,
)
from polars_bigquery.core.compiler.ir.string import (
    Contains,
    EndsWith,
    Lowercase,
    StartsWith,
    StringLiteral,
    Uppercase,
)
from polars_bigquery.core.compiler.ir.temporal import DateLiteral, TimestampLiteral
from polars_bigquery.core.types import OPAQUE_BQ_TYPES, BQType

logger = logging.getLogger(__name__)

_MISSING = object()
_MAX_DEBUG_SUMMARY_ENTRIES = 10

_DegradeReason = Literal[
    "unknown_column",
    "float64_comparison",
    "type_mismatch",
    "non_bool_root",
]
_DegradeCounts = collections.Counter[tuple[str, str, tuple[str, ...]]]


class _SpecialTag(enum.Enum):
    NULL = "NULL"
    UNSUPPORTED = "UNSUPPORTED"


_TypeTag = BQType | _SpecialTag


@dataclasses.dataclass(frozen=True, slots=True)
class _TypedSlot:
    expr: Expr
    tag: _TypeTag
    has_unsupported: bool
    can_be_nan: bool = False


_UNSUPPORTED_SLOT = _TypedSlot(Unsupported(), _SpecialTag.UNSUPPORTED, True, False)

# Symmetric implicit casts used by comparisons, Coalesce, FillNull, and Ternary Case 6.
_COMMON_SUPERTYPE_CASTS: Mapping[tuple[BQType, BQType], BQType] = (
    types.MappingProxyType(
        {
            (BQType.INT64, BQType.FLOAT64): BQType.FLOAT64,
            (BQType.FLOAT64, BQType.INT64): BQType.FLOAT64,
            (BQType.INT64, BQType.NUMERIC): BQType.NUMERIC,
            (BQType.NUMERIC, BQType.INT64): BQType.NUMERIC,
            (BQType.DATE, BQType.DATETIME): BQType.DATETIME,
            (BQType.DATETIME, BQType.DATE): BQType.DATETIME,
        }
    )
)

# Asymmetric implicit cast used by IsIn (LHS NUMERIC, INT64 list elements only).
_IS_IN_IMPLICIT_CASTS: Mapping[tuple[BQType, BQType], BQType] = types.MappingProxyType(
    {
        (BQType.NUMERIC, BQType.INT64): BQType.NUMERIC,
    }
)

_LEFT_NAN_SAFE_COMPARISONS = (Eq, NotEq, Lt, LtEq)
_RIGHT_NAN_SAFE_COMPARISONS = (Eq, NotEq, Gt, GtEq)


def _degrade(
    node: Expr,
    reason: _DegradeReason,
    *tags: _TypeTag,
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    """Record a root-cause degradation (when `DEBUG` is enabled) and return `_UNSUPPORTED_SLOT`."""
    if counts is not None:
        counts[(type(node).__name__, reason, tuple(tag.name for tag in tags))] += 1
    return _UNSUPPORTED_SLOT


def _resolve_implicit_cast(
    left: BQType,
    right: BQType,
    *,
    implicit_casts: Mapping[tuple[BQType, BQType], BQType],
) -> BQType | None:
    """Resolve the target `BQType` for two concrete operands under an explicit cast table."""
    if left in OPAQUE_BQ_TYPES or right in OPAQUE_BQ_TYPES:
        return None
    if left is right:
        return left
    return implicit_casts.get((left, right))


def _is_non_nan_numeric_literal(expr: Expr) -> bool:
    """Return `True` if `expr` is an `IntLiteral` or a non-`NaN` `FloatLiteral`."""
    return scalar_literal_bq_type(expr) in (BQType.INT64, BQType.FLOAT64)


def _is_float64_comparison_safe(
    node: Expr, left: _TypedSlot, right: _TypedSlot
) -> bool:
    """Check the rewrite-free 4-case `FLOAT64` `NaN` total-order safety rule."""
    if not left.can_be_nan and not right.can_be_nan:
        return True
    if (
        left.can_be_nan
        and not right.can_be_nan
        and _is_non_nan_numeric_literal(right.expr)
    ):
        return isinstance(node, _LEFT_NAN_SAFE_COMPARISONS)
    if (
        right.can_be_nan
        and not left.can_be_nan
        and _is_non_nan_numeric_literal(left.expr)
    ):
        return isinstance(node, _RIGHT_NAN_SAFE_COMPARISONS)
    return False


@functools.singledispatch
def _validate_node(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    """Validate a single IR node bottom-up; unrecognized subclasses fail closed."""
    return _degrade(node, "type_mismatch", counts=counts)


_validate_node.register(When, _validate_node.dispatch(object))


@_validate_node.register(Unsupported)
def _validate_unsupported(
    node: Unsupported,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    return _UNSUPPORTED_SLOT


@_validate_node.register(Column)
def _validate_column(
    node: Column,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    bq_type = bq_types.get(node.name, _MISSING)
    if bq_type is _MISSING:
        return _degrade(node, "unknown_column", counts=counts)
    if not isinstance(bq_type, BQType):
        msg = (
            f"bq_types values must be BQType, got {type(bq_type).__name__} "
            f"for column {node.name!r}."
        )
        raise TypeError(msg)
    return _TypedSlot(node, bq_type, False, bq_type is BQType.FLOAT64)


@_validate_node.register(NullLiteral)
def _validate_null_literal(
    node: NullLiteral,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    return _TypedSlot(node, _SpecialTag.NULL, False, False)


@_validate_node.register(BoolLiteral)
@_validate_node.register(IntLiteral)
@_validate_node.register(StringLiteral)
@_validate_node.register(DateLiteral)
@_validate_node.register(TimestampLiteral)
def _validate_scalar_literal(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    bq_type = scalar_literal_bq_type(node)
    if bq_type is None:
        return _degrade(node, "type_mismatch", counts=counts)
    return _TypedSlot(node, bq_type, False, False)


@_validate_node.register(FloatLiteral)
def _validate_float_literal(
    node: FloatLiteral,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    # Temporary leaf degradation for NaN literals until NaN comparison rewrites land.
    if math.isnan(node.value):
        return _degrade(node, "type_mismatch", BQType.FLOAT64, counts=counts)
    return _TypedSlot(node, BQType.FLOAT64, False, False)


@_validate_node.register(ListLiteral)
def _validate_list_literal(
    node: ListLiteral,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    return _TypedSlot(node, BQType.ARRAY, False, False)


@_validate_node.register(And)
@_validate_node.register(Or)
def _validate_and_or(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    left, right = children
    for child in (left, right):
        if isinstance(child.tag, BQType) and child.tag is not BQType.BOOL:
            return _degrade(node, "type_mismatch", child.tag, counts=counts)
    if left.tag is not BQType.BOOL and right.tag is not BQType.BOOL:
        if left.tag is _SpecialTag.UNSUPPORTED or right.tag is _SpecialTag.UNSUPPORTED:
            return _UNSUPPORTED_SLOT
        return _degrade(
            node,
            "type_mismatch",
            _SpecialTag.NULL,
            _SpecialTag.NULL,
            counts=counts,
        )
    rebuilt = replace_children(node, (left.expr, right.expr))
    return _TypedSlot(
        rebuilt, BQType.BOOL, left.has_unsupported or right.has_unsupported, False
    )


@_validate_node.register(Not)
def _validate_not(
    node: Not,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    child = children[0]
    if child.tag is _SpecialTag.UNSUPPORTED:
        return _UNSUPPORTED_SLOT
    if child.tag is not BQType.BOOL:
        return _degrade(node, "type_mismatch", child.tag, counts=counts)
    rebuilt = replace_children(node, (child.expr,))
    return _TypedSlot(rebuilt, BQType.BOOL, child.has_unsupported, False)


@_validate_node.register(IsNull)
@_validate_node.register(IsNotNull)
def _validate_null_check(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    child = children[0]
    if child.has_unsupported:
        return _UNSUPPORTED_SLOT
    if child.tag is _SpecialTag.NULL or child.tag is BQType.ARRAY:
        return _degrade(node, "type_mismatch", child.tag, counts=counts)
    rebuilt = replace_children(node, (child.expr,))
    return _TypedSlot(rebuilt, BQType.BOOL, False, False)


@_validate_node.register(Coalesce)
@_validate_node.register(FillNull)
def _validate_coalesce_or_fill_null(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    if not children:
        return _degrade(node, "type_mismatch", counts=counts)
    if any(child.has_unsupported for child in children):
        return _UNSUPPORTED_SLOT
    child_tags: list[BQType] = []
    for child in children:
        if not isinstance(child.tag, BQType):
            return _degrade(node, "type_mismatch", child.tag, counts=counts)
        child_tags.append(child.tag)
    acc = _resolve_implicit_cast(
        child_tags[0], child_tags[0], implicit_casts=_COMMON_SUPERTYPE_CASTS
    )
    if acc is None:
        return _degrade(node, "type_mismatch", child_tags[0], counts=counts)
    for tag in child_tags[1:]:
        resolved = _resolve_implicit_cast(
            acc, tag, implicit_casts=_COMMON_SUPERTYPE_CASTS
        )
        if resolved is None:
            return _degrade(node, "type_mismatch", acc, tag, counts=counts)
        acc = resolved
    rebuilt = replace_children(node, tuple(child.expr for child in children))
    return _TypedSlot(rebuilt, acc, False, any(child.can_be_nan for child in children))


@_validate_node.register(Ternary)
def _validate_ternary(
    node: Ternary,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    pred, truthy, falsy = children
    if pred.tag not in (BQType.BOOL, _SpecialTag.UNSUPPORTED):
        return _degrade(node, "type_mismatch", pred.tag, counts=counts)

    # Case 1: either branch is opaque (including ListLiteral).
    for branch in (truthy, falsy):
        if branch.tag in OPAQUE_BQ_TYPES:
            return _degrade(node, "type_mismatch", branch.tag, counts=counts)

    t_tag, f_tag = truthy.tag, falsy.tag
    any_unsup = pred.has_unsupported or truthy.has_unsupported or falsy.has_unsupported

    # Case 2: both branches UNSUPPORTED.
    if t_tag is _SpecialTag.UNSUPPORTED and f_tag is _SpecialTag.UNSUPPORTED:
        return _UNSUPPORTED_SLOT

    # Case 4 & Case 5: exactly one branch UNSUPPORTED.
    if t_tag is _SpecialTag.UNSUPPORTED or f_tag is _SpecialTag.UNSUPPORTED:
        other_tag = f_tag if t_tag is _SpecialTag.UNSUPPORTED else t_tag
        if other_tag not in (BQType.BOOL, _SpecialTag.NULL):
            return _UNSUPPORTED_SLOT
        rebuilt = replace_children(node, (pred.expr, truthy.expr, falsy.expr))
        return _TypedSlot(rebuilt, BQType.BOOL, True, False)

    # Case 3: both branches NULL.
    if t_tag is _SpecialTag.NULL and f_tag is _SpecialTag.NULL:
        rebuilt = replace_children(node, (pred.expr, truthy.expr, falsy.expr))
        return _TypedSlot(rebuilt, _SpecialTag.NULL, any_unsup, False)

    # Case 6: concrete non-opaque branches, or one concrete branch and one NULL.
    # Check non-BOOL + any_unsup before cast resolution so a speculative Case 4
    # BOOL tag cannot emit a spurious type_mismatch log against a scalar sibling.
    has_non_bool_scalar = (isinstance(t_tag, BQType) and t_tag is not BQType.BOOL) or (
        isinstance(f_tag, BQType) and f_tag is not BQType.BOOL
    )
    if has_non_bool_scalar and any_unsup:
        return _UNSUPPORTED_SLOT

    if t_tag is _SpecialTag.NULL:
        resolved: BQType | None = cast(BQType, f_tag)
    elif f_tag is _SpecialTag.NULL:
        resolved = cast(BQType, t_tag)
    else:
        resolved = _resolve_implicit_cast(
            cast(BQType, t_tag),
            cast(BQType, f_tag),
            implicit_casts=_COMMON_SUPERTYPE_CASTS,
        )
    if resolved is None:
        return _degrade(node, "type_mismatch", t_tag, f_tag, counts=counts)

    rebuilt = replace_children(node, (pred.expr, truthy.expr, falsy.expr))
    if resolved is BQType.BOOL:
        return _TypedSlot(rebuilt, BQType.BOOL, any_unsup, False)
    return _TypedSlot(rebuilt, resolved, False, truthy.can_be_nan or falsy.can_be_nan)


@_validate_node.register(Eq)
@_validate_node.register(NotEq)
@_validate_node.register(Gt)
@_validate_node.register(GtEq)
@_validate_node.register(Lt)
@_validate_node.register(LtEq)
def _validate_comparison(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    left, right = children
    if left.has_unsupported or right.has_unsupported:
        return _UNSUPPORTED_SLOT
    if not isinstance(left.tag, BQType) or not isinstance(right.tag, BQType):
        return _degrade(node, "type_mismatch", left.tag, right.tag, counts=counts)
    resolved = _resolve_implicit_cast(
        left.tag, right.tag, implicit_casts=_COMMON_SUPERTYPE_CASTS
    )
    if resolved is None:
        return _degrade(node, "type_mismatch", left.tag, right.tag, counts=counts)
    if resolved is BQType.FLOAT64 and not _is_float64_comparison_safe(
        node, left, right
    ):
        return _degrade(node, "float64_comparison", left.tag, right.tag, counts=counts)
    rebuilt = replace_children(node, (left.expr, right.expr))
    return _TypedSlot(rebuilt, BQType.BOOL, False, False)


@_validate_node.register(IsIn)
def _validate_is_in(
    node: IsIn,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    left, right = children
    if left.has_unsupported or right.has_unsupported:
        return _UNSUPPORTED_SLOT
    if not isinstance(left.tag, BQType) or left.tag in OPAQUE_BQ_TYPES:
        return _degrade(node, "type_mismatch", left.tag, counts=counts)
    if not isinstance(right.expr, ListLiteral):
        return _degrade(node, "type_mismatch", left.tag, right.tag, counts=counts)
    elem_type = list_literal_element_type(right.expr.values)
    if elem_type is None:
        return _degrade(node, "type_mismatch", left.tag, counts=counts)
    if (
        _resolve_implicit_cast(
            left.tag, elem_type, implicit_casts=_IS_IN_IMPLICIT_CASTS
        )
        is None
    ):
        return _degrade(node, "type_mismatch", left.tag, elem_type, counts=counts)
    rebuilt = replace_children(node, (left.expr, right.expr))
    return _TypedSlot(rebuilt, BQType.BOOL, False, False)


@_validate_node.register(IsNan)
@_validate_node.register(IsNotNan)
@_validate_node.register(IsInfinite)
@_validate_node.register(IsFinite)
def _validate_float_predicate(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    child = children[0]
    if child.has_unsupported:
        return _UNSUPPORTED_SLOT
    if child.tag not in (BQType.FLOAT64, BQType.INT64):
        return _degrade(node, "type_mismatch", child.tag, counts=counts)
    rebuilt = replace_children(node, (child.expr,))
    return _TypedSlot(rebuilt, BQType.BOOL, False, False)


@_validate_node.register(Uppercase)
@_validate_node.register(Lowercase)
def _validate_string_unary(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    child = children[0]
    if child.has_unsupported:
        return _UNSUPPORTED_SLOT
    if child.tag is not BQType.STRING:
        return _degrade(node, "type_mismatch", child.tag, counts=counts)
    rebuilt = replace_children(node, (child.expr,))
    return _TypedSlot(rebuilt, BQType.STRING, False, False)


@_validate_node.register(StartsWith)
@_validate_node.register(EndsWith)
@_validate_node.register(Contains)
def _validate_string_binary(
    node: Expr,
    children: tuple[_TypedSlot, ...],
    bq_types: Mapping[str, BQType],
    counts: _DegradeCounts | None,
) -> _TypedSlot:
    left, right = children
    if left.has_unsupported or right.has_unsupported:
        return _UNSUPPORTED_SLOT
    for child in (left, right):
        if child.tag is not BQType.STRING:
            return _degrade(node, "type_mismatch", child.tag, counts=counts)
    rebuilt = replace_children(node, (left.expr, right.expr))
    return _TypedSlot(rebuilt, BQType.BOOL, False, False)


def validate_ir_types(root: Expr, *, bq_types: Mapping[str, BQType]) -> Expr:
    """Validate an IR tree bottom-up against `bq_types` without Python recursion.

    This pass is currently rewrite-free: it never synthesizes new IR operators
    or rewrites expressions, and instead replaces invalid, unsupported, or
    unsafe subtrees (and any non-`BOOL` root) with bare `Unsupported()`.
    Because it is the sole schema-aware pass in the predicate compiler pipeline
    (see `polars_bigquery.core.compiler` and
    `docs/designs/polars_bigquery_schema_aware_predicate_compiler.md`), existing
    well-typed nodes containing `Unsupported()` or `NullLiteral()` (such as
    `And(BOOL, NULL)`) are retained as-is and guaranteed to emit valid BigQuery
    SQL when run through `rewrite_ir` and `sql.compile_ir_conjuncts_to_sql`
    (which lower `Unsupported()` for partial pushdown and drop bare top-level
    `NullLiteral()` conjuncts). Any future bounded schema-dependent IR rewrites
    (such as rewriting `FLOAT64` `Gt(x, c)` to `Or(Gt(x, c), IsNan(x))`, capped
    before `rewrite_ir`) belong inside this stage—rather than in a new stage or
    in `rewriter/`—so `rewriter/` and `sql/` stay free of
    `polars_bigquery.core.types` and `polars`.
    """
    if not isinstance(bq_types, Mapping):
        msg = f"bq_types must be a Mapping[str, BQType], got {type(bq_types).__name__}."
        raise TypeError(msg)

    counts: _DegradeCounts | None = (
        collections.Counter() if logger.isEnabledFor(logging.DEBUG) else None
    )
    nodes, children_map = flatten_expr_bfs(root, descend_unsupported=False)
    slots: list[_TypedSlot] = [_UNSUPPORTED_SLOT] * len(nodes)
    for idx in range(len(nodes) - 1, -1, -1):
        child_slots = tuple(slots[c_idx] for c_idx in children_map[idx])
        slots[idx] = _validate_node(nodes[idx], child_slots, bq_types, counts)

    root_slot = slots[0]
    if root_slot.tag not in (BQType.BOOL, _SpecialTag.UNSUPPORTED):
        result = _degrade(root, "non_bool_root", root_slot.tag, counts=counts).expr
    else:
        result = root_slot.expr

    if counts:
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        entries = [
            (
                f"{node_cls}:{reason}[{','.join(tags)}] x {count}"
                if tags
                else f"{node_cls}:{reason} x {count}"
            )
            for (node_cls, reason, tags), count in ordered[:_MAX_DEBUG_SUMMARY_ENTRIES]
        ]
        if len(ordered) > _MAX_DEBUG_SUMMARY_ENTRIES:
            entries.append(f"+{len(ordered) - _MAX_DEBUG_SUMMARY_ENTRIES} more")
        logger.debug(
            "Predicate type validation degraded %d node(s): %s",
            sum(counts.values()),
            ", ".join(entries),
        )

    return result


__all__ = ["validate_ir_types"]
