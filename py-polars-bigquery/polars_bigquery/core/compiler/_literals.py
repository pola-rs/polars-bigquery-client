"""Shared scalar-literal BigQuery type helpers for parser and validation stages.

Intended to be imported only by `core/compiler/parser/list_.py` and the Stage 2
validation pass so Stage 1 and Stage 2 share one source of truth for homogeneous
scalar `ListLiteral` validation without coupling `ir/`, `_traversal.py`,
`rewriter/`, or `sql/` to `core/types.py`.
"""

from __future__ import annotations

import math
import types
from collections.abc import Mapping, Sequence

from polars_bigquery.core.compiler.ir.base import Expr
from polars_bigquery.core.compiler.ir.boolean import BoolLiteral
from polars_bigquery.core.compiler.ir.numeric import FloatLiteral, IntLiteral
from polars_bigquery.core.compiler.ir.string import StringLiteral
from polars_bigquery.core.compiler.ir.temporal import DateLiteral, TimestampLiteral
from polars_bigquery.core.types import BQType

_FIXED_SCALAR_LITERAL_TYPES: Mapping[type[Expr], BQType] = types.MappingProxyType(
    {
        BoolLiteral: BQType.BOOL,
        IntLiteral: BQType.INT64,
        StringLiteral: BQType.STRING,
        DateLiteral: BQType.DATE,
    }
)


def scalar_literal_bq_type(node: Expr) -> BQType | None:
    """Return the `BQType` for a supported non-null, non-`NaN` scalar literal, else `None`.

    Maps exact literal classes `BoolLiteral -> BOOL`, `IntLiteral -> INT64`,
    finite/`±inf` `FloatLiteral -> FLOAT64`, `StringLiteral -> STRING`,
    `DateLiteral -> DATE`, and `TimestampLiteral -> DATETIME` (when `tz is None`)
    or `TIMESTAMP` (otherwise). Returns `None` for `NullLiteral`, `ListLiteral`,
    `FloatLiteral(nan)`, and non-literal `Expr`s.
    """
    node_type = type(node)
    fixed = _FIXED_SCALAR_LITERAL_TYPES.get(node_type)
    if fixed is not None:
        return fixed
    if node_type is FloatLiteral:
        assert isinstance(node, FloatLiteral)
        return None if math.isnan(node.value) else BQType.FLOAT64
    if node_type is TimestampLiteral:
        assert isinstance(node, TimestampLiteral)
        return BQType.DATETIME if node.tz is None else BQType.TIMESTAMP
    return None


def list_literal_element_type(values: Sequence[Expr]) -> BQType | None:
    """Return the common scalar `BQType` of a non-empty homogeneous literal sequence, else `None`."""
    it = iter(values)
    first = next(it, None)
    if first is None:
        return None
    first_type = scalar_literal_bq_type(first)
    if first_type is None:
        return None
    if all(scalar_literal_bq_type(value) is first_type for value in it):
        return first_type
    return None


__all__ = ["list_literal_element_type", "scalar_literal_bq_type"]
