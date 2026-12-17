"""Shared scalar-literal BigQuery type helpers for parser and validation stages.

Imported only by `core/compiler/parser/list_.py` and `core/compiler/datatypes.py`
so Stage 1 and Stage 2 share one source of truth for homogeneous scalar
`ListLiteral` validation without coupling `ir/`, `_traversal.py`, `rewriter/`,
or `sql/` to `core/types.py`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from polars_bigquery.core.compiler.ir.base import Expr
from polars_bigquery.core.compiler.ir.boolean import BoolLiteral
from polars_bigquery.core.compiler.ir.numeric import FloatLiteral, IntLiteral
from polars_bigquery.core.compiler.ir.string import StringLiteral
from polars_bigquery.core.compiler.ir.temporal import DateLiteral, TimestampLiteral
from polars_bigquery.core.types import BQType


def scalar_literal_bq_type(node: Expr) -> BQType | None:
    """Return the `BQType` for a supported non-null, non-`NaN` scalar literal, else `None`.

    Maps `BoolLiteral -> BOOL`, `IntLiteral -> INT64`, finite/`±inf`
    `FloatLiteral -> FLOAT64`, `StringLiteral -> STRING`, `DateLiteral -> DATE`,
    and `TimestampLiteral -> DATETIME` (when `tz is None`) or `TIMESTAMP`
    (otherwise). Returns `None` for `NullLiteral`, `ListLiteral`,
    `FloatLiteral(nan)`, and non-literal `Expr`s.
    """
    if isinstance(node, BoolLiteral):
        return BQType.BOOL
    if isinstance(node, IntLiteral):
        return BQType.INT64
    if isinstance(node, FloatLiteral):
        return None if math.isnan(node.value) else BQType.FLOAT64
    if isinstance(node, StringLiteral):
        return BQType.STRING
    if isinstance(node, DateLiteral):
        return BQType.DATE
    if isinstance(node, TimestampLiteral):
        return BQType.DATETIME if node.tz is None else BQType.TIMESTAMP
    return None


def list_literal_element_type(values: Sequence[Expr]) -> BQType | None:
    """Return the common scalar `BQType` of a non-empty homogeneous literal sequence, else `None`."""
    if not values:
        return None
    first_type = scalar_literal_bq_type(values[0])
    if first_type is None:
        return None
    if all(scalar_literal_bq_type(value) is first_type for value in values[1:]):
        return first_type
    return None


__all__ = ["list_literal_element_type", "scalar_literal_bq_type"]
