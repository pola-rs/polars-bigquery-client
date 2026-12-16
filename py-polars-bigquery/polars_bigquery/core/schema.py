from __future__ import annotations

import dataclasses
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import polars as pl
from polars.datatypes import (
    Binary,
    Boolean,
    DataType,
    Date,
    Datetime,
    Decimal,
    Field,
    Float64,
    Int64,
    List,
    String,
    Struct,
    Time,
)

import polars_bigquery.exceptions
from polars_bigquery.core.types import (
    BQ_NUMERIC_MAX_PRECISION,
    BQ_NUMERIC_MAX_SCALE,
    GEOGRAPHY_EXTENSION_METADATA,
    GEOGRAPHY_EXTENSION_NAME,
    JSON_EXTENSION_NAME,
    BQType,
    build_extension_dtype,
)

# BigQuery enforces a maximum STRUCT nesting depth of 15. Cap schema parsing
# well above that ceiling so pathological payloads fail with BigQueryError
# instead of Python RecursionError.
MAX_SCHEMA_NESTING_DEPTH = 64

ExtensionDtypeBuilder = Callable[[str, DataType, str | None], DataType]

_VALID_FIELD_MODES = frozenset({"", "nullable", "required", "repeated"})


@dataclasses.dataclass(frozen=True)
class SkippedColumn:
    """Metadata describing a top-level BigQuery column omitted during schema extraction."""

    name: str
    reason: str
    path: str


@dataclasses.dataclass(frozen=True, slots=True)
class ExtractedSchema:
    """Result of extracting a Polars schema, skipped columns, and BigQuery types."""

    polars_schema: pl.Schema
    skipped_columns: tuple[SkippedColumn, ...]
    bq_types: Mapping[str, BQType]


_UnsupportedKind = Literal[
    "bignumeric",
    "interval",
    "range",
    "timestamp_precision",
    "mode",
    "type",
]


@dataclasses.dataclass(frozen=True, slots=True)
class _UnsupportedField:
    """Structural sentinel returned when a field or nested subfield cannot be mapped."""

    kind: _UnsupportedKind
    reason: str
    path: str
    detail: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class _ExtensionTypeSpec:
    """Arrow extension mapping specification for a BigQuery SQL extension type."""

    extension_name: str
    metadata: str | None
    bq_type: BQType


def _format_bignumeric_message(target: str) -> str:
    return (
        f"Polars does not support BigQuery BIGNUMERIC/BIGDECIMAL columns "
        f"(Decimal precision > {BQ_NUMERIC_MAX_PRECISION}) in LazyFrame schema "
        f"for column(s): {target}. "
        "Cast them to NUMERIC, FLOAT64, or STRING in SQL or exclude them."
    )


def format_bignumeric_error(columns: Sequence[str]) -> str:
    """Format the canonical `UnsupportedTypeError` message for `BIGNUMERIC` columns."""
    return _format_bignumeric_message(", ".join(repr(col) for col in columns))


def _format_unsupported_field_error(top_col_name: str, field: _UnsupportedField) -> str:
    """Format a strict `UnsupportedTypeError` message preserving nested field paths."""
    location = (
        repr(top_col_name)
        if field.path == top_col_name
        else f"{top_col_name!r} (at {field.path!r})"
    )
    if field.kind == "bignumeric":
        return _format_bignumeric_message(location)
    if field.kind == "interval":
        return (
            f"BigQuery INTERVAL column {location} is not supported over "
            "Arrow C Data Interface FFI. Cast it in SQL or exclude it."
        )
    if field.kind == "range":
        return (
            f"BigQuery RANGE column {location} is not supported in Polars. "
            "Cast it in SQL or exclude it."
        )
    if field.kind == "timestamp_precision":
        return (
            f"BigQuery {field.reason} column {location} "
            "is not supported in Polars. Cast to microsecond TIMESTAMP in SQL."
        )
    if field.kind == "mode":
        return f"BigQuery column {location} uses unsupported field mode {field.detail}."
    return f"got unexpected BigQuery type: {field.detail} (column {location})"


# Mapping of casefolded BigQuery REST scalar type names (and legacy SQL aliases)
# to `(BQType, dtype_factory)` pairs so every lookup produces a fresh `DataType`
# instance and keeps Polars and BigQuery type mappings in sync.
# https://cloud.google.com/bigquery/docs/data-types
_SCALAR_TYPE_MAP: dict[str, tuple[BQType, Callable[[], DataType]]] = {
    "bool": (BQType.BOOL, Boolean),
    "boolean": (BQType.BOOL, Boolean),
    "bytes": (BQType.BYTES, Binary),
    "date": (BQType.DATE, Date),
    # In BigQuery DATETIME is naive (no associated timezone) and TIMESTAMP is UTC.
    # https://stackoverflow.com/a/47724366/101923
    "datetime": (BQType.DATETIME, lambda: Datetime(time_unit="us")),
    "float": (BQType.FLOAT64, Float64),
    "float64": (BQType.FLOAT64, Float64),
    "integer": (BQType.INT64, Int64),
    "int64": (BQType.INT64, Int64),
    # BigQuery NUMERIC type has precision 38 and scale 9.
    # https://cloud.google.com/bigquery/docs/reference/standard-sql/data-types#decimal_types
    "numeric": (
        BQType.NUMERIC,
        lambda: Decimal(precision=BQ_NUMERIC_MAX_PRECISION, scale=BQ_NUMERIC_MAX_SCALE),
    ),
    "decimal": (
        BQType.NUMERIC,
        lambda: Decimal(precision=BQ_NUMERIC_MAX_PRECISION, scale=BQ_NUMERIC_MAX_SCALE),
    ),
    "string": (BQType.STRING, String),
    "time": (BQType.TIME, Time),
}

# BigQuery Arrow extension types. For `mode="REPEATED"` (`ARRAY<JSON>` /
# `ARRAY<GEOGRAPHY>`), BigQuery attaches `ARROW:extension:name` to the outer
# `List(String())` field rather than the inner `String()` element.
_EXTENSION_TYPE_MAP: dict[str, _ExtensionTypeSpec] = {
    "json": _ExtensionTypeSpec(
        extension_name=JSON_EXTENSION_NAME,
        metadata=None,
        bq_type=BQType.JSON,
    ),
    "geography": _ExtensionTypeSpec(
        extension_name=GEOGRAPHY_EXTENSION_NAME,
        metadata=GEOGRAPHY_EXTENSION_METADATA,
        bq_type=BQType.GEOGRAPHY,
    ),
}

# Known BigQuery types that cannot be represented in Polars schemas or exported
# over Arrow C Data Interface FFI: REST alias -> `(kind, skip_reason)`.
_UNSUPPORTED_TYPE_MAP: dict[str, tuple[_UnsupportedKind, str]] = {
    "bignumeric": ("bignumeric", "BIGNUMERIC"),
    "bigdecimal": ("bignumeric", "BIGNUMERIC"),
    "interval": ("interval", "INTERVAL"),
    "range": ("range", "RANGE"),
}


def _is_supported_timestamp_precision(precision: Any) -> bool:
    return (
        precision is None
        or (
            isinstance(precision, int)
            and not isinstance(precision, bool)
            and precision == 6
        )
        or precision == "6"
    )


def _extract_struct_dtype(
    field: Mapping[str, Any],
    *,
    path: str,
    depth: int,
    extension_dtype_builder: ExtensionDtypeBuilder,
) -> DataType | _UnsupportedField:
    raw_subfields = field.get("fields")
    if raw_subfields is None:
        raw_subfields = []
    elif not isinstance(raw_subfields, Sequence) or isinstance(
        raw_subfields, (str, bytes)
    ):
        msg = (
            "Invalid response from BigQuery: STRUCT 'fields' must be a list, "
            f"got {type(raw_subfields).__name__}."
        )
        raise polars_bigquery.exceptions.BigQueryError(msg)

    polars_fields: list[Field] = []
    seen_names: set[str] = set()
    dup_names: list[str] = []
    dup_seen: set[str] = set()
    for idx, subfield in enumerate(raw_subfields):
        raw_sub_name = subfield.get("name", "")
        sub_name = "" if raw_sub_name is None else raw_sub_name
        if sub_name in seen_names:
            if sub_name not in dup_seen:
                dup_names.append(sub_name)
                dup_seen.add(sub_name)
            continue
        seen_names.add(sub_name)
        sub_path = f"{path}.{sub_name}" if sub_name else f"{path}[{idx}]"
        sub_result = _extract_field_dtype(
            subfield,
            path=sub_path,
            depth=depth + 1,
            extension_dtype_builder=extension_dtype_builder,
        )
        if isinstance(sub_result, _UnsupportedField):
            return sub_result
        sub_dtype, _ = sub_result
        polars_fields.append(Field(sub_name, sub_dtype))

    if dup_names:
        dup_list = ", ".join(repr(name) for name in dup_names)
        struct_name = field.get("name") or "<unnamed>"
        hint = (
            " Alias unnamed STRUCT fields explicitly with `AS`."
            if "" in dup_seen
            else ""
        )
        msg = (
            f"BigQuery STRUCT field {struct_name!r} contains duplicate "
            f"subfield name(s): {dup_list}.{hint}"
        )
        raise ValueError(msg)
    return Struct(polars_fields)


def _extract_field_dtype(
    field: Mapping[str, Any],
    *,
    path: str,
    depth: int = 0,
    extension_dtype_builder: ExtensionDtypeBuilder = build_extension_dtype,
) -> tuple[DataType, BQType] | _UnsupportedField:
    """Convert a BigQuery REST `TableFieldSchema` dict into `(DataType, BQType)`.

    Returns `_UnsupportedField` when the field (or a nested subfield) uses a
    BigQuery type or mode that cannot be represented over Arrow C Data
    Interface / Polars. Callers translate that sentinel at the top-level
    boundary: `extract_schema_metadata()` skips the column with a warning, while
    `extract_schema_from_fields()` raises `UnsupportedTypeError`.

    Note: the REST API uses Legacy SQL data type names, but user-entered schemas
    may include the newer aliases (https://cloud.google.com/bigquery/docs/data-types).

    See: https://docs.cloud.google.com/bigquery/docs/reference/rest/v2/tables#TableFieldSchema
    """
    if depth > MAX_SCHEMA_NESTING_DEPTH:
        msg = (
            "Invalid response from BigQuery: schema nesting depth exceeds "
            f"maximum supported depth ({MAX_SCHEMA_NESTING_DEPTH})."
        )
        raise polars_bigquery.exceptions.BigQueryError(msg)

    raw_mode = field.get("mode")
    mode = (raw_mode or "").casefold()
    if mode not in _VALID_FIELD_MODES:
        return _UnsupportedField(
            kind="mode",
            reason=f"unsupported mode {raw_mode!r}",
            path=path,
            detail=repr(raw_mode),
        )

    type_ = (field.get("type") or "").casefold()

    # Check for BQ ARRAY (Polars List) first because the REST API encodes ARRAY
    # via mode="REPEATED" rather than a separate type name.
    if mode == "repeated":
        ext_spec = _EXTENSION_TYPE_MAP.get(type_)
        if ext_spec is not None:
            return (
                extension_dtype_builder(
                    ext_spec.extension_name,
                    List(String()),
                    ext_spec.metadata,
                ),
                BQType.ARRAY,
            )
        inner_result = _extract_field_dtype(
            {**field, "mode": "NULLABLE"},
            path=path,
            depth=depth + 1,
            extension_dtype_builder=extension_dtype_builder,
        )
        if isinstance(inner_result, _UnsupportedField):
            return inner_result
        inner_dtype, _ = inner_result
        return (List(inner_dtype), BQType.ARRAY)

    if (scalar_entry := _SCALAR_TYPE_MAP.get(type_)) is not None:
        bq_type, dtype_factory = scalar_entry
        return (dtype_factory(), bq_type)

    if (ext_spec := _EXTENSION_TYPE_MAP.get(type_)) is not None:
        return (
            extension_dtype_builder(
                ext_spec.extension_name,
                String(),
                ext_spec.metadata,
            ),
            ext_spec.bq_type,
        )

    if type_ == "timestamp":
        precision = field.get("timestampPrecision")
        if _is_supported_timestamp_precision(precision):
            return (Datetime(time_unit="us", time_zone="UTC"), BQType.TIMESTAMP)
        return _UnsupportedField(
            kind="timestamp_precision",
            reason=f"TIMESTAMP(precision={precision!r})",
            path=path,
        )

    if type_ in ("record", "struct"):
        struct_result = _extract_struct_dtype(
            field,
            path=path,
            depth=depth,
            extension_dtype_builder=extension_dtype_builder,
        )
        if isinstance(struct_result, _UnsupportedField):
            return struct_result
        return (struct_result, BQType.STRUCT)

    if (unsupported := _UNSUPPORTED_TYPE_MAP.get(type_)) is not None:
        kind, skip_reason = unsupported
        return _UnsupportedField(
            kind=kind,
            reason=skip_reason,
            path=path,
        )

    type_label = type_ or "<missing>"
    return _UnsupportedField(
        kind="type",
        reason=f"unsupported type {type_label}",
        path=path,
        detail=type_label,
    )


def extract_schema_from_fields(
    fields: Sequence[Mapping[str, Any]],
    *,
    extension_dtype_builder: ExtensionDtypeBuilder = build_extension_dtype,
) -> ExtractedSchema:
    """Convert BigQuery `TableFieldSchema` entries into an `ExtractedSchema`.

    Strictly validates every entry (no column skipping) for use with
    `scan_query` dry-run schema discovery. Raises `UnsupportedTypeError` when
    any column uses an unsupported BigQuery type or field mode.

    See: https://docs.cloud.google.com/bigquery/docs/reference/rest/v2/tables#TableFieldSchema
    """
    pl_schema: dict[str, DataType] = {}
    bq_types: dict[str, BQType] = {}
    duplicates: list[str] = []
    seen_duplicates: set[str] = set()
    for field in fields:
        name = field["name"]
        if name in pl_schema:
            if name not in seen_duplicates:
                duplicates.append(name)
                seen_duplicates.add(name)
            continue
        result = _extract_field_dtype(
            field,
            path=name,
            extension_dtype_builder=extension_dtype_builder,
        )
        if isinstance(result, _UnsupportedField):
            raise polars_bigquery.exceptions.UnsupportedTypeError(
                _format_unsupported_field_error(name, result)
            )
        dtype, bq_type = result
        pl_schema[name] = dtype
        bq_types[name] = bq_type

    if duplicates:
        dup_list = ", ".join(repr(name) for name in duplicates)
        msg = f"BigQuery schema contains duplicate column name(s): {dup_list}."
        raise ValueError(msg)

    return ExtractedSchema(
        polars_schema=pl.Schema(pl_schema),
        skipped_columns=(),
        bq_types=types.MappingProxyType(bq_types),
    )


def extract_schema_metadata(
    table_metadata: Mapping[str, Any],
    *,
    extension_dtype_builder: ExtensionDtypeBuilder = build_extension_dtype,
) -> ExtractedSchema:
    """Extract a Polars schema, skipped columns, and BigQuery types from BigQuery REST metadata.

    Pure given a deterministic `extension_dtype_builder`; the default
    `build_extension_dtype` consults Polars' global extension registry and
    startup `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR` latch (and logs a warning
    if that environment variable is mutated after import). Raises
    `BigQueryError` when the top-level metadata envelope (`table_metadata`,
    `schema`, `schema.fields`, `timePartitioning`) is malformed or nesting
    exceeds `MAX_SCHEMA_NESTING_DEPTH`.

    See: https://docs.cloud.google.com/bigquery/docs/reference/rest/v2/tables#Table
    """
    if not isinstance(table_metadata, Mapping):
        msg = (
            "Invalid response from BigQuery: expected table metadata object, "
            f"got {type(table_metadata).__name__}."
        )
        raise polars_bigquery.exceptions.BigQueryError(msg)

    raw_schema = table_metadata.get("schema")
    if raw_schema is None:
        fields: Sequence[Mapping[str, Any]] = ()
    elif not isinstance(raw_schema, Mapping):
        msg = (
            "Invalid response from BigQuery: table metadata 'schema' must be "
            f"an object, got {type(raw_schema).__name__}."
        )
        raise polars_bigquery.exceptions.BigQueryError(msg)
    else:
        raw_fields = raw_schema.get("fields")
        if raw_fields is None:
            fields = ()
        elif not isinstance(raw_fields, Sequence) or isinstance(
            raw_fields, (str, bytes)
        ):
            msg = (
                "Invalid response from BigQuery: table metadata 'schema.fields' "
                f"must be a list, got {type(raw_fields).__name__}."
            )
            raise polars_bigquery.exceptions.BigQueryError(msg)
        else:
            fields = raw_fields

    pl_schema: dict[str, DataType] = {}
    bq_types: dict[str, BQType] = {}
    seen_names: set[str] = set()
    skipped_columns: list[SkippedColumn] = []

    for field in fields:
        name = field["name"]
        # Record the casefolded name before evaluating the column type so a
        # skipped column prevents appending a colliding pseudo-column.
        seen_names.add(name.casefold())
        result = _extract_field_dtype(
            field,
            path=name,
            extension_dtype_builder=extension_dtype_builder,
        )
        if isinstance(result, _UnsupportedField):
            skipped_columns.append(
                SkippedColumn(name=name, reason=result.reason, path=result.path)
            )
            continue
        dtype, bq_type = result
        pl_schema[name] = dtype
        bq_types[name] = bq_type

    # For ingestion-time partitioned tables with at least one physical field,
    # append partition pseudo-columns. Schemaless (0-column) partitioned tables
    # are skipped here because BigQuery's CreateReadSession rejects them with
    # FAILED_PRECONDITION even when requesting only pseudo-columns.
    # BigQuery exposes _PARTITIONDATE only on DAY-partitioned tables, whereas
    # _PARTITIONTIME is exposed on all ingestion-time partitioned tables.
    # See: https://cloud.google.com/bigquery/docs/partitioned-tables#ingestion_time
    time_partitioning = table_metadata.get("timePartitioning")
    if fields and time_partitioning is not None:
        if not isinstance(time_partitioning, Mapping):
            msg = (
                "Invalid response from BigQuery: table metadata 'timePartitioning' "
                f"must be an object, got {type(time_partitioning).__name__}."
            )
            raise polars_bigquery.exceptions.BigQueryError(msg)
        if not time_partitioning.get("field"):
            raw_part_type = time_partitioning.get("type")
            is_daily = not raw_part_type or raw_part_type.casefold() == "day"
            if is_daily and "_partitiondate" not in seen_names:
                pl_schema["_PARTITIONDATE"] = Date()
                bq_types["_PARTITIONDATE"] = BQType.DATE
                seen_names.add("_partitiondate")
            if "_partitiontime" not in seen_names:
                pl_schema["_PARTITIONTIME"] = Datetime(time_unit="us", time_zone="UTC")
                bq_types["_PARTITIONTIME"] = BQType.TIMESTAMP
                seen_names.add("_partitiontime")

    return ExtractedSchema(
        polars_schema=pl.Schema(pl_schema),
        skipped_columns=tuple(skipped_columns),
        bq_types=types.MappingProxyType(bq_types),
    )
