# Schema-Aware Predicate Compiler (Minimal Type-Checking Pass)

*   **Author:** @tswast
*   **Status:** Draft
*   **Date:** 2026-12-02
*   **Related design docs:** [Row Predicate Pushdown](./polars_bigquery_scan_table_row_predicate_pushdown.md), [`Client.scan_query()`](./polars_bigquery_scan_query.md), [Linear `rewrite_boolean_when`](./polars_bigquery_boolean_when_rewriter.md), [Schema Mapping and Column Skipping](./polars_bigquery_schema_mapping_and_column_skipping.md)

--------------------------------------------------------------------------------

## Overview

`polars-bigquery-client` pushes Polars `.filter(...)` expressions down to BigQuery as Storage Read API `row_restriction` strings (for `Client.scan_table()`) and GoogleSQL pipe `|> WHERE` clauses (for `Client.scan_query()`). Both executors always re-apply the original Polars filter locally on the returned Arrow batches. Pushdown therefore only needs to obey one soundness rule: **BigQuery must accept the SQL without errors and return a superset of the rows that Polars would keep locally.** Returning extra rows is acceptable because local Polars filtering removes them; returning fewer rows loses data, and emitting invalid SQL fails a valid Polars query.

Today, the predicate compiler translates Polars expressions into GoogleSQL **without knowing the BigQuery type of any column**. This design specifies the smallest zero-dead-code, rewrite-free change that makes predicate pushdown schema-aware:

1. Extract a single authoritative BigQuery column-type map once at the scan boundary (`Client.scan_table()` and `Client.scan_query()`).
2. Add an iterative validation pass between expression parsing and boolean rewriting that checks every operator against those BigQuery types and replaces invalid, unsupported, or unsafe expressions with `Unsupported()`.

Delivery is split across two sequential PRs (**PR 1A** for type-map plumbing and unused-helper cleanup with zero SQL change; **PR 1B** for the validation pass, executor wiring, and unit tests) with no public API changes. Public release is held until the follow-up PRs listed under Non-Goals restore pushdown for narrowed filter shapes (`FLOAT64` `>`/`>=`, `NUMERIC` fractional literals) and add live end-to-end verification and user documentation.

## The Problem

Polars serializes column references as bare names (`{"Column": "x"}`) without data types attached and reuses the same JSON operators across multiple types. A schema-blind compiler cannot safely separate valid pushdown from invalid SQL or silent row loss:

1. **Valid Polars queries fail with BigQuery `400 INVALID_ARGUMENT` errors:**
   * **Integer bitwise operators:** Polars serializes integer bitwise `&`, `|`, and `~` identically to boolean `And`, `Or`, and `Not`. On an `INT64` column, the compiler emits `` (`i` AND 1) `` or `` (NOT `i`) ``, which BigQuery rejects (verified live against Storage Read API).
   * **Non-numeric `fill_null(strategy="zero"|"one")`:** The parser eagerly replaces `"Zero"` and `"One"` with integer literals `0` and `1` (`IFNULL(col, 0|1)`), which succeeds for `INT64`, `FLOAT64`, and `NUMERIC` but fails with `400 INVALID_ARGUMENT` on `BOOL`, `STRING`, `BYTES`, `DATE`, `DATETIME`, `TIME`, `TIMESTAMP`, and semi-structured/nested columns (verified live on `BOOL` and `STRING`).
   * **Semi-structured and nested ("opaque") columns:** Value comparisons, `is_in`, and string methods on `JSON`, `GEOGRAPHY`, `ARRAY`, and `STRUCT` columns produce invalid SQL (verified live: `` `j_col` = 'x' `` and `` `g_col` = 'x' `` fail on Storage Read API). In particular, when users enable **load-as-storage extension mode** (`polars.register_extension_type(..., as_storage=True)` or `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage`), Polars represents `JSON` and `GEOGRAPHY` columns as `pl.String`, so users can write string filters (`==`, `.str.contains()`) that look like plain string predicates unless BigQuery's true column type is preserved.
   * **Float checks on invalid column types, mismatched temporal types, and non-boolean roots:** Calling `.is_nan()` on a `STRING` column fails with `400 INVALID_ARGUMENT` (verified live), mixing `DATE`, `DATETIME`, `TIME`, and `TIMESTAMP` fails in BigQuery, and non-`BOOL` root expressions (such as a bare `INT64` column or `STRING` expression) produce invalid `WHERE` clauses.

2. **Valid Polars queries silently drop rows (violating the superset invariant):**
   * **`FLOAT64` `NaN` comparisons:** Polars defines a total order on floating-point values where `NaN` compares greater than every other float (including `+inf`) and `NaN == NaN` is `True`. BigQuery follows IEEE-754, where `NaN > c`, `NaN >= c`, `NaN == NaN`, and `1 < NaN` all evaluate to `FALSE`. For example, on `[1.0, 20.0, NaN, null]` in Polars 2.1.0, `pl.col("x") > 10.0` keeps `[20.0, nan]`, whereas plain BigQuery `x > 10.0` drops `nan`. Local filtering cannot recover rows BigQuery already filtered out.
   * **`NUMERIC` vs. `FLOAT64` comparisons:** Polars casts `Decimal(38, 9)` to lossy `Float64` when comparing against a float, whereas BigQuery compares `NUMERIC` and `FLOAT64` without rounding the same way. Verified live on BigQuery and Polars 2.1.0: `NUMERIC '9007199254740993' = 9007199254740992.0` evaluates to `False` in BigQuery and `True` in Polars, so pushing that filter drops matching rows.
   * **`ARRAY` null checks in `scan_query`:** Verified live on BigQuery: `SELECT 1 AS id, CAST(NULL AS ARRAY<INT64>) AS arr` materializes as an empty array `[]` when exported over Arrow (so local Polars `pl.col("arr").is_not_null()` keeps row `1`), whereas pushing `` |> WHERE (`arr` IS NOT NULL) `` evaluates against the intermediate SQL `NULL` and **drops row `1`**.

3. **Lack of visibility when filters stop pushing down:**
   * Existing debug logs in the executors report only `row_restriction_bytes=0` or `where_clauses=0`, without distinguishing "no filter supplied" from "a filter degraded to local evaluation" or recording which type rule caused the fallback. Operators investigating sudden BigQuery scan-cost increases have no diagnostic signal.

### Why a Minimal Rewrite-Free Pass First

An earlier prototype branch (`pushdown-bugs`, ~1,400 production lines) bundled schema-aware validation together with multiple SQL-lowering rewrites (AST expansion budgets, general 3-valued `FLOAT64` `NaN` comparison lowering, deferred `FillNullWithStrategy` lowering across 10 types, three new SQL literal emitters, and `INT64` `IS_NAN` constant lowering). Bundling everything makes review error-prone and mixes unrelated risks. Additionally, live BigQuery testing disproved the assumption that `INT64` `IS_NAN`/`IS_INF` fails in BigQuery — both Storage Read API and `jobs.query` accept `IS_NAN(int_col)` and `IS_INF(int_col)` natively via implicit `INT64 -> FLOAT64` coercion, matching Polars 2.1.0 (`[False, None]`).

Introducing a pure, rewrite-free validation pass first eliminates every known `400 INVALID_ARGUMENT` and silent row-drop failure with zero new SQL literal types, zero dead code, and a clear foundation for incremental follow-up PRs.

## Goals

*   **Zero compiler-induced `400 INVALID_ARGUMENT` errors** on supported scans (`scan_table` and `scan_query`) for integer bitwise `&`/`|`/`~`, non-numeric `fill_null(strategy="zero"|"one")`, semi-structured/nested columns (`JSON`, `GEOGRAPHY`, `ARRAY`, `STRUCT`), mismatched temporal comparisons, cross-type `is_in`, non-numeric float predicates, and non-`BOOL` filter roots.
*   **Preserve the superset invariant (zero silent row loss)** relative to Polars 2.1.0 local filtering, including `FLOAT64` `NaN` comparisons, `NUMERIC` vs. `FLOAT64` comparisons, and `ARRAY` null checks in `scan_query`, as well as preserving `is_exact=False` so `scan_query` never pushes `LIMIT`/`OFFSET` past a degraded filter.
*   **Single authoritative source of BigQuery column types (`bq_types`):** Compute authoritative column types once at the scan boundary (with zero extra BigQuery RPCs), preserving `JSON` and `GEOGRAPHY` even when Polars loads them as `pl.String` under load-as-storage extension mode, and removing pre-existing unused helpers in `core/types.py`.
*   **No regressions for already-exact pushdown:** Keep ingestion-time partition pruning (`_PARTITIONDATE`, `_PARTITIONTIME`), partial pushdown in `And` / De Morgan `Not(Or(...))` / boolean `when().then().otherwise()`, `IS NULL`/`IS NOT NULL` on `JSON`/`GEOGRAPHY`/`STRUCT`, `is_nan`/`is_inf`/`is_finite` on both `FLOAT64` and `INT64`, numeric `fill_null(strategy="zero"|"one")`, `NUMERIC` `is_in` with integer lists, `(BOOL, NULL)` in `And`/`Or`, and plain-SQL `FLOAT64` `==`/`!=`/`<`/`<=` comparisons against non-`NaN`, non-null numeric literals.
*   **No duplicated size guards or public API breaks:** Keep `Client.scan_table()` and `Client.scan_query()` signatures unchanged, and keep the existing 1 MB `row_restriction` UTF-8 byte cap exclusively in `ReadApiExecutor` (and `max_sql_bytes` in `QueryExecutor`).
*   **Zero-recursion iterative execution and PII-safe diagnostics:** Match the compiler's iterative BFS traversal (handling trees deeper than Python's recursion limit) and emit metadata-only `DEBUG` logs (operator name, `BQType` names, reason code — never literal values or raw SQL) when validation degrades a node.
*   **Document the explicit-`schema=` load-as-storage boundary:** Update `Client.scan_table()` and `Client.scan_query()` docstrings in PR 1B to warn users passing an explicit `schema={"col": pl.String()}` under load-as-storage mode that BigQuery cannot distinguish scalar `JSON`/`GEOGRAPHY` from `STRING` without a metadata call.
*   **Two-PR reviewable delivery with targeted unit tests:** Split authoritative type plumbing (PR 1A, zero SQL change) from type validation and executor wiring (PR 1B), backed by unit tests comparing generated SQL against the expected pushdown subset.

## Non-Goals

These items are explicitly excluded from PR 1A and PR 1B. The first three are **release-gating follow-up PRs** (public release waits until they merge):

*   **Follow-up #1 — `FLOAT64` `NaN` comparison lowering:** Rewriting `FLOAT64` `>`/`>=` literal comparisons (e.g., `(x > c OR IS_NAN(x))`), `NaN` literal comparisons, and two-sided / nullable `FLOAT64` comparisons with AST duplication budgeting.
*   **Follow-up #2 — `DecimalLiteral` & non-numeric `FillNullWithStrategy` lowering:** Adding `DecimalLiteral` (required to restore fractional literal pushdown on `NUMERIC` columns), `BytesLiteral`, `TimeLiteral`, and deferred `FillNullWithStrategy` lowering scoped to canonical BigQuery types (microsecond `DATETIME`/`TIMESTAMP` and `NUMERIC(38, 9)`).
*   **Follow-up #3 — Live BigQuery system tests & full pushdown documentation:** Automated end-to-end integration tests against Storage Read API and `jobs.query`, plus updating `docs/source/api/predicate-pushdown.md` with the complete type-aware pushdown matrix.

Permanently out of scope:

*   **Null-safe `INT64` `is_nan`/`is_inf`/`is_finite` constant lowering:** Live testing verified BigQuery accepts `IS_NAN(INT64)` and `IS_INF(INT64)` natively with exact Polars 2.1.0 parity; no rewrite is needed.
*   **Exposing a public `bq_types=` parameter on `Client.scan_table()` or `Client.scan_query()`**, silently mutating user-supplied `dtypes.JSON`/`GEOGRAPHY`, or disabling `STRING` pushdown process-wide under load-as-storage mode.
*   **Duplicating the 1 MB `row_restriction` byte-length cap** inside `predicate_to_row_restriction()`.
*   **Pushdown of nested element/field operations** (`.list.*`, `.struct.*`, `IN UNNEST(arr_col)`) or aggregates/ordering.

## Open Questions

None. All semantic and API questions raised during ideation were resolved via six parallel review lenses, offline Polars 2.1.0 checks, and live BigQuery probes (`bigframes-dev`). See the empirical verification table in the Technical Plan section below.

## Critical User Journeys (CUJs)

### CUJ 1: Filtering with integer bitwise operators or non-numeric `fill_null(strategy="zero"|"one")`

*   **Given**: A BigQuery table or query scanned via `client.scan_table()` or `client.scan_query(..., maintain_order=False)` containing `INT64`, `BOOL`, and `STRING` columns.
*   **When**: The user runs `.filter((pl.col("flags") & 1) == 1)` or `.filter(pl.col("label").fill_null(strategy="zero") == "")`.
*   **Then**: The invalid sub-expression degrades to `Unsupported()` instead of emitting `` (`flags` AND 1) `` or `` IFNULL(`label`, 0) ``. BigQuery executes without a `400 INVALID_ARGUMENT` error, returns a valid superset of rows, and Polars evaluates the exact filter locally.

### CUJ 2: Filtering on `FLOAT64` columns with `NaN` values or `NUMERIC` columns with floats

*   **Given**: A BigQuery table containing a `FLOAT64` column `price` with `[1.0, 20.0, NaN, NULL]` and a `NUMERIC` column `amount` with `[9007199254740993.000000000]`.
*   **When**: The user evaluates:
    1. `.filter(pl.col("price") < 10.0)` or `.filter(pl.col("price") == 10.0)` or `.filter(pl.col("price") != 10.0)`
    2. `.filter(pl.col("price") > 10.0)` or `.filter(pl.col("price") > pl.col("other_price"))`
    3. `.filter(pl.col("amount") == float(2**53))`
*   **Then**: Case (1) pushes down plain SQL unchanged (`is_exact=True`) and matches Polars exactly. Cases (2) and (3) degrade to local Polars evaluation (`is_exact=False`, withholding any downstream `LIMIT` pushdown in `scan_query`), so neither `NaN` rows nor `9007199254740993` are silently dropped.

### CUJ 3: Filtering on `JSON`, `GEOGRAPHY`, `STRUCT`, and `ARRAY` columns (including load-as-storage mode)

*   **Given**: A user scans a BigQuery table or query with `schema=None` (metadata or dry-run discovery), optionally with `polars.register_extension_type("google:sqlType:json", as_storage=True)` so `payload` loads as `pl.String`.
*   **When**: The user filters with `pl.col("payload").str.contains("foo")`, `pl.col("payload").is_not_null()`, `pl.col("geo").is_null()`, `pl.col("meta_struct").is_not_null()`, or `pl.col("tags_arr").is_not_null()`.
*   **Then**: `payload.str.contains("foo")` degrades to local evaluation because authoritative metadata recorded `payload` as `BQType.JSON` (no `400` error). Null checks on `payload`, `geo`, and `meta_struct` push down as `IS NULL`/`IS NOT NULL`. `tags_arr.is_not_null()` degrades to local evaluation so `CAST(NULL AS ARRAY<T>)` rows in `scan_query` (materialized as `[]` in Arrow) are never dropped.

### CUJ 4: Partial pushdown and ingestion-time partition pruning

*   **Given**: An ingestion-time daily-partitioned table scanned via `client.scan_table()` with `_PARTITIONDATE` (`DATE`) and a `JSON` column `payload`.
*   **When**: The user runs `.filter((pl.col("_PARTITIONDATE") == date(2026, 1, 1)) & (pl.col("payload") == "{}"))`.
*   **Then**: The `JSON` equality degrades to `Unsupported()`, while `_PARTITIONDATE` (present in authoritative `bq_types` as `BQType.DATE`) still pushes down as `` (`_PARTITIONDATE` = DATE '2026-01-01') `` with `is_exact=False`, preserving partition pruning and exact local evaluation.

### CUJ 5: Explicit `schema=` under load-as-storage extension mode

*   **Given**: A user calls `client.scan_table(..., schema={"payload": pl.String()})` with `as_storage=True` to skip the `tables.get` metadata call on a table whose `payload` column is actually BigQuery `JSON`.
*   **When**: The user consults the `scan_table` / `scan_query` docstring.
*   **Then**: The docstring explicitly warns that passing `pl.String()` for scalar `JSON`/`GEOGRAPHY` skips authoritative metadata and treats the column as `STRING` during filter pushdown, directing the user to omit `schema=`, use default/registered extension dtypes, or cast to `STRING` in SQL for `scan_query`.

### CUJ 6: Diagnosing unexpected pushdown fallback

*   **Given**: An operator notices increased BigQuery bytes scanned after adding a new filter and enables `DEBUG` logging on `polars_bigquery`.
*   **When**: The scan compiles and executes the filter.
*   **Then**: A metadata-only `DEBUG` log identifies the degraded IR operator, resolved BigQuery types, and reason code (for example, `type_mismatch`, `opaque_type`, `float64_comparison`, `unknown_column`, or `non_bool_root`) without logging any SQL text, column values, or literal arguments.

## Technical Plan (Architecture)

The design adds two small, composable layers without altering public `Client` signatures:

1. **Authoritative `bq_types` provenance (PR 1A):** Compute a single frozen `Mapping[str, BQType]` once at the scan boundary (`core/schema.py` for server-discovered schemas, `core/types.py` for explicit user schemas), attach it to `TableScan` and `QueryScan` in `core/plan.py`, and remove pre-existing unused helpers in `core/types.py`.
2. **Rewrite-free iterative validation pass (PR 1B):** Insert `validate_ir_types(root, *, bq_types)` in a new single module `core/compiler/datatypes.py` between `json_to_ir` and `rewrite_ir`, require keyword-only `bq_types` on internal compiler entrypoints, and wire `source.bq_types` from `ReadApiExecutor` and `QueryExecutor`.

### End-to-End Pipeline

```mermaid
flowchart LR
    PolarsExpr["Polars pl.Expr"] --> Serialize["meta.serialize (JSON)"]
    Serialize --> Parse["Stage 1: json_to_ir (parser/)"]
    BQTypes["Authoritative bq_types: Mapping[str, BQType]"] --> TypeCheck
    Parse --> TypeCheck["Stage 2 (NEW): validate_ir_types (datatypes.py)"]
    TypeCheck --> Rewrite["Stage 3: rewrite_ir (rewriter/)"]
    Rewrite --> SQL["Stage 4: compile_ir_conjuncts_to_sql (sql/)"]
    SQL --> Exec["Stage 5: Executors (read_api.py / query.py) + 1 MB length guard"]
    Exec --> Local["Local Polars residual filter (always re-applied)"]
```

| Stage | Module | Traversal | Input -> Output | Failure / Guardrail Invariant |
| :--- | :--- | :--- | :--- | :--- |
| 1. Parse | `core/compiler/parser/` | Iterative BFS | Polars JSON `dict` -> `ir.Expr` | Caps input at `MAX_AST_NODES = 10_000`; range-checks `INT64` literals `[-(2^63), 2^63 - 1]`, dates, timestamps, and `ListLiteral` bounds. Unknown ops become `Unsupported()`. |
| 2. Validate (new) | `core/compiler/datatypes.py` | Iterative reverse-BFS via `flatten_expr_bfs` | `(ir.Expr, bq_types)` -> `ir.Expr` | Never synthesizes new operators or rewrites SQL. Replaces invalid/unsafe nodes with bare `Unsupported()` (`operands=()`). Enforces `BQType.BOOL` at the root. |
| 3. Rewrite | `core/compiler/rewriter/` | Iterative BFS (`rewrite_tree` / 3-pass BFS) | `ir.Expr` -> `ir.Expr` | Runs `rewrite_boolean_when`, `rewrite_boolean_literals`, `rewrite_when`, and `rewrite_de_morgan`. Preserves partial pushdown on `Unsupported()` children left intact by Stage 2. |
| 4. Emit SQL | `core/compiler/sql/` | Iterative reverse-BFS + explicit `And` stack | `ir.Expr` -> `(tuple[str, ...], is_exact)` | Retains bare `NullLiteral` skip (`is_exact=False`) after `rewrite_boolean_literals`, rejects inexact children inside non-monotone operators (`Not`, comparisons, `Ternary`, `When`, `IsIn`). |
| 5. Execute | `core/executors/read_api.py`, `core/executors/query.py` | `O(K log K)` max-heap pruning | `PlanNode` -> Arrow stream -> local Polars residual plan | Sole owner of the 1 MB UTF-8 byte ceiling (`MAX_ROW_RESTRICTION_BYTES` / `MAX_UNRESOLVED_SQL_BYTES`). `QueryExecutor` sets `partial_filter_barrier = True` whenever `is_exact=False` to block post-filter `LIMIT`/`OFFSET` pushdown. |

### Authoritative `bq_types` Provenance (PR 1A)

```mermaid
flowchart TD
    subgraph Discovery["Server Metadata Discovery (schema=None)"]
        TGet["tables.get REST JSON (scan_table)"] --> ESM["extract_schema_metadata() - (DataType, BQType) + _PARTITIONDATE/_PARTITIONTIME"]
        DryRun["jobs.query dry-run fields (scan_query)"] --> ESF["extract_schema_from_fields() - (DataType, BQType)"]
    end

    subgraph Explicit["Explicit User Schema (schema={...})"]
        UserSchema["User pl.Schema / Mapping"] --> Norm["_normalize_schema()"]
        Norm --> Helper["polars_schema_to_bq_types() (core/types.py)"]
    end

    ESM --> TS["TableScan(table_ref, schema, bq_types)"]
    ESF --> QS["QueryScan(raw_query, columns, ..., bq_types)"]
    Helper --> TS
    Helper --> QS
    TS --> RAE["ReadApiExecutor"]
    QS --> QE["QueryExecutor"]
    RAE --> Comp["compiler.compile_predicate(expr, bq_types=source.bq_types)"]
    QE --> Comp
```

| Scan Path | Schema Source | Extra RPCs | `JSON` / `GEOGRAPHY` under load-as-storage mode | Unmapped / Skipped Columns |
| :--- | :--- | :--- | :--- | :--- |
| `scan_table(schema=None)` | `tables.get` REST metadata via `extract_schema_metadata()` | 0 | Authoritative `BQType.JSON` / `BQType.GEOGRAPHY` preserved even when Polars dtype is `pl.String`. `mode="REPEATED"` yields `BQType.ARRAY`. | `_UnsupportedField` columns are omitted from both `polars_schema` and `bq_types` (matching existing warning/skip behavior). |
| `scan_query(schema=None)` | `jobs.query` dry-run `bigquerySchema.fields` via `extract_schema_from_fields()` | 0 | Authoritative `BQType.JSON` / `BQType.GEOGRAPHY` preserved even when Polars dtype is `pl.String`. `mode="REPEATED"` yields `BQType.ARRAY`. | Raises `UnsupportedTypeError` (existing strict behavior; no skipping). |
| `scan_table(schema=...)` | Explicit user `schema` via `polars_schema_to_bq_types()` | 0 | Default / registered extensions (`polars_bigquery.dtypes.JSON`/`GEOGRAPHY`) map to `BQType.JSON`/`BQType.GEOGRAPHY`. Scalar `pl.String()` maps to `BQType.STRING` (documented trust boundary below). `pl.List(pl.String())` maps to `BQType.ARRAY`. | Columns where `polars_dtype_to_bq_type(dtype)` returns `None` (e.g., `pl.Categorical`, `pl.Duration`, `pl.Decimal(38, 2)`, unknown extensions) are omitted from `bq_types` and fail closed to `Unsupported()`. |
| `scan_query(schema=...)` | Explicit user `schema` via `polars_schema_to_bq_types()` | 0 | Same as `scan_table(schema=...)`. | Same as `scan_table(schema=...)`. |

#### Single-Pass Extraction in `core/schema.py`

To avoid drifting lookup tables between Polars `DataType` and BigQuery `BQType`:

*   Pair `BQType` directly with each entry in `_SCALAR_TYPE_MAP` (`tuple[BQType, Callable[[], DataType]]`) and add `bq_type: BQType` to `_ExtensionTypeSpec`.
*   Update `_extract_field_dtype` (or add a paired internal helper `_extract_field_type`) to return `tuple[DataType, BQType] | _UnsupportedField` in a single pass.
    *   Check `mode == "repeated"` **first** so `ARRAY<JSON>`, `ARRAY<GEOGRAPHY>`, and repeated scalars/structs return `BQType.ARRAY` (never `BQType.JSON`/`BQType.GEOGRAPHY`).
    *   `"timestamp"` returns `(Datetime("us", "UTC"), BQType.TIMESTAMP)`.
    *   `"record"` / `"struct"` returns `(Struct(...), BQType.STRUCT)`.
*   Extend `ExtractedSchema` with `bq_types: Mapping[str, BQType]` (frozen with `types.MappingProxyType`).
*   In `extract_schema_metadata`: when appending ingestion-time partition pseudo-columns under the existing `seen_names` collision guard (which prevents shadowing physical or skipped columns), insert `"_PARTITIONDATE": BQType.DATE` and `"_PARTITIONTIME": BQType.TIMESTAMP` into `bq_types` in lockstep with `pl_schema`.
*   Add `extract_schema_from_fields(fields, *, extension_dtype_builder=build_extension_dtype) -> ExtractedSchema` (with `skipped_columns=()`) for `scan_query`, and keep `extract_polars_schema_from_fields(...) -> pl.Schema` intact as a thin wrapper returning `.polars_schema` for compatibility with existing tests.

#### Explicit-Schema Conversion & Dead-Helper Cleanup in `core/types.py`

*   Add `polars_schema_to_bq_types(schema: pl.Schema) -> dict[str, BQType]`, calling `polars_dtype_to_bq_type(dtype)` for each `(name, dtype)` and omitting keys whose result is `None`.
*   Keep `polars_dtype_to_bq_type` as the single source of truth for Polars-to-BigQuery mapping (BigQuery only exports signed `INT64`, and integer literals are already bounds-checked against `[-(2^63), 2^63 - 1]` in `parser/numeric.py` and `parser/list_.py`).
*   Remove pre-existing zero-caller helpers to avoid dead code and lock `Mapping[str, BQType]` as the permanent compiler contract:
    *   `polars_datetime_time_unit`
    *   `polars_decimal_supports_one`
    *   The unused keyword-only `bq_type: BQType | None = None` parameter on `column_width_rank` (`pl.String`, `JSON`, and `GEOGRAPHY` all share width rank 5, `pl.List(pl.String)` and `ARRAY` share width rank 6, and `test_read_api_executor.py` asserts `column_width_rank(pl.Boolean())` without keyword args).
*   *(Note: `TimestampUnit.NANOSECONDS` in `ir/temporal.py`, `parser/temporal.py`, and `sql/temporal.py` remains actively used for exact-microsecond nanosecond timestamp literals and is left untouched; only comments pointing to removed helpers are reviewed.)*

#### Explicit `schema=` + Load-as-Storage Extension Mode Trust Boundary

Polars `pl.Schema` (`OrderedDict[str, DataType]`) has no per-column custom metadata dictionary. In load-as-storage mode (`as_storage=True` or `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage`), Arrow streams yield `pl.String` for scalar `JSON` and `GEOGRAPHY` columns, so passing `polars_bigquery.dtypes.JSON` mismatches the returned Arrow batches. If a user passes an explicit `schema={"payload": pl.String()}` to skip server metadata RPCs, the client cannot tell `payload` apart from a native `STRING` column (`polars_dtype_to_bq_type(pl.String()) == BQType.STRING`), and string/comparison filters on `payload` will push down and fail in BigQuery with `400 INVALID_ARGUMENT`. `scan_table` and `scan_query` docstrings will document this boundary alongside existing load-as-storage guidance, advising callers who filter on scalar `JSON`/`GEOGRAPHY` columns under load-as-storage mode to omit `schema=`, use default or registered extension dtypes, or cast to `STRING` in SQL for `scan_query`. (`ARRAY<JSON>` and `ARRAY<GEOGRAPHY>` remain protected because `pl.List(pl.String())` maps to `BQType.ARRAY`.)

### PlanNode, Compiler, and Executor Contracts

#### `core/plan.py` (`TableScan` and `QueryScan`)

Add a shared module-private helper `_EMPTY_BQ_TYPES: Mapping[str, BQType] = types.MappingProxyType({})` and `_freeze_and_validate_bq_types(bq_types: object, valid_columns: set[str], owner: str) -> Mapping[str, BQType]`:

*   Rejects non-`Mapping` values with `TypeError`.
*   Validates every key is a `str` present in `valid_columns` (raises `ValueError` for unknown column keys; **strict subsets are allowed** so unmapped explicit-schema Polars dtypes are omitted and fail closed).
*   Validates every value satisfies `isinstance(v, BQType)` (raises `TypeError` otherwise).
*   Returns `_EMPTY_BQ_TYPES` when empty, or `types.MappingProxyType(dict(bq_types))` to isolate the frozen plan node from external caller mutation.

Field contracts:

*   **`TableScan`:** Retains `schema: pl.Schema` (required by `_select_zero_column_fallback` in `read_api.py` for nested `pl.Struct` leaf paths). Adds `bq_types: Mapping[str, BQType] | None = None`. In `__post_init__`, if `self.bq_types is None`, derives and freezes `_freeze_and_validate_bq_types(polars_schema_to_bq_types(copied_schema), set(copied_schema), "TableScan")`; otherwise validates and freezes the caller-supplied `bq_types`. Thus `TableScan.bq_types` is always a frozen `Mapping[str, BQType]` after initialization, keeping existing `TableScan(table_ref, schema)` direct constructors working while `scan_table(schema=None)` passes authoritative REST `extracted.bq_types`.
*   **`QueryScan`:** Adds `bq_types: Mapping[str, BQType] = dataclasses.field(default_factory=lambda: _EMPTY_BQ_TYPES)`. Does **not** add `schema: pl.Schema` (unused by `QueryExecutor`). Validates and freezes `bq_types` in `__post_init__` against `set(self.columns)`. Implements custom `__hash__(self) -> int` hashing all dataclass fields with `frozenset(self.bq_types.items())` in place of `self.bq_types` — order-insensitive, consistent with `Mapping.__eq__`, and preserving `isinstance(hash(scan), int)` asserted by `test_plan.py`.
    *   Because `QueryScan.bq_types` defaults to an empty mapping rather than `None`, `compile_query_plan` calls `compiler.compile_predicate(op.predicate, bq_types=source.bq_types)` unconditionally with **no special executor bypass branch**: any predicate referencing a column degrades to `Unsupported()` (`is_exact=False`, activating `partial_filter_barrier` before downstream `Slice`), literal-only filters like `pl.lit(True)` keep `is_exact=True`, and UDF serialization-fallback tests continue exercising `compile_predicate`.

#### Internal Compiler Signatures (`core/compiler/__init__.py` & `core/compiler/datatypes.py`)

All compiler entrypoints accept **only** required keyword-only `bq_types: Mapping[str, BQType]` (never `pl.Schema`, never optional):

```text
validate_ir_types(root: Expr, *, bq_types: Mapping[str, BQType]) -> Expr
_json_expr_to_compiled_predicate(expr_json: dict[str, Any], *, bq_types: Mapping[str, BQType]) -> CompiledPredicate
compile_predicate(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> CompiledPredicate
predicate_to_row_restriction(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> str
```

*(Note: `predicate_to_row_restriction` currently has zero production callers and is retained solely as a thin test helper delegating to `compile_predicate(predicate, bq_types=bq_types).sql`, without duplicating `MAX_ROW_RESTRICTION_BYTES`.)*

Pipeline inside `_json_expr_to_compiled_predicate`:

1. `ir_tree = json_to_ir(expr_json)`
2. `ir_tree = validate_ir_types(ir_tree, bq_types=bq_types)`
3. `ir_tree = rewrite_ir(ir_tree)`
4. `conjuncts, is_exact = sql.compile_ir_conjuncts_to_sql(ir_tree)`
5. Return `CompiledPredicate(conjuncts=conjuncts, is_exact=is_exact)`

In `compile_predicate`, validate `isinstance(bq_types, Mapping)` up front (or let direct callers fail fast with `TypeError`) outside the `(RecursionError, json.JSONDecodeError, pl.exceptions.PolarsError)` fallback handler, and keep fallback logging free of `exc_info=True` so exception tracebacks cannot leak user literal values.

#### Executor Wiring (`core/executors/read_api.py` & `core/executors/query.py`)

*   `compile_read_api_plan`: change `compiler.compile_predicate(op.predicate)` to `compiler.compile_predicate(op.predicate, bq_types=source.bq_types)`. Track whether every compiled filter had `is_exact=True` on `CompiledReadApiPlan` (or internal execution summary) for the existing `DEBUG` log line.
*   `compile_query_plan`: change `compiler.compile_predicate(op.predicate)` to `compiler.compile_predicate(op.predicate, bq_types=source.bq_types)`. Existing `partial_filter_barrier` automatically withholds post-filter `LIMIT`/`OFFSET` whenever `compiled_pred.is_exact` is `False`.

### Validation Pass Design (`core/compiler/datatypes.py`)

#### Empirical BigQuery & Polars 2.1.0 Verification Basis

All rules below were verified against Polars 2.1.0 and live BigQuery probes (`bigframes-dev`) on both Storage Read API `row_restriction` and `jobs.query` pipe `|> WHERE`:

| Check | Live BigQuery Result | Polars 2.1.0 Result | Rule |
| :--- | :--- | :--- | :--- |
| `SELECT 1, CAST(NULL AS ARRAY<INT64>) AS arr` + `|> WHERE (arr IS NOT NULL)` | Arrow exports `[]`; `|> WHERE arr IS NOT NULL` drops row `1` | Local `arr.is_not_null()` keeps row `1` (`[]`) | Block `BQType.ARRAY` on **all** operators, including `IsNull`/`IsNotNull`. |
| `JSON`, `GEOGRAPHY`, `STRUCT` with `IS NULL` / `IS NOT NULL` | Succeeded on both Storage Read API and `jobs.query`; separates SQL `NULL` from JSON `'null'` and `STRUCT(NULL, NULL)` | Matches | Allow `IsNull`/`IsNotNull` on `JSON`, `GEOGRAPHY`, `STRUCT`; block all other operators (`j_col = 'x'` and `g_col = 'x'` verified `400 INVALID_ARGUMENT`). |
| `IS_NAN(int_col)` and `IS_INF(int_col)` | Succeeded on both Storage Read API and `jobs.query` via `INT64 -> FLOAT64` coercion (`NULL -> NULL`) | `Int64.is_nan()`/`is_infinite()` -> `[False, None]`; `is_not_nan()`/`is_finite()` -> `[True, None]` | Allow `{FLOAT64, INT64}` natively on `IsNan`/`IsNotNan`/`IsInfinite`/`IsFinite`. Reject `STRING`/`BOOL`/`NUMERIC`/others (`IS_NAN(s_col)` returns `400`; Polars raises `InvalidOperationError` on `Decimal`/`String`). |
| `INT64` vs. `FLOAT64` at $2^{53}$ (`9007199254740993 = 9007199254740992.0`) | `True` on both Storage Read API and `jobs.query` (`>` is `False`) | `True` (`>` is `False`) | Unify `INT64 + FLOAT64 -> FLOAT64` for comparisons; emit plain SQL unchanged when neither side can be `NaN`. |
| `NUMERIC` vs. `FLOAT64` at $2^{53}$ (`NUMERIC '9007199254740993' = 9007199254740992.0`) | `False` in BigQuery | `True` in Polars (lossy `Decimal -> Float64`) | Reject `NUMERIC + FLOAT64`. |
| `FLOAT64` vs. non-`NaN` non-null literal `c` | `NaN == c`: `False`; `NaN != c`: `True`; `NaN < c`: `False`; `NaN > c`: `False`; `1 < NaN`: `False` | `NaN == c`: `False`; `NaN != c`: `True`; `NaN < c`: `False`; `NaN <= c`: `False`; `NaN > c`: `True`; `NaN >= c`: `True`; `1 < NaN`: `True` | Plain SQL for `x == c`, `x != c`, `x < c`, `x <= c` (and flipped `c == x`, `c != x`, `c > x`, `c >= x`) where `c` is non-`NaN` `FloatLiteral` or `IntLiteral`. Degrade `x > c`, `x >= c`, `c < x`, `c <= x`, `NaN` literals, and all non-literal `FLOAT64` comparisons. |
| `IFNULL(col, 0) = 0` on Storage Read API | `NUMERIC` and `FLOAT64` succeed; `BOOL` and `STRING` fail with `400` | Matches numeric; non-numeric fails in BQ | `FillNull` validation allows `INT64`, `FLOAT64`, `NUMERIC` and degrades all non-numeric types. *(Boundary note: explicit user `Decimal(p, s)` with `p == s` cannot represent `1` and already fails locally in Polars with `ComputeError`.)* |
| `IsIn` across numeric types | `n_col IN (1, 2)` succeeds on Storage Read API; `NaN IN (1.0, 2.0)` is `False` | `Decimal.is_in([1, 2])` succeeds; `Float64.is_in([1, 2])`, `Int64.is_in([1.0, 2.0])`, and `Decimal.is_in([1.0])` raise `InvalidOperationError` | Exact scalar `lhs_type == elem_type` (non-opaque) **plus** `NUMERIC` LHS with `INT64` list elements. Reject `INT64`/`FLOAT64` mixes and opaque LHS. |
| `(BOOL & NullLiteral)` / `(BOOL \| NullLiteral)` | `TRUE AND NULL`=`NULL`, `FALSE AND NULL`=`FALSE` | `[True, False, None] & None` -> `[None, False, None]`; `.is_null()` -> `[True, False, True]` | Allow `(BOOL, _NullType)` and `(_NullType, BOOL)` in `And`/`Or`; reject `(_NullType, _NullType)` and concrete non-`BOOL`. |

#### Three Node Type Tags and `_TypedSlot`

Mirroring `_RewriteSlot` in `rewriter/boolean.py`, `validate_ir_types` assigns each node index an immutable slot:

```text
_SpecialTag = enum.Enum("_SpecialTag", ("NULL", "UNSUPPORTED"))
_TypeTag = BQType | _SpecialTag

@dataclass(frozen=True, slots=True)
class _TypedSlot:
    expr: Expr                  # Validated node (rebuilt with validated children) or bare Unsupported()
    tag: _TypeTag               # One of the 3 tag categories: BQType, NULL, or UNSUPPORTED
    has_unsupported: bool       # True if `expr` is Unsupported() or retains an Unsupported() descendant
    can_be_nan: bool = False    # True if `tag` is BQType.FLOAT64 and value may evaluate to NaN
```

The **3 tag categories** are:

1. **Concrete `BQType`** (any of the 14 enum values in `core/types.py`): regular BigQuery values. Inline `ListLiteral` nodes are tagged `BQType.ARRAY` so every non-`IsIn` operator treats them as a concrete opaque type and rejects them.
2. **`_SpecialTag.NULL`** (`NullType`): untyped `NullLiteral` (or a `Ternary`/`When` whose output branches are all `NULL`), allowing adaptation to a sibling branch's concrete type.
3. **`_SpecialTag.UNSUPPORTED`** (`UnsupportedType`): a subtree already replaced with bare `Unsupported()` (`operands=()`), distinct from a concrete wrong `BQType` so partial pushdown survives inside `And`, `Or`, and boolean `Ternary`.

Degradation helper `_degrade(node: Expr, reason: str, *tags: _TypeTag)` always returns the singleton `_UNSUPPORTED_SLOT = _TypedSlot(expr=Unsupported(), tag=_SpecialTag.UNSUPPORTED, has_unsupported=True, can_be_nan=False)` (pruning dead subtrees so downstream `rewrite_boolean_when` pays zero budget weight for them) and emits a gated `DEBUG` log (see Observability below).

#### Cross-Type Unification (`_unify_types`)

`_unify_types(left: BQType, right: BQType) -> BQType | None` (symmetric; rejects all `OPAQUE_BQ_TYPES` even when `left is right` so `ARRAY + ARRAY` and `STRUCT + STRUCT` never unify):

*   If `left in OPAQUE_BQ_TYPES` or `right in OPAQUE_BQ_TYPES` -> `None`.
*   If `left is right` -> `left`.
*   `{INT64, FLOAT64}` -> `FLOAT64`.
*   `{INT64, NUMERIC}` -> `NUMERIC`.
*   All other pairs (including `{NUMERIC, FLOAT64}`, all cross-temporal mixes across `DATE`/`DATETIME`/`TIME`/`TIMESTAMP`, `BOOL`+`INT64`, `STRING`+`BYTES`) -> `None`.

`_unify_many(types: Sequence[BQType]) -> BQType | None` folds `_unify_types` left-to-right; note `{INT64, FLOAT64, NUMERIC}` returns `None` because `(INT64 + FLOAT64) -> FLOAT64`, then `FLOAT64 + NUMERIC -> None` (order-independent).

#### Complete Validation Matrix (All 35 Concrete `ir.Expr` Subclasses)

Dispatched via `@functools.singledispatch` on `node` with a fail-closed default handler returning `_degrade(node, "unhandled_node")`. When keeping a parent node whose child `expr` references changed (e.g., an invalid child replaced by bare `Unsupported()`), rebuild the node with the existing `replace_children(node, child_exprs)` helper from `core/compiler/rewriter/base.py`.

| Category | Concrete IR Subclasses (35 total) | Validation Rule | Resulting `_TypedSlot` |
| :--- | :--- | :--- | :--- |
| **Unsupported** (1) | `Unsupported` | Normalize to bare `Unsupported()` (dropping any nested `operands`). | `_UNSUPPORTED_SLOT` |
| **Column** (1) | `Column` | Exact case-sensitive lookup `bq_type = bq_types.get(node.name)`. If missing (`None`), degrade (`unknown_column`). | `tag=bq_type, has_unsupported=False, can_be_nan=(bq_type is BQType.FLOAT64)` |
| **Null literal** (1) | `NullLiteral` | Always valid leaf; consumers enforce where `NULL` is permitted. | `tag=NULL, has_unsupported=False, can_be_nan=False` |
| **Scalar literals** (6) | `BoolLiteral`, `IntLiteral`, `FloatLiteral`, `StringLiteral`, `DateLiteral`, `TimestampLiteral` | Map to `BOOL`, `INT64`, `FLOAT64`, `STRING`, `DATE`; `TimestampLiteral` maps to `DATETIME` when `node.tz is None`, else `TIMESTAMP` (matching `sql/temporal.py`). | `tag=bq_type, has_unsupported=False, can_be_nan=(isinstance(node, FloatLiteral) and math.isnan(node.value))` |
| **List literal** (1) | `ListLiteral` | Tag as `BQType.ARRAY` so all non-`IsIn` operators reject it as concrete opaque. Element validation happens inside `IsIn` (and rejects empty/null/`NaN`/heterogeneous lists). | `tag=BQType.ARRAY, has_unsupported=False, can_be_nan=False` |
| **Logical binary** (2) | `And`, `Or` | If either child has a concrete `BQType` other than `BQType.BOOL` -> degrade (`type_mismatch`, blocking integer `&`/`\|` and `True \| int_col` literal folding). Require at least one child is `BQType.BOOL` (degrading `(UNSUPPORTED, UNSUPPORTED)`, `(NULL, NULL)`, and `(UNSUPPORTED, NULL)` since neither side carries a pushable boolean). Remaining pairs `(BOOL, BOOL)`, `(BOOL, UNSUPPORTED)`, and `(BOOL, NULL)` stay intact so sibling conjuncts and De Morgan `Not(Or(...))` keep pushing down. | Rebuilt `And`/`Or`, `tag=BQType.BOOL, has_unsupported=(l.has_unsupported or r.has_unsupported)` |
| **Logical unary** (1) | `Not` | Require `child.tag is BQType.BOOL` (allows `Or(BOOL, Unsupported)` so `rewrite_de_morgan` splits `Not(Or(...))`; `sql/base.py` still drops `Not(And(..., Unsupported))`). Reject concrete non-`BOOL` (blocks integer `~`), `NULL`, and bare `UNSUPPORTED`. | Rebuilt `Not`, `tag=BQType.BOOL, has_unsupported=child.has_unsupported` |
| **Null checks** (2) | `IsNull`, `IsNotNull` | Require `isinstance(child.tag, BQType)`, `not child.has_unsupported`, and `child.tag is not BQType.ARRAY` (permits all 10 scalar types plus `JSON`, `GEOGRAPHY`, and `STRUCT`; rejects `ARRAY`, `ListLiteral`, `NULL`, and `UNSUPPORTED`). | Rebuilt node, `tag=BQType.BOOL, has_unsupported=False` |
| **Coalesce / FillNull** (2) | `Coalesce`, `FillNull` | Require non-empty operands (`len(children) >= 1` for `Coalesce`, guarding empty `Coalesce()`). Every child must have `isinstance(c.tag, BQType)` and `not c.has_unsupported` (rejects `NULL` and `UNSUPPORTED`, matching `sql/base.py`). Unify all child tags via `_unify_many` (rejects `OPAQUE_BQ_TYPES` and mismatches). | Rebuilt node, `tag=unified, has_unsupported=False, can_be_nan=any(c.can_be_nan)` |
| **Ternary** (1) | `Ternary` | See the 7-case table immediately below. | See table below |
| **Multi-branch When** (1) | `When` | Defensive validation for direct IR calls (normally emitted after validation by `rewrite_when`): require `len(children) >= 3` and odd length; every predicate (`children[:-1:2]`) must be `BQType.BOOL` with `not has_unsupported`; all branches (`children[1::2]` and `children[-1]`) must have `not has_unsupported` and no `OPAQUE_BQ_TYPES`. If all branches are `NULL`, produce `tag=NULL`; otherwise unify non-`NULL` branch tags via `_unify_many` (degrade if `None`). | Rebuilt `When`, `tag=unified_or_null, has_unsupported=False, can_be_nan=any(b.can_be_nan)` |
| **Comparisons** (6) | `Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq` | Require both sides have concrete `BQType`, `not has_unsupported`, and neither is `FloatLiteral(nan)`. Compute `unified = _unify_types(l.tag, r.tag)` (rejects `OPAQUE_BQ_TYPES`, `NUMERIC+FLOAT64`, cross-temporal). If `unified is not BQType.FLOAT64`, accept. If `unified is BQType.FLOAT64`, apply the 4-case rewrite-free rule below. | Rebuilt node, `tag=BQType.BOOL, has_unsupported=False` |
| **Membership** (1) | `IsIn` | Require `isinstance(l.tag, BQType)`, `l.tag not in OPAQUE_BQ_TYPES`, `not l.has_unsupported`, and `isinstance(node.right, ListLiteral)` (rejects real `ARRAY` columns). Validate **all** items in `node.right.values`: non-empty, no `NullLiteral`, no nested `ListLiteral`, no `FloatLiteral(nan)`, homogeneous non-opaque scalar `elem_type`. Accept iff `l.tag is elem_type` or `(l.tag is BQType.NUMERIC and elem_type is BQType.INT64)`. | Rebuilt `IsIn`, `tag=BQType.BOOL, has_unsupported=False` |
| **Float predicates** (4) | `IsNan`, `IsNotNan`, `IsInfinite`, `IsFinite` | Require `not child.has_unsupported` and `child.tag in (BQType.FLOAT64, BQType.INT64)` (live-verified native support on BigQuery Storage Read API and `jobs.query`). | Rebuilt node, `tag=BQType.BOOL, has_unsupported=False` |
| **Unary string ops** (2) | `Uppercase`, `Lowercase` | Require `not child.has_unsupported` and `child.tag is BQType.STRING`. | Rebuilt node, `tag=BQType.STRING, has_unsupported=False` |
| **Binary string ops** (3) | `StartsWith`, `EndsWith`, `Contains` | Require both children have `not has_unsupported` and `tag is BQType.STRING`. | Rebuilt node, `tag=BQType.BOOL, has_unsupported=False` |

#### `Ternary(pred, truthy, falsy)` 7-Case Rule

First check `pred.tag in (BQType.BOOL, _SpecialTag.UNSUPPORTED)` (degrade immediately if `pred.tag` is concrete non-`BOOL` or `NULL`). Then inspect `(truthy.tag, falsy.tag)`:

1. Either branch is in `OPAQUE_BQ_TYPES` (including `ListLiteral`) -> degrade (`opaque_type`).
2. Both branches are `UNSUPPORTED` -> degrade (`unsupported_children`).
3. Both branches are `NULL` -> preserve `Ternary` with `tag=NULL, has_unsupported=pred.has_unsupported` (preserves chained `.when(a == 1).then(None).when(b == 2).then(None)` and `.when(a == 1).then("ok").when(b == 2).then(None)`).
4. One branch is `UNSUPPORTED` and the other is `BQType.BOOL` or `NULL` -> preserve `Ternary` with `tag=BQType.BOOL, has_unsupported=True` (preserves `rewrite_boolean_when` partial pushdown).
5. One branch is `UNSUPPORTED` and the other is a concrete non-`BOOL` scalar -> degrade (`unsupported_scalar_branch`).
6. One branch is `NULL` and the other is a concrete non-opaque `BQType` `T`:
   * If `T is BQType.BOOL`: preserve with `tag=BQType.BOOL, has_unsupported=(pred.has_unsupported or other.has_unsupported)`.
   * Else (scalar `T`): require `not pred.has_unsupported and not other.has_unsupported`, else degrade; preserve with `tag=T, has_unsupported=False, can_be_nan=other.can_be_nan`.
7. Both branches are concrete non-opaque `BQType` (`T1`, `T2`): compute `unified = _unify_types(T1, T2)` (degrade if `None`).
   * If `unified is BQType.BOOL`: preserve with `tag=BQType.BOOL, has_unsupported=(pred.has_unsupported or truthy.has_unsupported or falsy.has_unsupported)`.
   * Else (scalar): require none of the three slots have `has_unsupported`, else degrade; preserve with `tag=unified, has_unsupported=False, can_be_nan=(truthy.can_be_nan or falsy.can_be_nan)`.

#### Rewrite-Free `FLOAT64` Comparison 4-Case Rule

Define `_is_non_nan_numeric_literal(expr: Expr) -> bool`: returns `True` for `IntLiteral` or `FloatLiteral` with `not math.isnan(expr.value)` (finite values plus `+inf` and `-inf` all satisfy Polars' total order where `NaN > +inf`). When `unified is BQType.FLOAT64` (after already rejecting any `FloatLiteral(nan)` operand):

1. **Neither side can be `NaN`** (`not left.can_be_nan and not right.can_be_nan`): covers `INT64 op FloatLiteral`, `FloatLiteral op INT64`, and non-`NaN` literal-vs-literal -> **accept plain SQL**.
2. **Only left can be `NaN` (`left.can_be_nan`), right is `_is_non_nan_numeric_literal(node.right)`**:
   * `Eq`, `NotEq`, `Lt`, `LtEq` -> **accept plain SQL** (safe for both leaf columns and composite `FLOAT64` expressions such as `pl.col("f").fill_null(0.0) < 5.0`).
   * `Gt`, `GtEq` -> **degrade** (`float64_comparison`).
3. **Only right can be `NaN` (`right.can_be_nan`), left is `_is_non_nan_numeric_literal(node.left)`**:
   * `Eq`, `NotEq`, `Gt`, `GtEq` (mirroring `x == c`, `x != c`, `x < c`, `x <= c`) -> **accept plain SQL**.
   * `Lt`, `LtEq` (mirroring `x > c`, `x >= c`) -> **degrade** (`float64_comparison`).
4. **All other `FLOAT64` comparisons** (two-sided `col_a op col_b`, `float_col op int_col`, non-literal RHS/LHS, etc.) -> **degrade** (`float64_comparison`).

#### Root Enforcement & Post-Rewrite Safeguard

After reverse-BFS evaluation finishes at slot `0`:

*   If `slots[0].tag is not BQType.BOOL`, log reason `non_bool_root` (when `slots[0].tag is not _SpecialTag.UNSUPPORTED`) and return `Unsupported()`.
*   Otherwise return `slots[0].expr`.
*   Keep the existing bare `NullLiteral` check inside `compile_ir_conjuncts_to_sql` (`core/compiler/sql/__init__.py`) because `rewrite_boolean_literals` runs *after* validation and can simplify `And(BoolLiteral(True), NullLiteral())` into a bare `NullLiteral()` root.

#### Extension Seam for Follow-Up PRs

*   **Follow-up #1 (`FLOAT64` `NaN` lowering):** Plugs into a helper called from Cases 2–4 of the `FLOAT64` comparison handler (with an AST duplication budget counter), leaving all other validation rules and `bq_types` signatures unchanged.
*   **Follow-up #2 (`DecimalLiteral` & non-numeric `FillNullWithStrategy`):** Adds `DecimalLiteral`/`BytesLiteral`/`TimeLiteral`/`FillNullWithStrategy` IR and SQL handlers and registers them in `datatypes.py`'s `@functools.singledispatch` table (lowering `FillNullWithStrategy` against canonical BigQuery types `DATETIME("us")`, `TIMESTAMP("us")`, `NUMERIC(38, 9)` without re-introducing `pl.Schema` into the compiler).

### Observability & PII-Safe Logging

*   Inside `core/compiler/datatypes.py` (logger `polars_bigquery.core.compiler.datatypes`), guard every degradation log with `if logger.isEnabledFor(logging.DEBUG):` so there is zero formatting overhead on the hot path.
*   Log **only structural metadata**: IR node class name, reason code (`unknown_column`, `opaque_type`, `type_mismatch`, `null_operand`, `float64_comparison`, `invalid_in_list`, `unsupported_children`, `unsupported_scalar_branch`, `non_bool_root`, `unhandled_node`), and resolved `BQType` / tag names. **Never** log SQL text, column names, string/scalar literals, or row values (matching existing PII-safety assertions in `test_read_api_executor.py` and `test_query_executor.py`).
*   In `ReadApiExecutor.execute()` and `QueryExecutor.execute()`, append `has_bq_types=%s, all_filters_exact=%s` to the **existing single `DEBUG` summary line** rather than adding a second `logger.debug(...)` call, preserving the `len(debug_msgs) == 1` unit-test invariant in `test_read_api_executor.py` and `test_query_executor.py`.

## Alternatives Considered

All ten alternatives below were evaluated during ideation (documented in `concepts_brief.md`) and rejected in favor of the chosen design.

### Alternative A: Dual `schema=` and `bq_types=` Parameters on Compiler Entrypoints

Passing both `schema: pl.Schema` and an optional override `bq_types: Mapping[str, BQType] | None = None` into `compile_predicate`, `predicate_to_row_restriction`, and the validation pass (as prototyped on branch `pushdown-bugs`, commit `fb4a9430d6b8`).

*   **Pros**: Exposes Polars-specific dtype parameters (`Datetime.time_unit`, `Decimal(precision, scale)`) inside the compiler and avoids computing `bq_types` before calling `compile_predicate` directly in tests.
*   **Cons**: Couples `core/compiler/` directly to `polars.Schema`, introduces ambiguous override precedence when `schema` and `bq_types` disagree, adds parallel fields to `QueryScan` and `TableScan`, and duplicates Polars-to-`BQType` conversion across callers.
*   **Reason for Rejection**: Every validation rule in `core/compiler/datatypes.py` (and canonical BigQuery types `DATETIME("us")`, `TIMESTAMP("us")`, `NUMERIC(38, 9)` exported over Arrow) depends solely on `BQType`. Resolving `bq_types` once at the scan boundary gives the compiler one authoritative source of truth.

### Alternative B: Embedding Leaf-Only `FLOAT64` `x > c` -> `(x > c OR IS_NAN(x))` Lowering in PR 1B

Rewriting single-column `FLOAT64` `>` and `>=` comparisons against non-`NaN` numeric literals (e.g., `price > 10.0` -> `((price > 10.0) OR IS_NAN(price))`) inside PR 1B's validation pass.

*   **Pros**: Keeps common range predicates like `pl.col("price") > 10.0` and `pl.col("price") > 0` pushing down immediately with exact 3-valued logic (including inside `NOT(...)`, where `rewrite_de_morgan` splits it into two `AND` conjuncts).
*   **Cons**: Mixes AST synthesis into a validation pass, doubles node counts on `FLOAT64` range filters (`3 -> 6` nodes, pressuring `rewrite_boolean_when`'s 20,000-node budget on near-limit trees), triggers one-time BigQuery query-cache misses before the full lowering lands, and duplicates logic that Follow-up #1 will immediately expand/replace.
*   **Reason for Rejection**: Public release waits until follow-ups merge. Keeping PR 1B strictly rewrite-free isolates all `FLOAT64` `NaN` lowering and AST duplication budgeting in Follow-up #1 while still pushing `==`, `!=`, `<`, and `<=` against non-`NaN` literals unchanged.

### Alternative C: Bundling All Validation and Lowering into a Single ~1,400-LOC PR

Extracting the full `pushdown-bugs` prototype in one PR, including deferred `FillNullWithStrategy` lowering across 10 BigQuery types, `BytesLiteral`/`DecimalLiteral`/`TimeLiteral` emitters, AST expansion budgets, and null-safe `INT64` `IS_NAN`/`IS_INF` constant lowering (`IF(col IS NOT NULL, FALSE, NULL)`).

*   **Pros**: Restores pushdown for non-numeric `fill_null(strategy="zero"|"one")` and `DecimalLiteral` in one merge without intermediate narrowing.
*   **Cons**: Large, high-risk diff (~1,400 production lines plus extensive test updates) mixing type validation with unrelated IR nodes, SQL literal formatters, injection-validation regexes, and budget refunding. Includes speculative `INT64` `IS_NAN` lowering that is completely unnecessary.
*   **Reason for Rejection**: Live BigQuery probes verified that `IS_NAN(INT64)` and `IS_INF(INT64)` already succeed natively on both Storage Read API and `jobs.query` with exact Polars 2.1.0 parity, and `FillNull` validation against existing `parser/boolean.py` output already stops all non-numeric `fill_null(strategy="zero"|"one")` `400` errors. Splitting into PR 1A, PR 1B, and focused follow-ups cuts review risk and avoids unused code.

### Alternative D: Allowing `IS NULL` and `IS NOT NULL` on `BQType.ARRAY`

Treat `BQType.ARRAY` identically to `JSON`, `GEOGRAPHY`, and `STRUCT` by allowing `IsNull` and `IsNotNull` pushdown.

*   **Pros**: Uniform rule across all four `OPAQUE_BQ_TYPES` (`JSON`, `GEOGRAPHY`, `ARRAY`, `STRUCT`); allows null checks on stored table `ARRAY` columns (though BigQuery table `ARRAY` columns cannot store SQL `NULL` anyway, so `arr IS NOT NULL` prunes zero rows).
*   **Cons**: Live probe proved that in `scan_query`, `SELECT 1, CAST(NULL AS ARRAY<INT64>) AS arr |> WHERE (arr IS NOT NULL)` drops row `1`, whereas BigQuery materializes top-level `NULL` arrays as empty `[]` over Arrow, which local Polars `arr.is_not_null()` keeps.
*   **Reason for Rejection**: Violates the superset invariant by silently dropping rows in `scan_query`. Blocking `BQType.ARRAY` uniformly on all operators costs zero real table pruning and prevents silent data loss without adding executor-specific compiler flags.

### Alternative E: Duplicating the 1 MB `row_restriction` Cap Inside `predicate_to_row_restriction()`

Adding `MAX_ROW_RESTRICTION_BYTES = 1_000_000` inside `core/compiler/__init__.py` and returning `""` whenever a compiled string exceeds 1,000,000 UTF-8 bytes.

*   **Pros**: Prevents a direct caller of `predicate_to_row_restriction()` from obtaining a >1 MB SQL string.
*   **Cons**: Duplicates `MAX_ROW_RESTRICTION_BYTES` already defined in `core/executors/read_api.py` and introduces inconsistent truncation semantics (binary drop-all vs. `ReadApiExecutor`'s `O(K log K)` largest-conjunct pruning).
*   **Reason for Rejection**: `predicate_to_row_restriction()` is an internal helper with zero production callers; both executors already enforce byte-length ceilings via max-heap pruning.

### Alternative F: API Workarounds for Explicit `schema=` + Load-as-Storage Extension Mode

Handling `scan_table(..., schema={"payload": pl.String()})` on a `JSON`/`GEOGRAPHY` column under load-as-storage mode via one of: (1) adding a public `bq_types=` parameter to `Client.scan_table()`/`Client.scan_query()`, (2) auto-unwrapping user-supplied `dtypes.JSON`/`GEOGRAPHY` to `pl.String()`, or (3) disabling `STRING` pushdown globally whenever load-as-storage mode is active.

*   **Pros**: Avoids `400 INVALID_ARGUMENT` when a user explicitly skips server metadata RPCs, enables load-as-storage mode, and writes string predicates on scalar `JSON`/`GEOGRAPHY` columns.
*   **Cons**: Option (1) exposes the internal `BQType` enum in the public `Client` API for a narrow edge case; Option (2) silently mutates an explicit caller-supplied schema; Option (3) silently kills pushdown for every real `STRING` column across the entire process.
*   **Reason for Rejection**: Explicit `schema=` already trusts caller dtypes unchecked to avoid metadata RPCs. Documenting the trust boundary in `scan_table`/`scan_query` docstrings (advising callers to omit `schema=` when filtering `JSON`/`GEOGRAPHY` under load-as-storage mode) preserves a minimal public API without hurting real `STRING` pushdown.

### Alternative G: Running Type Validation After `rewrite_ir`

Placing `validate_ir_types` between `rewrite_ir` and `compile_ir_conjuncts_to_sql`.

*   **Pros**: Would only need to inspect post-`rewrite_when` trees and would not need to preserve `NullLiteral` chains or `Or(BOOL, Unsupported)` for `rewrite_de_morgan`.
*   **Cons**: `rewrite_boolean_when` and `rewrite_boolean_literals` assume valid boolean operands. Running them before validation allows `True | int_col` or `False & int_col` to fold into `BoolLiteral(True)` / `BoolLiteral(False)` with `is_exact=True`, and rewrites mistyped non-boolean `Ternary` expressions before invalid types are detected.
*   **Reason for Rejection**: Type validity must be established before boolean-algebra rewrites transform the IR tree.

### Alternative H: Naming the Module `core/compiler/typing/` (7-File Package) or `core/compiler/dtypes.py`

Mirroring `parser/` and `sql/` with a 7-file `core/compiler/typing/` subpackage, or naming the single module `core/compiler/dtypes.py`.

*   **Pros**: `typing/` matches `parser/`/`sql/` directory structure; `dtypes.py` is short and familiar to Polars users.
*   **Cons**: `typing` shadows Python's standard library `typing` module inside `core/compiler/__init__.py` (which imports `from typing import Any`), triggering lint warnings (Ruff `A005`) and import ambiguity. Splitting ~11 compact validation rules (~150–220 LOC) across 7 files adds boilerplate with no clarity gain. `dtypes.py` overlaps with top-level `polars_bigquery/dtypes.py` (which exports Arrow extension constants `JSON` and `GEOGRAPHY`).
*   **Reason for Rejection**: `core/compiler/datatypes.py` avoids stdlib shadowing, avoids confusion with `polars_bigquery.dtypes`, and matches `rewriter/`'s compact layout (and can be converted to a package later with zero caller changes if follow-ups grow large).

### Alternative I: `QueryScan.bq_types: Mapping[str, BQType] | None = None` with Executor Bypass

Defaulting `QueryScan.bq_types` to `None` and short-circuiting `compile_query_plan` with `initial_filter_states[op_idx] = ((), False)` whenever `source.bq_types is None`.

*   **Pros**: Makes an untyped `QueryScan` visually distinguishable (`None` vs. `{}`).
*   **Cons**: Adds a special-case bypass branch in `compile_query_plan`, turns literal-only filters like `pl.lit(True)` into `is_exact=False` (breaking downstream `LIMIT` tests), and silently bypasses `compile_predicate` in existing tests that construct `QueryScan` directly (such as `test_client_scan_query_with_udf_filter_degrades_gracefully`, hiding UDF serialization coverage).
*   **Reason for Rejection**: Defaulting `QueryScan.bq_types` to a shared empty frozen mapping (`MappingProxyType({})`) removes the bypass branch completely while still failing closed on every column-referencing predicate inside `datatypes.py`.

### Alternative J: 4th Internal Tag (`ListType`/`InListType`), Renaming `BQType` to `ScalarType`, or Recursive `BQArray`/`BQStruct`

Adding a dedicated wrapper tag `ListType(element: BQType)` / `InListType(element: BQType)` for `ListLiteral`, renaming `BQType` to `ScalarType`, or replacing the flat `BQType` enum with recursive dataclasses (`BQArray(inner)`, `BQStruct(fields)`).

*   **Pros**: Separates an inline SQL `IN (...)` literal tuple from `BQType.ARRAY` at the type-tag level, and recursive dataclasses could eventually represent nested element/field types.
*   **Cons**: `BQType` already contains `ARRAY` and `STRUCT` (so renaming it to `ScalarType` is inaccurate without splitting existing `core/types.py` APIs). Recursive `BQArray`/`BQStruct` would be dead code because the parser supports zero `.list.*` or `.struct.*` operations. Even a 4th `InListType` class duplicates the `isinstance(node.right, ListLiteral)` guard already required in `IsIn`.
*   **Reason for Rejection**: Because `BQType.ARRAY` is blocked on all non-`IsIn` operators (including `IsNull`/`IsNotNull`), tagging `ListLiteral` as `BQType.ARRAY` and checking `isinstance(node.right, ListLiteral)` inside `IsIn` provides identical safety with only three type tags (`BQType`, `NULL`, `UNSUPPORTED`) and zero extra wrapper types.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security & Privacy (PII Safety):**
    *   `core/compiler/datatypes.py` `DEBUG` logs record only IR node class names, structural reason codes, and `BQType`/tag names — never SQL strings, column names, scalar/string literals, or row values.
    *   `compile_predicate` fallback `DEBUG` logging omits `exc_info=True` so exception tracebacks cannot emit serialized predicate JSON containing user literals.
    *   Because PR 1B adds no new SQL literal formatters, it introduces no new SQL-injection surface. Column identifiers continue passing through `column_to_sql_identifier`.
*   **Performance, Latency & Memory:**
    *   `validate_ir_types` runs strictly iteratively over `flatten_expr_bfs` in $O(N + M)$ time and $O(N)$ memory, where $N \le \text{MAX\_AST\_NODES}$ (`10_000`) and $M \le \text{MAX\_IN\_LIST\_ELEMENTS}$ (`10_000`) per `ListLiteral`, with zero Python recursion (safe beyond `sys.getrecursionlimit()`, verified on 2,500-deep trees).
    *   Degrading invalid nodes to bare `Unsupported()` (`operands=()`) shrinks the tree entering `rewrite_ir`, avoiding wasted AST budget in `rewrite_boolean_when`.
    *   Zero extra BigQuery network RPCs: `bq_types` is extracted in the same single pass over already-fetched `tables.get` and `jobs.query` dry-run schemas.
*   **Cost & Billing Economics:**
    *   Preserving `_PARTITIONDATE` and `_PARTITIONTIME` inside `extract_schema_metadata`'s `bq_types` protects ingestion-time partition pruning against full-table scan regressions.
    *   *Pre-release caveat:* While Follow-ups #1 (`FLOAT64` `NaN` lowering) and #2 (`DecimalLiteral`) remain unmerged on `main`, queries filtering on `FLOAT64` `>`/`>=` or `NUMERIC` vs. fractional literals degrade to local evaluation (and withhold post-filter `LIMIT` pushdown in `scan_query`), increasing bytes scanned and potentially approaching `maximum_bytes_billed` or BigQuery's ~10 GB anonymous destination table cap.
*   **Rollout & Rollback:**
    *   PR 1A has zero runtime SQL change and is safe to merge independently.
    *   PR 1B is a stateless client-side pass with no wire-protocol, storage, or public API changes; rollback is a direct revert or version downgrade.
    *   Hold public package release until Follow-ups #1, #2, and #3 merge on top of PR 1B.

--------------------------------------------------------------------------------

### Additional Resources

*   Predecessor ideation brief: `concepts_brief.md` (synthesized from 6 parallel review lenses and live BigQuery probes against project `bigframes-dev`).
*   Related repository design docs:
    *   [Row Predicate Pushdown](./polars_bigquery_scan_table_row_predicate_pushdown.md)
    *   [`Client.scan_query()`](./polars_bigquery_scan_query.md)
    *   [Linear `rewrite_boolean_when`](./polars_bigquery_boolean_when_rewriter.md)
    *   [Schema Mapping and Column Skipping](./polars_bigquery_schema_mapping_and_column_skipping.md)
*   Reference prototype commit (historical pitfalls only): `pushdown-bugs` (`fb4a9430d6b81e682fb022d4a28ed3a7847d8de5`).

### Future Improvements

*   **Follow-up #1 — `FLOAT64` `NaN` comparison lowering:** Lower `FLOAT64` `>`/`>=` against non-`NaN` numeric literals (e.g., `(x > c OR IS_NAN(x))`), `NaN` literals, and two-sided / nullable `FLOAT64` comparisons under a bounded AST duplication budget.
*   **Follow-up #2 — `DecimalLiteral` & non-numeric `FillNullWithStrategy` lowering:** Add `DecimalLiteral` (ASCII-digit validated, release-gating for `NUMERIC` fractional filter pushdown), `BytesLiteral`, `TimeLiteral`, and deferred `FillNullWithStrategy` IR lowering scoped to canonical BigQuery types (`DATETIME("us")`, `TIMESTAMP("us")`, `NUMERIC(38, 9)`).
*   **Follow-up #3 — Live BigQuery system tests & full documentation:** Add automated live integration tests covering Storage Read API `row_restriction` and `jobs.query` pipe syntax across all 14 `BQType`s (including `ARRAY` `CAST(NULL AS ARRAY<T>)`, load-as-storage `JSON`/`GEOGRAPHY`, `NUMERIC` vs. `FLOAT64`, and `FLOAT64` `NaN` parity), and update `docs/source/api/predicate-pushdown.md`.
*   **Future nested pushdown (optional, post-release):** `col.is_in(pl.col("arr_col"))` lowered to `col IN UNNEST(arr_col)`, or `STRUCT` subfield access, if recursive element/field typing is ever added to `BQType`.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

All changes are executed in a single unified sequence split across two sequential PRs so reviewers can separate mechanical plumbing (**PR 1A**, zero SQL behavior change) from type validation and test migration (**PR 1B**). Every unique file created or modified is listed once below; two files (`_read_bigquery.py` and `test_read_bigquery.py`) receive a PR 1A edit and a small PR 1B edit as noted.

### Target Files to Create/Modify

#### 1. [`py-polars-bigquery/polars_bigquery/core/types.py`](../../py-polars-bigquery/polars_bigquery/core/types.py) (Modify — PR 1A)

*   **Type / Scope**: Core Python type module.
*   **Rationale**: Provide one canonical helper converting an explicit Polars schema into `dict[str, BQType]`, and remove zero-caller helpers (`polars_datetime_time_unit`, `polars_decimal_supports_one`, unused `column_width_rank(..., bq_type=...)`) so no dead code remains under the `Mapping[str, BQType]` contract.
*   **Proposed Changes**:
    *   Add `polars_schema_to_bq_types(schema: pl.Schema) -> dict[str, BQType]` iterating `schema.items()`, calling `polars_dtype_to_bq_type(dtype)`, and inserting `name: bq_type` only when `bq_type is not None` (omitting unmapped Polars dtypes such as `pl.Categorical`, `pl.Duration`, `pl.Float16`, `pl.Decimal(38, 2)`, or unknown custom extensions). Export it in `__all__`.
    *   Delete `polars_datetime_time_unit` (lines 300–310) and `polars_decimal_supports_one` (lines 313–317) and remove both from `__all__`.
    *   Remove the unused keyword-only `bq_type: BQType | None = None` parameter and early-return branch (lines 322–323, 334–338) from `column_width_rank`, keeping the exact positional signature `column_width_rank(dtype: DataType | DataTypeClass) -> int`.

#### 2. [`py-polars-bigquery/polars_bigquery/core/schema.py`](../../py-polars-bigquery/polars_bigquery/core/schema.py) (Modify — PR 1A)

*   **Type / Scope**: Core BigQuery REST schema extraction module.
*   **Rationale**: Extract authoritative `BQType` values in the exact same single pass as `pl.Schema` so `JSON` and `GEOGRAPHY` retain their BigQuery types under load-as-storage mode, `mode="REPEATED"` yields `BQType.ARRAY`, `_PARTITIONDATE`/`_PARTITIONTIME` stay registered for partition pruning, and REST type tables never drift apart.
*   **Proposed Changes**:
    *   Import `types` and `BQType` from `polars_bigquery.core.types`.
    *   Add `bq_types: Mapping[str, BQType]` to frozen dataclass `ExtractedSchema` (wrap the dict in `types.MappingProxyType` when constructing `ExtractedSchema`).
    *   Extend `_SCALAR_TYPE_MAP` values to store `(BQType, Callable[[], DataType])` pairs and add `bq_type: BQType` to `_ExtensionTypeSpec` (`BQType.JSON` for `"json"`, `BQType.GEOGRAPHY` for `"geography"`).
    *   Update `_extract_field_dtype` (returning `tuple[DataType, BQType] | _UnsupportedField`, or factoring `_extract_field_type` with `_extract_field_dtype` as a local adapter if recursive calls only need `DataType`) so:
        *   `mode == "repeated"` is checked first and returns `(List(...), BQType.ARRAY)` for both extension types (`ARRAY<JSON>`, `ARRAY<GEOGRAPHY>`) and regular elements (recursing only to verify nested elements are supported).
        *   Scalar map hits return `(factory(), bq_type)`.
        *   Extension map hits return `(extension_dtype_builder(...), ext_spec.bq_type)`.
        *   `"timestamp"` (when `_is_supported_timestamp_precision` passes) returns `(Datetime(time_unit="us", time_zone="UTC"), BQType.TIMESTAMP)`.
        *   `"record"` / `"struct"` returns `(Struct(...), BQType.STRUCT)`.
    *   In `extract_schema_metadata`: collect `bq_types: dict[str, BQType]` only for non-skipped fields (`set(bq_types) == set(pl_schema)`). Inside the `time_partitioning` pseudo-column block (lines 473–490), under the existing `seen_names` collision checks, also set `bq_types["_PARTITIONDATE"] = BQType.DATE` and `bq_types["_PARTITIONTIME"] = BQType.TIMESTAMP` in lockstep with `pl_schema`. Freeze with `types.MappingProxyType(bq_types)`.
    *   Add `extract_schema_from_fields(fields: Sequence[Mapping[str, Any]], *, extension_dtype_builder: ExtensionDtypeBuilder = build_extension_dtype) -> ExtractedSchema` applying the existing strict validation (raising `UnsupportedTypeError` on `_UnsupportedField`, `ValueError` on duplicate names) and returning `ExtractedSchema(polars_schema=..., bq_types=MappingProxyType(bq_types), skipped_columns=())`.
    *   Keep `extract_polars_schema_from_fields(...) -> pl.Schema` intact as a one-line wrapper returning `extract_schema_from_fields(...).polars_schema`.

#### 3. [`py-polars-bigquery/polars_bigquery/core/plan.py`](../../py-polars-bigquery/polars_bigquery/core/plan.py) (Modify — PR 1A)

*   **Type / Scope**: Core logical scan plan IR.
*   **Rationale**: Carry immutable, validated `bq_types` on both leaf plan nodes (`TableScan` and `QueryScan`) without adding unused `pl.Schema` to `QueryScan`, while preserving `QueryScan` hashability and backward compatibility for direct `TableScan(table_ref, schema)` callers.
*   **Proposed Changes**:
    *   Import `types`, `Mapping` from `collections.abc`, and `BQType`, `polars_schema_to_bq_types` from `polars_bigquery.core.types`.
    *   Define `_EMPTY_BQ_TYPES: Mapping[str, BQType] = types.MappingProxyType({})`.
    *   Add private helper `_freeze_and_validate_bq_types(value: object, valid_columns: set[str], owner: str) -> Mapping[str, BQType]`:
        *   Raise `TypeError` if `not isinstance(value, Mapping)`.
        *   For each `(col, bq_type)` in `value.items()`: raise `TypeError` if `not isinstance(col, str)` or `not isinstance(bq_type, BQType)`; collect any `col not in valid_columns` and raise `ValueError` naming unknown keys (strict subsets are valid).
        *   Return `_EMPTY_BQ_TYPES` if empty, otherwise `types.MappingProxyType(dict(value))`.
    *   On `QueryScan`: add `bq_types: Mapping[str, BQType] = dataclasses.field(default_factory=lambda: _EMPTY_BQ_TYPES)`. In `__post_init__`, normalize and freeze via `_freeze_and_validate_bq_types(self.bq_types, set(self.columns), "QueryScan")` using `object.__setattr__`. Implement `__hash__(self) -> int` hashing the tuple of all scalar fields plus `frozenset(self.bq_types.items())` (order-insensitive, consistent with `Mapping.__eq__`).
    *   On `TableScan`: add `bq_types: Mapping[str, BQType] | None = None`. In `__post_init__`, if `self.bq_types is None`, compute `polars_schema_to_bq_types(copied_schema)` and freeze it; otherwise validate and freeze via `_freeze_and_validate_bq_types(self.bq_types, set(copied_schema.keys()), "TableScan")`.

#### 4. [`py-polars-bigquery/polars_bigquery/_read_bigquery.py`](../../py-polars-bigquery/polars_bigquery/_read_bigquery.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope**: Public `Client` scan entrypoints and docstrings.
*   **Rationale**: Thread authoritative `bq_types` from REST metadata, dry-run fields, and explicit `schema=` into `TableScan` and `QueryScan` (PR 1A), and warn users about the explicit-`schema=` load-as-storage scalar `JSON`/`GEOGRAPHY` trust boundary (PR 1B).
*   **Proposed Changes**:
    *   **PR 1A (`scan_table`, lines 615–661):** When `schema is None`, capture `bq_types = extracted.bq_types`. When `schema is not None`, compute `bq_types = polars_schema_to_bq_types(polars_schema)`. Pass `bq_types=bq_types` to `TableScan(...)`.
    *   **PR 1A (`scan_query`, lines 982–1022):** When `schema is None`, call `extract_schema_from_fields(fields)` to obtain both `polars_schema` and `bq_types`. When `schema is not None`, compute `bq_types = polars_schema_to_bq_types(polars_schema)`. Pass `bq_types=bq_types` to `QueryScan(...)`.
    *   **PR 1B (docstrings, lines 543–553 and 810–819):** Right after the load-as-storage sentence instructing users to pass `pl.String()` for `JSON`/`GEOGRAPHY`, add a clear note stating that explicit `schema=` skips server metadata discovery, so declaring scalar `JSON` or `GEOGRAPHY` columns as `pl.String()` treats them as `STRING` during filter pushdown (causing BigQuery `400 INVALID_ARGUMENT` errors if string or comparison filters are applied). Advise users filtering on those columns under load-as-storage mode to omit `schema=`, use default or registered Arrow extension dtypes, or (for `scan_query`) cast to `STRING` in SQL or keep `maintain_order=True`.

#### 5. [`py-polars-bigquery/tests/unit/core/test_types.py`](../../py-polars-bigquery/tests/unit/core/test_types.py) (Modify — PR 1A)

*   **Type / Scope**: Unit test suite for `core/types.py`.
*   **Rationale**: Remove unit tests for deleted dead helpers and verify `polars_schema_to_bq_types`.
*   **Proposed Changes**:
    *   Remove `polars_datetime_time_unit` import/test (lines 15, 443–444), `test_polars_decimal_supports_one` (lines 254–262), and the `bq_type=` keyword assertions in `test_column_width_rank_unparameterized_decimal_and_bq_type_override` (lines 715–718, renaming the test to reflect remaining unparameterized decimal checks).
    *   Add unit tests for `polars_schema_to_bq_types` covering all 14 mapped `BQType`s (including `dtypes.JSON`, `dtypes.GEOGRAPHY`, `pl.Extension(..., pl.List(pl.String()))` -> `ARRAY`), omitting `None` entries (`pl.Categorical`, `pl.Duration`, `pl.Decimal(38, 2)`, unknown extensions), and empty schema -> `{}`.

#### 6. [`py-polars-bigquery/tests/unit/core/test_schema.py`](../../py-polars-bigquery/tests/unit/core/test_schema.py) (Modify — PR 1A)

*   **Type / Scope**: Unit test suite for `core/schema.py`.
*   **Rationale**: Verify single-pass `(DataType, BQType)` extraction across normal mode, load-as-storage mode, repeated extensions, skipped columns, and partition pseudo-columns.
*   **Proposed Changes**:
    *   Verify `extract_schema_metadata` populates frozen `bq_types` (`isinstance(..., MappingProxyType)`) matching every non-skipped column, preserves `BQType.JSON` and `BQType.GEOGRAPHY` when `extension_dtype_builder` returns `pl.String()` (load-as-storage mode), maps `mode="REPEATED"` `JSON`/`GEOGRAPHY` to `BQType.ARRAY`, excludes skipped unsupported columns (including nested unsupported subfields), and includes `"_PARTITIONDATE": BQType.DATE` and `"_PARTITIONTIME": BQType.TIMESTAMP` while respecting physical-column and skipped-column shadowing.
    *   Add tests for `extract_schema_from_fields` verifying `polars_schema`, `bq_types` (including load-as-storage `JSON`/`GEOGRAPHY` and `REPEATED`), `skipped_columns == ()`, strict `UnsupportedTypeError`, and duplicate-column `ValueError`, while leaving existing `extract_polars_schema_from_fields` tests unchanged.

#### 7. [`py-polars-bigquery/tests/unit/core/test_plan.py`](../../py-polars-bigquery/tests/unit/core/test_plan.py) (Modify — PR 1A)

*   **Type / Scope**: Unit test suite for `core/plan.py`.
*   **Rationale**: Verify new `bq_types` fields, defensive freezing, validation errors, subset allowance, and `QueryScan` hashability.
*   **Proposed Changes**:
    *   Append `"bq_types"` to the expected `dataclasses.fields(QueryScan)` list in `test_query_scan_validation_and_immutability` (lines 35–43).
    *   Verify `QueryScan` default `bq_types == {}`, `isinstance(hash(scan), int)` for both empty and populated `bq_types`, order-independent hash equality (`{"a": INT64, "b": STRING}` vs. `{"b": STRING, "a": INT64}`), mutation isolation after caller mutates source `dict`, strict-subset acceptance, `ValueError` on unknown column keys, and `TypeError` on non-`Mapping`, non-`str` keys, or non-`BQType` values (including `None`).
    *   Verify `TableScan` auto-derives frozen `bq_types` from `schema` when omitted (omitting unmapped Polars dtypes), accepts and freezes explicit authoritative `bq_types` overriding `pl.String()` with `BQType.JSON`, and raises the same validation errors on invalid `bq_types`.

#### 8. [`py-polars-bigquery/tests/unit/test_read_bigquery.py`](../../py-polars-bigquery/tests/unit/test_read_bigquery.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope**: Unit test suite for `Client.scan_table` and `Client.scan_query`.
*   **Rationale**: Confirm authoritative `bq_types` threading through `Client` under both metadata discovery (including load-as-storage mode) and explicit schemas (PR 1A), and keep the direct `QueryScan` UDF fallback test exercising `compile_predicate` with typed columns (PR 1B).
*   **Proposed Changes**:
    *   **PR 1A:** Add tests confirming `scan_table(schema=None)` and `scan_query(schema=None)` attach authoritative `BQType.JSON` / `BQType.GEOGRAPHY` onto `TableScan.bq_types` / `QueryScan.bq_types` even when `as_storage=True` loads them as `pl.String()`, and confirming explicit `schema=` derives `bq_types` via `polars_schema_to_bq_types` (omitting unmapped dtypes).
    *   **PR 1B:** Update `test_client_scan_query_with_udf_filter_degrades_gracefully` (lines 2399–2404) to pass `bq_types={"a": BQType.INT64}` so the test verifies UDF serialization fallback rather than unknown-column degradation.

#### 9. [`py-polars-bigquery/tests/system/test_read_bigquery_integration.py`](../../py-polars-bigquery/tests/system/test_read_bigquery_integration.py) (Modify — PR 1A)

*   **Type / Scope**: Existing live integration test (not adding new live suite — that stays in Follow-up #3).
*   **Rationale**: Line 392 constructs `QueryScan` directly with a `Filter(pl.col("n") >= 4)` predicate; passing `bq_types={"n": BQType.INT64}` ensures the existing integration test continues exercising `|> WHERE` pushdown once PR 1B lands.
*   **Proposed Changes**:
    *   Import `BQType` from `polars_bigquery.core.types` and pass `bq_types={"n": BQType.INT64}` into the `QueryScan(...)` constructor at lines 392–396.

#### 10. `py-polars-bigquery/polars_bigquery/core/compiler/datatypes.py` (Create — PR 1B)

*   **Type / Scope**: New compiler Stage 2 validation module (~180–230 lines, no subpackage nesting, no stdlib `typing` collision).
*   **Rationale**: Implement the rewrite-free, iterative, zero-recursion schema validation pass between `json_to_ir` and `rewrite_ir` using the 3 type tags specified in Technical Plan.
*   **Proposed Changes**:
    *   Define logger `logging.getLogger(__name__)` (`polars_bigquery.core.compiler.datatypes`).
    *   Define `_SpecialTag` (`NULL`, `UNSUPPORTED`), `_TypeTag = BQType | _SpecialTag`, frozen slotted `_TypedSlot(expr, tag, has_unsupported, can_be_nan=False)`, and singleton `_UNSUPPORTED_SLOT`.
    *   Define `_degrade(node: Expr, reason: str, *tags: _TypeTag) -> _TypedSlot` guarded by `if logger.isEnabledFor(logging.DEBUG):` logging only `type(node).__name__`, `reason`, and tag names (never SQL text, column names, literals, or row values), returning `_UNSUPPORTED_SLOT`.
    *   Define `_unify_types(left: BQType, right: BQType) -> BQType | None` (rejecting all `OPAQUE_BQ_TYPES`, matching equal types, `{INT64, FLOAT64} -> FLOAT64`, `{INT64, NUMERIC} -> NUMERIC`, else `None`) and `_unify_many(tags: Sequence[BQType]) -> BQType | None`.
    *   Define `_scalar_literal_bq_type(node: Literal) -> BQType | None` (rejecting `FloatLiteral(nan)`, `NullLiteral`, `ListLiteral`), `_list_literal_element_type(node: ListLiteral) -> BQType | None` (validating **every** element is non-empty, homogeneous, non-null, non-`NaN`, non-opaque scalar), and `_is_non_nan_numeric_literal(expr: Expr) -> bool` (`IntLiteral` or non-`NaN` `FloatLiteral`).
    *   Define `@functools.singledispatch def _validate_node(node: Expr, children: tuple[_TypedSlot, ...], bq_types: Mapping[str, BQType]) -> _TypedSlot` with fail-closed default `_degrade(node, "unhandled_node")`, and register explicit handlers covering **all 35 concrete `ir.Expr` subclasses** per the Validation Matrix, `Ternary` 7-case rule, and `FLOAT64` 4-case rewrite-free rule in Technical Plan. Rebuild kept interior nodes using `replace_children(node, tuple(c.expr for c in children))` from `polars_bigquery.core.compiler.rewriter.base`.
    *   Export `validate_ir_types(root: Expr, *, bq_types: Mapping[str, BQType]) -> Expr` (`__all__ = ["validate_ir_types"]`): validate `isinstance(bq_types, Mapping)`, call `flatten_expr_bfs(root)` from `polars_bigquery.core.compiler._traversal`, fill `slots` from index `len(nodes) - 1` down to `0`, enforce `slots[0].tag is BQType.BOOL` (else degrade with `reason="non_bool_root"` when not already `UNSUPPORTED` and return `Unsupported()`), and return `slots[0].expr`.

#### 11. [`py-polars-bigquery/polars_bigquery/core/compiler/__init__.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/__init__.py) (Modify — PR 1B)

*   **Type / Scope**: Core compiler orchestration module.
*   **Rationale**: Insert `validate_ir_types` between `json_to_ir` and `rewrite_ir` and require keyword-only `bq_types: Mapping[str, BQType]` across internal compiler entrypoints without duplicating the 1 MB byte-length guard.
*   **Proposed Changes**:
    *   Import `Mapping` from `collections.abc`, `datatypes` from `polars_bigquery.core.compiler`, `validate_ir_types` from `polars_bigquery.core.compiler.datatypes`, and `BQType` from `polars_bigquery.core.types`. Add `"datatypes"` and `"validate_ir_types"` to `__all__`.
    *   Update `_json_expr_to_compiled_predicate(expr_json: dict[str, Any], *, bq_types: Mapping[str, BQType]) -> CompiledPredicate` to run `validate_ir_types(ir_tree, bq_types=bq_types)` immediately between `json_to_ir` and `rewrite_ir`.
    *   Update `compile_predicate(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> CompiledPredicate` to validate `isinstance(bq_types, Mapping)` up front (raising `TypeError` outside the `try`/`except`) and forward `bq_types=bq_types`. Keep existing `(RecursionError, json.JSONDecodeError, pl.exceptions.PolarsError)` fallback handler without `exc_info=True`.
    *   Update `predicate_to_row_restriction(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> str` to forward `bq_types=bq_types` to `compile_predicate`. Do not add `MAX_ROW_RESTRICTION_BYTES`.

#### 12. [`py-polars-bigquery/polars_bigquery/core/compiler/parser/boolean.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/parser/boolean.py) (Modify — PR 1B)

*   **Type / Scope**: Parser docstring update (no runtime change).
*   **Rationale**: Keep inline documentation accurate so contributors know `parse_fill_null_with_strategy` relies on Stage 2 (`datatypes.py`) to degrade non-numeric `FillNull(expr, IntLiteral(0|1))` expressions instead of emitting invalid SQL.
*   **Proposed Changes**:
    *   Update the docstring of `parse_fill_null_with_strategy` (lines 128–136) to state that `"Zero"` and `"One"` emit `FillNull(expr, IntLiteral(0|1))`, which `core.compiler.datatypes.validate_ir_types` permits for `INT64`, `FLOAT64`, and `NUMERIC` and degrades to `Unsupported()` for all non-numeric types (with non-numeric typed lowering deferred to a follow-up PR).

#### 13. [`py-polars-bigquery/polars_bigquery/core/compiler/parser/temporal.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/parser/temporal.py) (Modify — PR 1B)

*   **Type / Scope**: Parser docstring review/update (no runtime change).
*   **Rationale**: Align the `parse_ticks_and_unit` docstring (lines 38–42) after removing `polars_datetime_time_unit`, noting that `TimestampUnit.NANOSECONDS` is preserved on the IR node as parsed metadata (and formatted to microsecond SQL in `sql/temporal.py`) while the compiler validates against `BQType`.
*   **Proposed Changes**:
    *   Clarify lines 38–42 of `parse_ticks_and_unit` so it no longer implies `polars_datetime_time_unit` runs during Stage 2 compilation.

#### 14. [`py-polars-bigquery/polars_bigquery/core/executors/read_api.py`](../../py-polars-bigquery/polars_bigquery/core/executors/read_api.py) (Modify — PR 1B)

*   **Type / Scope**: Storage Read API plan compiler and executor.
*   **Rationale**: Pass authoritative `source.bq_types` to `compile_predicate` and expose metadata-only filter exactness on the existing single `DEBUG` summary line without adding extra log lines or altering `column_width_rank` calls.
*   **Proposed Changes**:
    *   Add `all_filters_exact: bool = True` to `CompiledReadApiPlan` (default `True` when no filters exist or all compiled filters return `is_exact=True` and no conjuncts were pruned).
    *   In `compile_read_api_plan` (line 283), call `compiler.compile_predicate(op.predicate, bq_types=source.bq_types)` and update `all_filters_exact &= compiled_pred.is_exact` (also set `False` when `degraded_reason is not None` or when a `Filter` occurs after a `Slice` barrier).
    *   In `ReadApiExecutor.execute` (lines 338–346), append `has_bq_types=%s, all_filters_exact=%s` (`bool(source.bq_types)`) to the **existing single `logger.debug(...)` statement**.
    *   Leave `_select_zero_column_fallback` calling `column_width_rank(dtype)` unchanged.

#### 15. [`py-polars-bigquery/polars_bigquery/core/executors/query.py`](../../py-polars-bigquery/polars_bigquery/core/executors/query.py) (Modify — PR 1B)

*   **Type / Scope**: GoogleSQL pipe plan compiler and executor.
*   **Rationale**: Pass authoritative `source.bq_types` unconditionally to `compile_predicate` (leveraging `QueryScan`'s default empty `MappingProxyType({})` with zero bypass branches) and expose `has_bq_types` / `all_filters_exact` on the existing single `DEBUG` summary line.
*   **Proposed Changes**:
    *   Add `all_filters_exact: bool = True` to `CompiledQueryPlan` (matching `CompiledReadApiPlan`: `True` when no `Filter` ops exist, or under `maintain_order=False` when every `Filter` op before any unpushed `Slice` compiles with `is_exact=True` and `degraded_reason is None`; `False` otherwise, including when `maintain_order=True` skips pushing a `Filter`). Check existing `CompiledQueryPlan` positional/equality assertions in `test_query_executor.py` so the default value keeps them intact.
    *   In `compile_query_plan` (line 480), call `compiler.compile_predicate(op.predicate, bq_types=source.bq_types)`. Existing `partial_filter_barrier` (lines 361–364) automatically blocks post-filter `LIMIT`/`OFFSET` whenever `compiled_pred.is_exact` is `False`.
    *   In `QueryExecutor.execute` (lines 689–703), append `has_bq_types=%s, all_filters_exact=%s` (`bool(source.bq_types)`) to the **existing single `logger.debug(...)` statement**.

#### 16. `py-polars-bigquery/tests/unit/core/test_compiler_datatypes.py` (Create — PR 1B)

*   **Type / Scope**: Dedicated unit test suite for `core/compiler/datatypes.py` (keeps the 4,262-line `test_predicates.py` from growing further).
*   **Rationale**: Verify every concrete IR node, cross-type rule, partial-pushdown interaction, live-verified BigQuery/Polars parity rule, deep-tree iterative safety, and PII-safe `DEBUG` logging.
*   **Proposed Changes**:
    *   **Reflection completeness test:** Walk all subclasses of `ir.Expr`, filter concrete non-abstract classes (all 35 subclasses), and assert every single one has an explicit handler in `_validate_node.registry` (plus test a synthetic unknown `Expr` subclass fails closed to bare `Unsupported()`).
    *   **Type unification matrix:** Exhaustive parametrized pairs across all 14 `BQType`s verifying `{INT64, FLOAT64} -> FLOAT64`, `{INT64, NUMERIC} -> NUMERIC`, `{NUMERIC, FLOAT64} -> None`, all cross-temporal pairs -> `None`, all `OPAQUE_BQ_TYPES` pairs (including same-type `ARRAY+ARRAY`, `STRUCT+STRUCT`) -> `None`, and `_unify_many([INT64, FLOAT64, NUMERIC]) -> None`.
    *   **Bitwise & root checks:** Integer `&`/`|`/`~` degrade whole parent; `True | int_col` and `False & int_col` degrade whole parent (do NOT fold to `True`/`False`); bare `NullLiteral`, `INT64`, `STRING`, `JSON`, `ARRAY`, `ListLiteral` roots degrade to `Unsupported()` (`""`, `is_exact=False`); post-rewrite `True & None -> None` degrades via `sql/__init__.py`.
    *   **Partial pushdown & `Ternary` 7-case matrix:** `And(BOOL, Unsupported)`, `Not(Or(BOOL, Unsupported))` De Morgan split, boolean `Ternary` with `Unsupported` in `predicate`/`truthy`/`falsy`, scalar `Ternary` with `Unsupported` degrades immediately, all-`NULL` chained `.when(...).then(None).when(...).then(None)` returns `""` (not `NOT COALESCE(...)`), `.when(a == 1).then("ok").when(b == 2).then(None)` keeps `CASE WHEN`, `(BOOL, NullLiteral)` allowed in `And`/`Or`, `(NullLiteral, NullLiteral)` and `(Unsupported, NullLiteral)` degraded, empty `Coalesce()` degraded, direct `When` IR validation.
    *   **Opaque types:** `IS NULL`/`IS NOT NULL` allowed on `JSON`, `GEOGRAPHY`, `STRUCT`; blocked on `ARRAY` and `ListLiteral`; all value comparisons, `IsIn`, string ops, `Coalesce`, `FillNull`, `Ternary`, `When` rejected on all 4 opaque types.
    *   **`FLOAT64` 4-case rewrite-free matrix:** `INT64 op FloatLiteral` plain SQL (never `IS_NAN`); `FLOAT64` (leaf and composite `fill_null(0.0)`) vs. `IntLiteral` and non-`NaN` `FloatLiteral` (including `+inf`/`-inf`) emits plain SQL for `==`/`!=`/`<`/`<=` (and flipped `==`/`!=`/`>`/`>=`) and degrades for `>`/`>=` (and flipped `<`/`<=`); `NaN` literals (including `int_col < NaN`) degrade; non-literal `FLOAT64` comparisons (`f1 == f2`, `f1 < i1`) degrade.
    *   **`IsNan`/`IsNotNan`/`IsInfinite`/`IsFinite`:** Allowed on `FLOAT64` and `INT64`; degraded on `STRING`, `BOOL`, `NUMERIC`, `DATE`, opaque types.
    *   **`FillNull` / `fill_null(strategy="zero"|"one")`:** Pushed on `INT64`, `FLOAT64`, `NUMERIC`; degraded on `BOOL`, `STRING`, `BYTES`, `DATE`, `DATETIME`, `TIME`, `TIMESTAMP`, opaque types.
    *   **`IsIn` & `ListLiteral`:** Strict scalar match across non-opaque types, `NUMERIC IN (IntLiteral...)` allowed, `FLOAT64 IN (IntLiteral...)` / `INT64 IN (FloatLiteral...)` / `NUMERIC IN (FloatLiteral...)` degraded, `IsIn` with `Column("arr")` (`BQType.ARRAY`) degraded, direct hand-built heterogeneous/null/`NaN`/empty `ListLiteral` degraded, `ListLiteral` outside `IsIn.right` degraded.
    *   **Case sensitivity, deep-tree safety, & bare `Unsupported()` pruning:** Case-mismatched column `"Id"` vs. `"id"` degrades; 2,500-deep `And` / `Ternary` chain succeeds without `RecursionError`; degraded `Unsupported` has `operands == ()`.
    *   **PII-safe `DEBUG` logging:** Capture logs on `polars_bigquery.core.compiler.datatypes` at `DEBUG` level for degraded predicates containing sentinel column name `"secret_col"` and literal `"secret_val_123"`; assert reason codes and `BQType` names appear and neither `"secret_col"` nor `"secret_val_123"` appears.

#### 17. [`py-polars-bigquery/tests/unit/core/test_predicates.py`](../../py-polars-bigquery/tests/unit/core/test_predicates.py) (Modify — PR 1B)

*   **Type / Scope**: Existing predicate compiler unit test suite (4,262 lines).
*   **Rationale**: Migrate all `compile_predicate`, `predicate_to_row_restriction`, and `_json_expr_to_compiled_predicate` calls to supply explicit keyword-only `bq_types=`, using a concise explicit dict fixture for standard column names (`a`, `b`, `id`, `name`, `flag`, etc.) rather than auto-inference so semantically invalid legacy assertions are surfaced explicitly.
*   **Proposed Changes**:
    *   Pass `bq_types=` to all ~100+ callsites across the file, and verify missing `bq_types` raises `TypeError` (and non-`Mapping` `bq_types` raises `TypeError`).
    *   Handle known subtle callsites:
        *   Line 34 (`(pl.col("id") > 10) | (pl.col("id") < 7.0)`): type `"id": BQType.INT64` (keeps existing SQL unchanged).
        *   Lines 41–63 (`pl.col("ts") > "2023-08-08"`): type `"ts": BQType.STRING` (string comparison against string literal).
        *   Lines 153–160 (invalid column identifier `ValueError` tests): pass `bq_types={invalid_col: BQType.INT64}` so `validate_ir_types` lets the column reach `column_to_sql_identifier`.
        *   Line 501 (monkeypatched `_json_expr_to_compiled_predicate`): accept `*, bq_types`.
        *   Any existing `FLOAT64` `>` / `>=` literal assertions: verify whether column is `FLOAT64` (if so, assert degraded `""` with note pointing to Follow-up #1; if `INT64`, type as `BQType.INT64`).
        *   Lines 2349 (all-`NULL` chained `when`) and 3272–3286 (`((flag = TRUE) AND NULL) IS NULL`): confirm existing assertions continue passing unchanged with explicit `bq_types`.

#### 18. [`py-polars-bigquery/tests/unit/core/test_query_executor.py`](../../py-polars-bigquery/tests/unit/core/test_query_executor.py) (Modify — PR 1B)

*   **Type / Scope**: Unit test suite for `QueryExecutor` / `compile_query_plan` (1,060 lines).
*   **Rationale**: Supply explicit `bq_types` in `_scan()` helper so existing filter pushdown tests keep testing pushdown, and add tests for default empty `bq_types` fail-closed behavior and `partial_filter_barrier`.
*   **Proposed Changes**:
    *   Extend `_scan(...)` (lines 31–47) to accept `bq_types: Mapping[str, BQType] | None = None` and supply explicit column types for existing filter tests.
    *   In `test_compile_query_plan_length_guard_tiers_and_utf8` (lines 560–635) and lines 947–955 where column `"a"` is compared to both `STRING` and `INT64`, use separate typed `QueryScan` instances for string vs. integer sub-cases.
    *   Add dedicated tests verifying: (a) a default `QueryScan(raw_query=..., columns=("a",), maintain_order=False)` with empty `bq_types={}` fails closed on `Filter(pl.col("a") == 1)` (no `|> WHERE`, `partial_filter_barrier` withholds downstream `Slice`), while keeping `Filter(pl.lit(True))` exact (`|> LIMIT 5` pushed); (b) `JSON` / `GEOGRAPHY` authoritative `bq_types` block string predicates while allowing `IS NULL`/`IS NOT NULL`; (c) `ARRAY` `IS NOT NULL` degrades to local evaluation; (d) `DEBUG` summary log stays strictly 1 message (`len(debug_msgs) == 1`) with `has_bq_types=` and `all_filters_exact=` and zero leaked table/literal strings.

#### 19. [`py-polars-bigquery/tests/unit/core/test_read_api_executor.py`](../../py-polars-bigquery/tests/unit/core/test_read_api_executor.py) (Modify — PR 1B)

*   **Type / Scope**: Unit test suite for `ReadApiExecutor` / `compile_read_api_plan` (735 lines).
*   **Rationale**: Verify authoritative `TableScan.bq_types` overrides `pl.String()` under load-as-storage mode inside `compile_read_api_plan`, confirm opaque null-check rules and partition pseudo-column pruning, and confirm existing single-line `DEBUG` and `column_width_rank` invariants stay intact.
*   **Proposed Changes**:
    *   Add tests for `TableScan` with `schema={"payload": pl.String(), "geo": pl.String(), "tags": pl.List(pl.Int64()), "st": pl.Struct({"k": pl.String()}), "_PARTITIONDATE": pl.Date()}` and authoritative `bq_types={"payload": BQType.JSON, "geo": BQType.GEOGRAPHY, "tags": BQType.ARRAY, "st": BQType.STRUCT, "_PARTITIONDATE": BQType.DATE}` confirming: string comparison on `payload` degrades, `IS NULL`/`IS NOT NULL` pushes for `payload`/`geo`/`st` and degrades for `tags`, and `_PARTITIONDATE` pushes alongside degraded `payload` (`all_filters_exact=False`).
    *   Confirm existing `len(debugs) == 1` (line 405, now asserting `has_bq_types=True` and `all_filters_exact=` without leaking literals) and `mock_rank.assert_called_once_with(pl.Boolean())` (line 438) pass unchanged.

### Verification Plan

Per repository guidelines (`AGENTS.md`), run all Python tools through `uv run` (no Rust crate changes are included in PR 1A or PR 1B).

*   **After PR 1A (zero SQL behavior change):**
    *   Targeted unit tests:
        *   `uv run pytest py-polars-bigquery/tests/unit/core/test_types.py py-polars-bigquery/tests/unit/core/test_schema.py py-polars-bigquery/tests/unit/core/test_plan.py py-polars-bigquery/tests/unit/test_read_bigquery.py`
    *   Full unit test suite:
        *   `uv run pytest py-polars-bigquery`
    *   Lint & formatting:
        *   `uv run ruff check py-polars-bigquery`
        *   `uv run ruff format --check py-polars-bigquery`
    *   Verify no remaining references to deleted helpers (`polars_datetime_time_unit`, `polars_decimal_supports_one`, `column_width_rank(..., bq_type=...)`).
*   **After PR 1B (validation pass & executor wiring):**
    *   Targeted unit tests:
        *   `uv run pytest py-polars-bigquery/tests/unit/core/test_compiler_datatypes.py py-polars-bigquery/tests/unit/core/test_predicates.py py-polars-bigquery/tests/unit/core/test_query_executor.py py-polars-bigquery/tests/unit/core/test_read_api_executor.py py-polars-bigquery/tests/unit/test_read_bigquery.py`
    *   Full unit test suite:
        *   `uv run pytest py-polars-bigquery`
    *   Lint & formatting (confirming zero Ruff `A005` stdlib-shadowing warnings on `core/compiler/datatypes.py`):
        *   `uv run ruff check py-polars-bigquery`
        *   `uv run ruff format --check py-polars-bigquery`
    *   Verify zero internal callers call `compile_predicate` or `predicate_to_row_restriction` without `bq_types=`.
*   **Test Coverage Criteria:**
    *   100% reflection coverage of all 35 concrete `ir.Expr` subclasses in `_validate_node.registry`.
    *   Every cell of the 14×14 `_unify_types` matrix, all 7 `Ternary` cases, and all 4 rewrite-free `FLOAT64` comparison cases exercised with explicit SQL assertions.
*   **E2E / Live Integration (deferred release gate — Follow-up #3):**
    *   Optional manual sanity check after PR 1A/1B with `GOOGLE_CLOUD_PROJECT` configured: `uv run pytest py-polars-bigquery/tests/system/test_read_bigquery_integration.py` (confirming line 392 direct `QueryScan` test passes). Full 14-type live matrix lands in Follow-up #3 before cutting a release.

--------------------------------------------------------------------------------

*Drafted with EGM*
