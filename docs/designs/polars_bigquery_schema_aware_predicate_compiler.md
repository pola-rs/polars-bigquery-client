# Schema-Aware Predicate Compiler (Minimal Type-Checking Pass)

*   **Author:** @tswast
*   **Status:** Draft
*   **Created:** 2026-12-02
*   **Last updated:** 2026-12-03
*   **Related design docs:** [Row Predicate Pushdown](./polars_bigquery_scan_table_row_predicate_pushdown.md), [`Client.scan_query()`](./polars_bigquery_scan_query.md), [Linear `rewrite_boolean_when`](./polars_bigquery_boolean_when_rewriter.md), [Schema Mapping and Column Skipping](./polars_bigquery_schema_mapping_and_column_skipping.md)

--------------------------------------------------------------------------------

## Overview

`polars-bigquery-client` pushes Polars `.filter(...)` expressions down to BigQuery as Storage Read API `row_restriction` strings (for `Client.scan_table()`) and GoogleSQL pipe `|> WHERE` clauses (for `Client.scan_query()`). Both executors always re-apply the original Polars filter locally on the returned Arrow batches. Pushdown therefore only needs to obey one soundness rule: **BigQuery must accept the SQL without errors and return a superset of the rows that Polars would keep locally.** Returning extra rows is acceptable because local Polars filtering removes them; returning fewer rows loses data, and emitting invalid SQL fails a valid Polars query.

Today, the predicate compiler translates Polars expressions into GoogleSQL **without knowing the BigQuery type of any column**. This design specifies a minimal, rewrite-free change that makes predicate pushdown schema-aware without introducing unused code:

1. Extract a BigQuery column-type map (`bq_types: Mapping[str, BQType]`) once at the scan boundary (`Client.scan_table()` and `Client.scan_query()`), using authoritative server metadata when `schema=None` and explicit dtype mapping otherwise.
2. Add an iterative validation pass between expression parsing and boolean rewriting that checks every operator against those BigQuery types and replaces invalid, unsupported, or unsafe expressions with the `Unsupported()` IR sentinel node (which downstream passes drop from pushed SQL while marking the predicate inexact).

Delivery is split across two sequential PRs (**PR 1A** for type-map plumbing and unused-helper removal with no SQL behavior change; **PR 1B** for the validation pass, executor wiring, and unit tests) with no public API changes. Public package release is held until the release-gating follow-up PRs in [Future Improvements](#future-improvements) add `FLOAT64` `NaN` comparison lowering (Follow-up #1) and live BigQuery integration tests with updated documentation (Follow-up #2).

## The Problem

Polars serializes column references as bare names (`{"Column": "x"}`) without data types attached and reuses the same JSON operators across multiple types. A schema-blind compiler cannot separate valid pushdown from invalid SQL or silent row loss:

1. **Valid Polars queries fail with BigQuery `400 INVALID_ARGUMENT` errors:**
    *   **Integer bitwise operators:** Polars serializes integer bitwise `&`, `|`, and `~` identically to boolean `And`, `Or`, and `Not`. On an `INT64` column, the compiler emits `` (`i` AND 1) `` or `` (NOT `i`) ``, which BigQuery rejects (verified live against Storage Read API).
    *   **Non-numeric `fill_null(strategy="zero"|"one")`:** The parser replaces `"Zero"` and `"One"` with integer literals `0` and `1` (`IFNULL(col, 0|1)`), which succeeds for `INT64`, `FLOAT64`, and `NUMERIC` but fails with `400 INVALID_ARGUMENT` on `BOOL`, `STRING`, `BYTES`, `DATE`, `DATETIME`, `TIME`, `TIMESTAMP`, and semi-structured/nested columns (verified live on `BOOL` and `STRING`).
    *   **Semi-structured and nested ("opaque") columns:** Value comparisons, `is_in`, and string methods on `JSON`, `GEOGRAPHY`, `ARRAY`, and `STRUCT` columns produce invalid SQL (verified live: `` `j_col` = 'x' `` and `` `g_col` = 'x' `` fail on Storage Read API). When users enable **load-as-storage extension mode** (`polars.register_extension_type(..., as_storage=True)` or `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage`), Polars represents `JSON` and `GEOGRAPHY` columns as `pl.String`, so string filters (`==`, `.str.contains()`) look like plain string predicates unless BigQuery's column type is preserved.
    *   **Float checks on invalid column types, incompatible temporal mixes, and non-boolean roots:** Calling `.is_nan()` on a `STRING` column fails with `400 INVALID_ARGUMENT` (verified live); mixing `DATE` or `DATETIME` with `TIMESTAMP` or `TIME` fails with `400 INVALID_ARGUMENT` on both Storage Read API and `jobs.query` (even though Polars 2.1.0 accepts `Date == Datetime(UTC)`), whereas BigQuery and Polars both allow implicit `DATE -> DATETIME` coercion; and non-`BOOL` root expressions (such as a bare `INT64` column or `STRING` expression) produce invalid `WHERE` clauses.

2. **Valid Polars queries silently drop rows (violating the superset invariant):**
    *   **`FLOAT64` `NaN` comparisons:** Polars defines a total order on floating-point values where `NaN` compares greater than every other float (including `+inf`) and `NaN == NaN` is `True`. BigQuery follows IEEE-754, where `NaN > c`, `NaN >= c`, `NaN == NaN`, and `1 < NaN` all evaluate to `FALSE`. For example, on `[1.0, 20.0, NaN, null]` in Polars 2.1.0, `pl.col("x") > 10.0` keeps `[20.0, nan]`, whereas plain BigQuery `x > 10.0` drops `nan`. Local filtering cannot recover rows BigQuery already filtered out.
    *   **`NUMERIC` vs. `FLOAT64` comparisons:** Polars casts `Decimal(38, 9)` to lossy `Float64` when comparing against a Python `float`, whereas BigQuery does not apply the same lossy `FLOAT64` rounding. Verified live on BigQuery and Polars 2.1.0: `NUMERIC '9007199254740993' = 9007199254740992.0` evaluates to `False` in BigQuery and `True` in Polars, so pushing that filter drops matching rows.
    *   **`ARRAY` null checks in `scan_query`:** Verified live on BigQuery: `SELECT 1 AS id, CAST(NULL AS ARRAY<INT64>) AS arr` materializes as an empty array `[]` when exported over Arrow (so local Polars `pl.col("arr").is_not_null()` keeps row `1`), whereas pushing `` |> WHERE (`arr` IS NOT NULL) `` evaluates against the intermediate SQL `NULL` and **drops row `1`**.

3. **Lack of visibility when filters stop pushing down:**
    *   Existing debug logs in the executors report only output bytes (`row_restriction_bytes`) or clause counts (`where_clauses`) without recording which type rule caused a filter to degrade to local evaluation. Operators investigating BigQuery scan-cost increases cannot see why a filter was rejected.

### Why a Minimal Rewrite-Free Pass First

An earlier prototype (~1,400 production lines) bundled schema-aware validation together with multiple SQL-lowering rewrites (AST expansion budgets, general 3-valued `FLOAT64` `NaN` comparison lowering, deferred `FillNullWithStrategy` lowering across 10 types, three new SQL literal emitters, and `INT64` `IS_NAN` constant lowering). Bundling everything increases review risk and mixes unrelated changes. Live BigQuery testing also showed that `INT64` `IS_NAN`/`IS_INF` works directly without rewriting (see [BigQuery and Polars 2.1.0 Verification Results](#bigquery-and-polars-210-verification-results)).

A rewrite-free validation pass fixes the `400 INVALID_ARGUMENT` and silent row-drop failures listed above (except the explicit-`schema=` load-as-storage case documented below) without adding SQL literal emitters or unused code.

## Goals

*   **No compiler-induced `400 INVALID_ARGUMENT` errors** on `scan_table` and `scan_query` when BigQuery column types are accurately known (all `schema=None` scans and explicit schemas using Arrow extension dtypes; see [Explicit `schema=` + Load-as-Storage Extension Mode Trust Boundary](#explicit-schema--load-as-storage-extension-mode-trust-boundary)) for integer bitwise `&`/`|`/`~`, non-numeric `fill_null(strategy="zero"|"one")`, opaque columns (`JSON`, `GEOGRAPHY`, `ARRAY`, `STRUCT`), incompatible temporal comparisons (`DATE`/`DATETIME` with `TIMESTAMP`/`TIME`), cross-type `is_in`, non-numeric float predicates, and non-`BOOL` filter roots.
*   **Preserve the superset invariant (no silent row loss)** relative to Polars 2.1.0 local filtering, including `FLOAT64` `NaN` comparisons, `NUMERIC` vs. `FLOAT64` comparisons, and `ARRAY` null checks in `scan_query`. Keep `is_exact=False` (where `is_exact=True` means the pushed SQL is semantically equivalent to the Polars filter, and `is_exact=False` means it is only a safe superset) so `scan_query` never pushes `LIMIT`/`OFFSET` past a degraded filter.
*   **Single scan-boundary column-type map (`bq_types`):** Compute `bq_types` once at the scan boundary with no extra BigQuery RPCs, preserving authoritative server `JSON` and `GEOGRAPHY` types on `schema=None` scans even under load-as-storage mode, and remove unused helpers in `core/types.py`.
*   **Preserve valid existing pushdown (with explicitly scoped narrowing):** Keep ingestion-time partition pruning (`_PARTITIONDATE`, `_PARTITIONTIME`), partial pushdown in `And` / De Morgan `Not(Or(...))` / boolean `when().then().otherwise()`, `IS NULL`/`IS NOT NULL` on `JSON`/`GEOGRAPHY`/`STRUCT`, `is_nan`/`is_inf`/`is_finite` on `FLOAT64` and `INT64`, numeric `fill_null(strategy="zero"|"one")`, implicit `DATE -> DATETIME` coercion in comparisons/`coalesce`/`fill_null`/`when`, `NUMERIC` `is_in` with integer lists, `(BOOL, NULL)` in `And`/`Or`, and direct `FLOAT64` `==`/`!=`/`<`/`<=` comparisons against non-`NaN`, non-null numeric literals. Intentionally narrowed shapes (documented under [Cost & Billing Economics](#non-functional-requirements)) are: `FLOAT64` `>`/`>=` literal comparisons (and flipped `<`/`<=`), two-sided `FLOAT64` comparisons, `FLOAT64`-vs-`INT64` column comparisons, `NUMERIC` vs. Python `float` literals, and `LazyFrame.drop_nulls()` on tables/queries containing `ARRAY` columns.
*   **No duplicated size guards or public API breaks:** Keep `Client.scan_table()` and `Client.scan_query()` signatures unchanged, and keep the 1 MB (`1_000_000`-byte) UTF-8 ceilings solely in `ReadApiExecutor` (`MAX_ROW_RESTRICTION_BYTES`) and `QueryExecutor` (`MAX_UNRESOLVED_SQL_BYTES`, passed via `max_sql_bytes`).
*   **Iterative execution and PII-safe diagnostics:** Match the compiler's iterative BFS traversal (handling trees deeper than Python's recursion limit) and emit one bounded, metadata-only `DEBUG` summary line per degraded predicate (IR operator name, reason code, `BQType`/tag names — never column names, literal values, row values, or raw SQL).
*   **Document the explicit-`schema=` load-as-storage boundary:** Update `Client.scan_table()` and `Client.scan_query()` docstrings in PR 1B to warn callers declaring scalar `JSON` or `GEOGRAPHY` as `pl.String()` under load-as-storage mode that explicit `schema=` skips server metadata discovery.
*   **Two-PR delivery with unit tests:** Split `bq_types` plumbing (PR 1A, no SQL behavior change) from type validation and executor wiring (PR 1B), verified by unit tests.

## Non-Goals

Canonical specifications for follow-up work live in [Future Improvements](#future-improvements).

Release-gating follow-up PRs (public release waits until these merge):

*   **Follow-up #1 — `FLOAT64` `NaN` comparison lowering** (restores `FLOAT64` `>`/`>=`, `NaN` literal, and column-to-column `FLOAT64` pushdown; see [Future Improvements](#future-improvements)).
*   **Follow-up #2 — Live BigQuery system tests & full pushdown documentation** (automated 14-type integration tests and updating [`docs/source/api/predicate-pushdown.md`](../source/api/predicate-pushdown.md)).

Deferred post-release (not release-gating):

*   **New literal emitters & non-numeric `FillNullWithStrategy` lowering:** `DecimalLiteral` (enables new pushdown for explicit `decimal.Decimal` literals; never pushed on `main`), `BytesLiteral`, `TimeLiteral`, and typed `FillNullWithStrategy` lowering (previously crashed BigQuery with `400 INVALID_ARGUMENT`, which PR 1B stops).
*   **Nested element/field pushdown:** `.list.*`, `.struct.*`, `IN UNNEST(arr_col)`, aggregates, or ordering.

Explicitly rejected:

*   **`INT64` `is_nan`/`is_inf`/`is_finite` constant lowering:** Unnecessary because BigQuery accepts `IS_NAN(INT64)` and `IS_INF(INT64)` with Polars 2.1.0 parity.
*   **Public `bq_types=` parameter on `Client.scan_table()` / `Client.scan_query()`**, mutating user-supplied `dtypes.JSON`/`GEOGRAPHY`, or disabling `STRING` pushdown process-wide under load-as-storage mode.
*   **Duplicating the 1 MB `row_restriction` byte cap** inside test-only helpers.

## Open Questions

None. Semantic and API questions were resolved via offline Polars 2.1.0 checks and live BigQuery probes (GCP project `bigframes-dev`, run 2026-12-02 and 2026-12-03). See [BigQuery and Polars 2.1.0 Verification Results](#bigquery-and-polars-210-verification-results).

## Critical User Journeys (CUJs)

*(Note: `Client.scan_query()` only pushes filters when `maintain_order=False`, because row-ordering guarantees bypass pipe-clause rewriting when `maintain_order=True`.)*

### CUJ 1: Filtering with integer bitwise operators or non-numeric `fill_null(strategy="zero"|"one")`

*   **Given:** A BigQuery table or query scanned via `client.scan_table()` or `client.scan_query(..., maintain_order=False)` containing `INT64`, `BOOL`, and `STRING` columns.
*   **When:** The user runs `.filter((pl.col("flags") & 1) == 1)` or `.filter(pl.col("label").fill_null(strategy="zero") == "")`.
*   **Then:** The invalid sub-expression degrades to `Unsupported()` instead of emitting `` (`flags` AND 1) `` or `` IFNULL(`label`, 0) ``. BigQuery executes without a `400 INVALID_ARGUMENT` error, returns a valid superset of rows, and Polars evaluates the exact filter locally.

### CUJ 2: Filtering on `FLOAT64` columns with `NaN` values or `NUMERIC` columns with floats

*   **Given:** A BigQuery table containing a `FLOAT64` column `price` with `[1.0, 20.0, NaN, NULL]` and a `NUMERIC` column `amount` with `[9007199254740993.000000000]`.
*   **When:** The user evaluates:
    1. `.filter(pl.col("price") < 10.0)` or `.filter(pl.col("price") == 10.0)` or `.filter(pl.col("price") != 10.0)`
    2. `.filter(pl.col("price") > 10.0)` or `.filter(pl.col("price") > pl.col("other_price"))`
    3. `.filter(pl.col("amount") == float(2**53))`
*   **Then:** Case (1) pushes down plain SQL (`is_exact=True`) matching Polars. Cases (2) and (3) degrade to local Polars evaluation (`is_exact=False`, withholding any downstream `LIMIT` pushdown in `scan_query`), so neither `NaN` rows nor `9007199254740993` are dropped.

### CUJ 3: Filtering on `JSON`, `GEOGRAPHY`, `STRUCT`, and `ARRAY` columns (including load-as-storage mode)

*   **Given:** A user scans a BigQuery table or query with `schema=None` (metadata or dry-run discovery), optionally with `polars.register_extension_type("google:sqlType:json", as_storage=True)` so `payload` loads as `pl.String`.
*   **When:** The user filters with `pl.col("payload").str.contains("foo")`, `pl.col("payload").is_not_null()`, `pl.col("geo").is_null()`, `pl.col("meta_struct").is_not_null()`, or `pl.col("tags_arr").is_not_null()`.
*   **Then:** `payload.str.contains("foo")` degrades to local evaluation because authoritative server metadata recorded `payload` as `BQType.JSON` (no `400` error). Null checks on `payload`, `geo`, and `meta_struct` push down as `IS NULL`/`IS NOT NULL`. `tags_arr.is_not_null()` degrades to local evaluation so `CAST(NULL AS ARRAY<T>)` rows in `scan_query` (materialized as `[]` in Arrow) are preserved.

### CUJ 4: Partial pushdown and ingestion-time partition pruning

*   **Given:** An ingestion-time daily-partitioned table scanned via `client.scan_table()` with `_PARTITIONDATE` (`DATE`) and a `JSON` column `payload`.
*   **When:** The user runs `.filter((pl.col("_PARTITIONDATE") == date(2026, 1, 1)) & (pl.col("payload") == "{}"))`.
*   **Then:** The `JSON` equality degrades to `Unsupported()`, while `_PARTITIONDATE` (recorded in authoritative `bq_types` as `BQType.DATE`) still pushes down as `` (`_PARTITIONDATE` = DATE(TIMESTAMP_SECONDS(20454 * 86400))) `` with `is_exact=False`, preserving partition pruning and local evaluation.

### CUJ 5: Explicit `schema=` under load-as-storage extension mode

*   **Given:** A user calls `client.scan_table(..., schema={"payload": pl.String()})` with `as_storage=True` to skip the `tables.get` metadata call on a table whose `payload` column has BigQuery type `JSON`.
*   **When:** The user consults the `scan_table` or `scan_query` docstring.
*   **Then:** The docstring warns that passing `pl.String()` for scalar `JSON` or `GEOGRAPHY` skips authoritative metadata and treats the column as `STRING` during filter pushdown, directing the user to omit `schema=`, opt out of load-as-storage mode to use default/registered Arrow extension dtypes, or (for `scan_query`) convert in SQL (`TO_JSON_STRING(col)` for `JSON`, `ST_ASTEXT(col)` or `ST_ASGEOJSON(col)` for `GEOGRAPHY`) or keep `maintain_order=True`.

### CUJ 6: Diagnosing unexpected pushdown fallback

*   **Given:** An operator investigates increased BigQuery bytes scanned after adding a filter and enables `DEBUG` logging on `polars_bigquery`.
*   **When:** The scan compiles and executes the filter.
*   **Then:** A single bounded, metadata-only `DEBUG` summary from `polars_bigquery.core.compiler.datatypes` reports aggregated counts of `(node_class, reason_code, tags)` (for example, `type_mismatch`, `opaque_type`, `float64_comparison`, `unknown_column`, or `non_bool_root`) without logging SQL text, column names, column values, or literal arguments.

## Technical Plan (Architecture)

*(All relative module paths below live under `py-polars-bigquery/polars_bigquery/`; test paths live under `py-polars-bigquery/tests/`.)*

The design adds two layers without changing public `Client` signatures:

1. **BigQuery column-type provenance (PR 1A):** Compute a frozen `Mapping[str, BQType]` once at the scan boundary (`core/schema.py` for authoritative server-discovered schemas; `core/types.py` for explicit user schemas), attach it to `TableScan` and `QueryScan` in `core/plan.py`, and remove unused helpers in `core/types.py`.
2. **Rewrite-free iterative validation pass (PR 1B):** Insert `validate_ir_types(root, *, bq_types)` in a new module `core/compiler/datatypes.py` between `json_to_ir` and `rewrite_ir`, guard post-rewrite `(NULL, NULL)` pairs in `core/compiler/sql/boolean.py`, require keyword-only `bq_types` on internal compiler entry points, and pass `source.bq_types` from `ReadApiExecutor` and `QueryExecutor`.

### End-to-End Pipeline

```mermaid
flowchart LR
    PolarsExpr["Polars pl.Expr"] --> Serialize["meta.serialize (JSON)"]
    Serialize --> Parse["Stage 1: json_to_ir (parser/)"]
    BQTypes["bq_types: Mapping[str, BQType]"] --> TypeCheck
    Parse --> TypeCheck["Stage 2 (NEW): validate_ir_types (datatypes.py)"]
    TypeCheck --> Rewrite["Stage 3: rewrite_ir (rewriter/)"]
    Rewrite --> SQL["Stage 4: compile_ir_conjuncts_to_sql (sql/)"]
    SQL --> Exec["Stage 5: Executors (read_api.py / query.py) + 1 MB length guard"]
    Exec --> Local["Local Polars residual filter (always re-applied)"]
```

| Stage | Module | Traversal | Input -> Output | Failure / Guardrail Invariant |
| :--- | :--- | :--- | :--- | :--- |
| 1. Parse | `core/compiler/parser/` | Iterative BFS | Polars JSON `dict` -> `ir.Expr` | Caps input at `MAX_AST_NODES = 10_000`; range-checks `INT64` literals `[-(2**63), 2**63 - 1]`, dates, timestamps, and `ListLiteral` bounds. Unknown ops become `Unsupported()`. |
| 2. Validate (new) | `core/compiler/datatypes.py` | Iterative reverse-BFS (`_traversal.py`) | `(ir.Expr, bq_types)` -> `ir.Expr` | Never synthesizes new operators or rewrites SQL. Skips descendants of pre-existing `Unsupported`. Replaces invalid/unsafe nodes with bare `Unsupported()` (`operands=()`). Enforces `BQType.BOOL` at the root. |
| 3. Rewrite | `core/compiler/rewriter/` | Iterative BFS | `ir.Expr` -> `ir.Expr` | Runs `rewrite_boolean_when`, `rewrite_boolean_literals`, `rewrite_when`, and `rewrite_de_morgan`. Preserves partial pushdown on `Unsupported()` children kept by Stage 2. |
| 4. Emit SQL | `core/compiler/sql/` | Iterative reverse-BFS + explicit `And` stack | `ir.Expr` -> `(tuple[str, ...], is_exact)` | Drops bare `NullLiteral` roots (`is_exact=False`), all-`NULL` `Ternary`/`When` trees, and post-rewrite `(NULL, NULL)` / bare-`NULL` `And`/`Or` results (`sql/boolean.py`). Rejects inexact children inside non-monotone operators (`Not`, comparisons, `Ternary`, `When`, `IsIn`). |
| 5. Execute | `core/executors/read_api.py`, `core/executors/query.py` | `O(K log K)` max-heap pruning | `PlanNode` -> Arrow stream -> local Polars residual plan | Sole owner of the `1_000_000`-byte UTF-8 ceilings: `MAX_ROW_RESTRICTION_BYTES` (`ReadApiExecutor`) and `MAX_UNRESOLVED_SQL_BYTES` (`QueryExecutor`, parameter `max_sql_bytes`). `QueryExecutor` sets `partial_filter_barrier = True` whenever `is_exact=False` to block post-filter `LIMIT`/`OFFSET` pushdown. |

### `bq_types` Provenance (PR 1A)

The existing `BQType` enum ([`core/types.py:39-65`](../../py-polars-bigquery/polars_bigquery/core/types.py#L39-L65)) defines a closed set of **14 supported BigQuery types**:
*   **10 scalar types:** `BOOL`, `INT64`, `FLOAT64`, `NUMERIC`, `STRING`, `BYTES`, `DATE`, `DATETIME`, `TIME`, `TIMESTAMP`.
*   **4 opaque types (`OPAQUE_BQ_TYPES`, already defined in `core/types.py:58-65`):** `JSON`, `GEOGRAPHY`, `ARRAY`, `STRUCT`. *(Unsupported BigQuery types such as `BIGNUMERIC`, `INTERVAL`, and `RANGE` are excluded from `BQType`.)*

```mermaid
flowchart TD
    subgraph Discovery["Server Metadata Discovery (schema=None)"]
        TGet["tables.get REST JSON (scan_table)"] --> ESM["extract_schema_metadata() - (DataType, BQType) + _PARTITIONDATE/_PARTITIONTIME"]
        DryRun["jobs.query dry-run fields (scan_query)"] --> ESF["extract_schema_from_fields() - (DataType, BQType)"]
    end

    subgraph Explicit["Explicit User Schema (schema={...})"]
        UserSchema["User pl.Schema / Mapping"] --> Norm["Schema normalization"]
        Norm --> Helper["polars_schema_to_bq_types() (core/types.py)"]
    end

    ESM --> TS["TableScan(table_ref, schema, bq_types)"]
    ESF --> QS["QueryScan(raw_query, columns, ..., bq_types=...)"]
    Helper --> TS
    Helper --> QS
    TS --> RAE["ReadApiExecutor"]
    QS --> QE["QueryExecutor"]
    RAE --> Comp["compiler.compile_predicate(expr, bq_types=source.bq_types)"]
    QE --> Comp
```

| Scan Path | Schema Source | Extra RPCs | `JSON` / `GEOGRAPHY` under load-as-storage mode | Unmapped / Skipped Columns |
| :--- | :--- | :--- | :--- | :--- |
| `scan_table(schema=None)` | `tables.get` REST metadata via `extract_schema_metadata()` | 0 | Authoritative `BQType.JSON` / `BQType.GEOGRAPHY` preserved even when Polars dtype is `pl.String`. `mode="REPEATED"` yields `BQType.ARRAY`. | Unsupported fields are omitted from both `polars_schema` and `bq_types` (matching existing warning/skip behavior). |
| `scan_query(schema=None)` | `jobs.query` dry-run `bigquerySchema.fields` via `extract_schema_from_fields()` | 0 | Authoritative `BQType.JSON` / `BQType.GEOGRAPHY` preserved even when Polars dtype is `pl.String`. `mode="REPEATED"` yields `BQType.ARRAY`. | Raises `UnsupportedTypeError` (existing strict behavior; no skipping). |
| `scan_table(schema=...)` | Explicit user `schema` via `polars_schema_to_bq_types()` | 0 | Default / registered Arrow extensions (`polars_bigquery.dtypes.JSON`/`GEOGRAPHY`) map to `BQType.JSON`/`BQType.GEOGRAPHY`. Scalar `pl.String()` maps to `BQType.STRING` (see [trust boundary below](#explicit-schema--load-as-storage-extension-mode-trust-boundary)). `pl.List(pl.String())` maps to `BQType.ARRAY`. | Columns where `polars_dtype_to_bq_type(dtype)` returns `None` (for example, `pl.Categorical`, `pl.Duration`, `pl.Decimal(38, 2)`, unknown extensions) are omitted from `bq_types` and fail closed to `Unsupported()`. |
| `scan_query(schema=...)` | Explicit user `schema` via `polars_schema_to_bq_types()` | 0 | Same as `scan_table(schema=...)`. | Same as `scan_table(schema=...)`. |

#### Single-Pass Server Extraction (`core/schema.py`)

Extract `(DataType, BQType)` in one pass over each REST `TableFieldSchema` so Polars and BigQuery type tables cannot diverge:

*   Check `mode == "REPEATED"` **first** so `ARRAY<JSON>`, `ARRAY<GEOGRAPHY>`, and repeated scalars/structs map to `BQType.ARRAY` (while preserving the outer Arrow extension wrapping built for repeated `JSON`/`GEOGRAPHY` in `DataType`).
*   Attach a frozen `bq_types: Mapping[str, BQType]` to `ExtractedSchema`, including `"_PARTITIONDATE": BQType.DATE` and `"_PARTITIONTIME": BQType.TIMESTAMP` under the existing physical- and skipped-column collision checks.
*   Expose `extract_schema_from_fields(...) -> ExtractedSchema` for `scan_query(schema=None)`, retaining `extract_polars_schema_from_fields(...) -> pl.Schema` as a one-line wrapper for existing callers.

#### Explicit-Schema Conversion & Unused-Helper Removal (`core/types.py`)

*   Add `polars_schema_to_bq_types(schema: pl.Schema) -> dict[str, BQType]`, delegating each column to [`polars_dtype_to_bq_type`](../../py-polars-bigquery/polars_bigquery/core/types.py#L256-L297) and omitting `None` entries.
    *   *Mapping contract summary:* `polars_dtype_to_bq_type` maps signed/unsigned integer types up to `Int128`/`UInt64` to `INT64` (BigQuery exports signed `INT64`, and integer literals are bounds-checked to `[-(2**63), 2**63 - 1]` during parsing), `Decimal(p, s)` to `NUMERIC` only when `p <= 38`, `0 <= s <= 9`, `s <= p`, and `p - s <= 29` (which is why `Decimal(38, 2)` returns `None`, `38 - 2 = 36 > 29`, whereas `Decimal(9, 9)` is mapped), timezone-naive `Datetime` to `DATETIME`, timezone-aware `Datetime` to `TIMESTAMP`, and `JSON`/`GEOGRAPHY` extension types (both scalar `String` and repeated `List(String)` storage) to `JSON`/`GEOGRAPHY`/`ARRAY`.
*   Remove unused helpers to establish `Mapping[str, BQType]` as the sole compiler contract: `polars_datetime_time_unit`, `polars_decimal_supports_one`, and the unused `bq_type` keyword parameter on `column_width_rank` (used to pick the narrowest column for 0-column fallback projections; `pl.String`, `JSON`, and `GEOGRAPHY` share the same width rank).
*   *(Note: `TimestampUnit.NANOSECONDS` in `ir/temporal.py`, `parser/temporal.py`, and `sql/temporal.py` remains used for nanosecond timestamp literals on whole-microsecond boundaries and is unchanged.)*

#### Explicit `schema=` + Load-as-Storage Extension Mode Trust Boundary

Polars `pl.Schema` has no per-column custom metadata dictionary. In load-as-storage mode (`as_storage=True` or `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage`), Arrow streams yield `pl.String` for scalar `JSON` and `GEOGRAPHY` columns, so passing `polars_bigquery.dtypes.JSON` while load-as-storage mode is active mismatches the returned Arrow batches. If a user passes an explicit `schema={"payload": pl.String()}` to skip server metadata RPCs, the client cannot tell `payload` apart from a native `STRING` column (`polars_dtype_to_bq_type(pl.String()) == BQType.STRING`), and string/comparison filters on `payload` will push down and fail in BigQuery with `400 INVALID_ARGUMENT`.

The `scan_table` and `scan_query` docstrings document this boundary alongside existing load-as-storage guidance, advising callers who filter on scalar `JSON` or `GEOGRAPHY` columns to do one of:
*   Omit `schema=` so authoritative BigQuery metadata is discovered automatically.
*   Opt out of load-as-storage mode and use default or registered Arrow extension dtypes (`polars_bigquery.dtypes.JSON` / `GEOGRAPHY`).
*   For `scan_query`, convert the column to `STRING` in SQL (`TO_JSON_STRING(col)` for `JSON`, `ST_ASTEXT(col)` or `ST_ASGEOJSON(col)` for `GEOGRAPHY`), or keep `maintain_order=True` to skip filter pushdown.

(`ARRAY<JSON>` and `ARRAY<GEOGRAPHY>` remain protected under load-as-storage mode because `pl.List(pl.String())` maps to `BQType.ARRAY`.)

### PlanNode, Compiler, and Executor Contracts (PR 1A & PR 1B)

`core/plan.py` changes ship in **PR 1A**; compiler entry points and executor wiring ship in **PR 1B**. Concrete helper signatures and dataclass mechanics live in the [Detailed Implementation Plan](#detailed-implementation-plan).

#### Plan Nodes (`core/plan.py` — PR 1A)

Both leaf scan nodes store a validated, immutable `Mapping[str, BQType]`. Validation rejects non-`Mapping` values, non-`str` keys, and non-`BQType` values with `TypeError`, rejects unknown column keys with `ValueError`, and allows **strict subsets** of the scan's columns (so unmapped explicit-schema Polars dtypes omit entries and fail closed).

*   **`TableScan`:** Retains `schema: pl.Schema` (required for 0-column fallback leaf selection). Adds optional `bq_types: Mapping[str, BQType] | None = None`: when `None`, auto-derives and freezes `bq_types` from `schema`; when supplied (including explicit `{}`), validates and freezes the supplied mapping. Existing `TableScan(table_ref, schema)` callers keep working while `scan_table(schema=None)` passes authoritative REST `bq_types`.
*   **`QueryScan`:** Internal plan node (not exported from `polars_bigquery.__init__`). Does **not** add `schema: pl.Schema` (unused by `QueryExecutor`). Adds **required keyword-only** `bq_types: Mapping[str, BQType]` (no default, leveraging Python `>= 3.11` `kw_only=True`), eliminating silent full-table-scan regressions if an internal caller forgets to supply column types. Preserves `QueryScan` hashability using order-insensitive hashing over `bq_types` items.

#### Internal Compiler Entry Points (`core/compiler/` — PR 1B)

For schema information, every internal compiler entry point requires keyword-only `bq_types: Mapping[str, BQType]` (never `pl.Schema`, never optional):

```python
def validate_ir_types(root: Expr, *, bq_types: Mapping[str, BQType]) -> Expr: ...
def _json_expr_to_compiled_predicate(
    expr_json: dict[str, Any], *, bq_types: Mapping[str, BQType]
) -> CompiledPredicate: ...
def compile_predicate(
    predicate: pl.Expr, *, bq_types: Mapping[str, BQType]
) -> CompiledPredicate: ...
```

Both `compile_predicate` (before serialization, outside its fallback `try`/`except`) and `validate_ir_types` validate `isinstance(bq_types, Mapping)` raising `TypeError`, and `validate_ir_types` checks `isinstance(bq_type, BQType)` on each referenced `Column` in `O(1)` time. The unused production wrapper `predicate_to_row_restriction` (zero production callers) moves into `test_predicates.py` as a local test helper.

#### Executor Wiring (`core/executors/` — PR 1B)

*   `compile_read_api_plan` and `compile_query_plan` pass `bq_types=source.bq_types` into `compiler.compile_predicate(...)`.
*   Neither `CompiledReadApiPlan` nor `CompiledQueryPlan` gains new fields: `QueryExecutor` already uses per-filter `compiled_pred.is_exact` to set `partial_filter_barrier = True`, and `ReadApiExecutor` uses local `has_filter` for single-stream slice hints. Both executors' existing single-line `DEBUG` summaries remain unchanged.

### Validation Pass Design (`core/compiler/datatypes.py` — PR 1B)

#### BigQuery and Polars 2.1.0 Verification Results

Rules below were verified against Polars `2.1.0` and live BigQuery probes (`bigframes-dev`, 2026-12-02 and 2026-12-03; ephemeral schemas dropped after each run) on both Storage Read API `row_restriction` and `jobs.query` pipe `|> WHERE`:

| Check | Live BigQuery Result (Storage Read API & `jobs.query`) | Polars 2.1.0 Result | Rule |
| :--- | :--- | :--- | :--- |
| `SELECT 1, CAST(NULL AS ARRAY<INT64>) AS arr` + `\|> WHERE (arr IS NOT NULL)` | Arrow exports `[]`; `\|> WHERE arr IS NOT NULL` drops row `1`. | Local `arr.is_not_null()` keeps row `1` (`[]`). | Degrade `BQType.ARRAY` on **all** operators, including `IsNull`/`IsNotNull`. |
| `JSON`, `GEOGRAPHY`, `STRUCT` with `IS NULL` / `IS NOT NULL` | Succeeded on both backends; separates SQL `NULL` from JSON `'null'` and `STRUCT(NULL, NULL)`. `j_col = 'x'` and `g_col = 'x'` fail with `400`. | Matches. | Allow `IsNull`/`IsNotNull` on `JSON`, `GEOGRAPHY`, `STRUCT`; degrade all other operators. |
| `IS_NAN(int_col)` and `IS_INF(int_col)` | Succeeded on both backends via `INT64 -> FLOAT64` coercion (`NULL -> NULL`). `IS_NAN(s_col)` returns `400`. | `Int64.is_nan()`/`is_infinite()` -> `[False, None]`; `Decimal`/`String` raise `InvalidOperationError`. | Allow `{FLOAT64, INT64}` on `IsNan`/`IsNotNan`/`IsInfinite`/`IsFinite`; degrade all other types. |
| `INT64` vs. `FLOAT64` at `2**53` (`9007199254740993 = 9007199254740992.0`) | `True` on both backends (`>` is `False`). | `True` (`>` is `False`). | Allow `{INT64, FLOAT64} -> FLOAT64` implicit cast on comparisons, `Coalesce`, `FillNull`, and `Ternary`; emit plain SQL when neither side can be `NaN`. |
| `NUMERIC` vs. `FLOAT64` at `2**53` (`NUMERIC '9007199254740993' = 9007199254740992.0`) | `False` in BigQuery. | `True` in Polars (lossy `Decimal -> Float64`). | Degrade `NUMERIC` + `FLOAT64` on all operators. |
| `DATE` vs. `DATETIME` (`dt >= DATE(...)`, `d = dt`, `COALESCE`, `IFNULL`, `IF`, `CASE WHEN`) | All succeeded on both backends, implicitly coercing `DATE` to `DATETIME` (`00:00:00`), returning identical rows. | Matches (`Date` widens to `Datetime`). `dt.is_in([date])` raises `InvalidOperationError`. | Keep `BQType.DATE` and `BQType.DATETIME` separate with no general type merge. Opt into `DATE -> DATETIME` implicit casting explicitly per verified operator (`Eq`..`LtEq`, `Coalesce`, `FillNull`, `Ternary`); keep `IsIn` same-type. |
| `DATE`/`DATETIME` vs. `TIMESTAMP`/`TIME` (`d = ts`, `dt = ts`, `d = t`, `dt = t`) | All fail with `400 INVALID_ARGUMENT` (`No matching signature`) on both backends. | `dt == datetime(utc)` raises `SchemaError`; `d == datetime(utc)` returns `Boolean`. | Degrade all temporal mixes other than `{DATE, DATETIME}`. |
| `FLOAT64` vs. non-`NaN` non-null literal `c` | `NaN == c`: `False`; `NaN != c`: `True`; `NaN < c`: `False`; `NaN <= c`: `False`; `NaN > c`: `False`; `NaN >= c`: `False`; `1 < NaN`: `False`. | `NaN == c`: `False`; `NaN != c`: `True`; `NaN < c`: `False`; `NaN <= c`: `False`; `NaN > c`: `True`; `NaN >= c`: `True`; `1 < NaN`: `True`. | Plain SQL for `x == c`, `x != c`, `x < c`, `x <= c` (and flipped `c == x`, `c != x`, `c > x`, `c >= x`) where `c` is non-`NaN` `IntLiteral`/`FloatLiteral`. Degrade `x > c`, `x >= c`, `c < x`, `c <= x`, direct `NaN` literals, and non-literal `FLOAT64` comparisons. |
| `CAST('nan' / 'inf' / '-inf' AS FLOAT64)` (`IS_NAN`, `IFNULL(i, nan) = 5.0`, `COALESCE(i, nan) IS NULL`, `f op ±inf`) | All succeeded on both backends: `IS_NAN(nan)` -> all rows, `IFNULL(i, nan) = 5.0` -> `[1]`, `COALESCE(i, nan) IS NULL` -> `[]`, `f < / <= / = inf` & `f != -inf` match; `f > -inf` drops `NaN` row. | Matches all except `f > -inf` (keeps `NaN` row, already degraded by `>` rule). *(Note: Polars 2.1.0 serializes scalar `nan`/`±inf` as JSON `null`, so this governs direct IR/JSON inputs and future Polars versions.)* | Preserve `FloatLiteral(nan)` leaf as `FLOAT64` with `can_be_nan=True`; degrade direct `FloatLiteral(nan)` in comparisons and `ListLiteral` elements. Allow `±inf` as non-`NaN` numeric literals under the 4-case rule. |
| `f_col < i_col` and `f_col != i_col` (with `row=(NaN, NULL)`) | Both succeeded on both backends (`row 2` dropped in both). | Matches. | Intentionally deferred to Follow-up #1 to keep PR 1B's literal-only rule narrow. |
| `IFNULL(col, 0) = 0` (`fill_null(strategy="zero"\|"one")`) | `INT64`, `NUMERIC`, and `FLOAT64` succeed; `BOOL` and `STRING` fail with `400`. | Numeric fills `0`/`1`; `Boolean` fills `False`/`True`; `String`/`Binary` fills `""`/`b""` (`zero`) and raises `InvalidOperationError` (`one`); temporal fills epoch + `0`/`1` unit. | Allow `INT64`, `FLOAT64`, `NUMERIC`; degrade all non-numeric types. *(Explicit `Decimal(p, s)` with `p == s` cannot represent `1` and fails locally in Polars with `ComputeError`.)* |
| `IsIn` across numeric types | `n_col IN (1, 2)` succeeds on Storage Read API; `NaN IN (1.0, 2.0)` is `False`. | `Decimal.is_in([1, 2])` succeeds; `Float64.is_in([1, 2])`, `Int64.is_in([1.0, 2.0])`, and `Decimal.is_in([1.0])` raise `InvalidOperationError`. | Exact non-opaque `lhs_type == elem_type` **plus** `NUMERIC` LHS with `INT64` list elements. Degrade all other mixes and opaque LHS. |
| `(BOOL & NULL)` / `(BOOL \| NULL)` and `(NULL OR NULL)` / `((NULL AND NULL) IS NULL)` | `TRUE AND NULL`=`NULL`, `FALSE AND NULL`=`FALSE`; `(NULL OR NULL)` returns `[]` and `((NULL AND NULL) IS NULL)` returns all rows (no `400`). | `[True, False, None] & None` -> `[None, False, None]`; `.is_null()` -> `[True, False, True]`. Bool-typed `((True & None) \| (True & None))` yields all-`None`. | Allow `(BOOL, NULL)` and `(NULL, BOOL)` in `And`/`Or`; degrade `(NULL, NULL)` and concrete non-`BOOL`. Also guard post-rewrite `(NULL, NULL)` in `sql/boolean.py`. |

#### Three Node Type Tags

Each evaluated IR node carries a validated expression, a type tag from **three tag categories**, a `has_unsupported` flag (`True` if the expression is `Unsupported()` or retains an `Unsupported()` descendant), and a `can_be_nan` flag (`True` if the tag is `BQType.FLOAT64` and the value may evaluate to `NaN`):

1. **Concrete `BQType`** (any of the 14 enum values in `core/types.py`): values with a known BigQuery type. Inline `ListLiteral` nodes are tagged `BQType.ARRAY` so every non-`IsIn` operator rejects them as a concrete opaque type.
2. **`_SpecialTag.NULL` (`NULL`):** untyped `NullLiteral` (or a `Ternary` whose output branches are all `NULL`), adapting to a sibling branch's concrete type.
3. **`_SpecialTag.UNSUPPORTED` (`UNSUPPORTED`):** a subtree replaced with bare `Unsupported()` (`operands=()`), pruning dead subtrees so they do not count toward `rewrite_boolean_when`'s node budget, while staying distinct from a concrete wrong `BQType` so partial pushdown survives inside `And`, `Or`, and boolean `Ternary`.

#### Per-Operator Implicit-Cast Rules (`_resolve_implicit_cast`)

`_resolve_implicit_cast` does **not** perform any global cross-type merges (distinct types such as `DATE` and `DATETIME` are never merged in general). Given two tags and an operator's **required** `implicit_casts` mapping:

*   Either operand in `OPAQUE_BQ_TYPES` -> `None` (even when `left is right`, so `ARRAY + ARRAY` and `STRUCT + STRUCT` never match).
*   Equal non-opaque types (`left is right`) -> `left`.
*   `(left, right)` present in the operator's `implicit_casts` mapping -> mapped target `BQType`.
*   All other pairs (including `{NUMERIC, FLOAT64}`, any temporal pair involving `TIMESTAMP` or `TIME`, `BOOL` + `INT64`, `STRING` + `BYTES`) -> `None`.

Multi-operand resolution (`_resolve_implicit_casts`) returns `None` for empty inputs, initializes from `_resolve_implicit_cast(tags[0], tags[0], implicit_casts=implicit_casts)` (so a single opaque operand such as `Coalesce(json_col)` returns `None`), and folds left-to-right short-circuiting on `None`.

Operators choose between **two** explicit implicit-cast tables (required keyword-only argument, so future operators such as arithmetic cannot silently inherit `DATE -> DATETIME` casts):

| Cast Table | Operators | Allowed Implicit Casts (Beyond Equal Non-Opaque Types) | Symmetry / Associativity |
| :--- | :--- | :--- | :--- |
| **Common supertype** (`_COMMON_SUPERTYPE_CASTS`) | `Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq`, `Coalesce`, `FillNull`, `Ternary` (Case 6) | `{INT64, FLOAT64} -> FLOAT64`, `{INT64, NUMERIC} -> NUMERIC`, `{DATE, DATETIME} -> DATETIME` | Symmetric, associative (`{INT64, FLOAT64, NUMERIC} -> None`) |
| **`IsIn` membership** (`_IS_IN_IMPLICIT_CASTS`) | `IsIn` | `(NUMERIC, INT64) -> NUMERIC` only *(no `DATE`/`DATETIME`, no `INT64`/`FLOAT64`)* | Asymmetric (LHS `NUMERIC`, list elements `INT64`) |

#### Complete Validation Matrix (All 35 Concrete `ir.Expr` Subclasses)

Every concrete leaf subclass of `ir.Expr` has an explicit handler; any unrecognized subclass fails closed to `Unsupported()`. Exact degradation reason codes and check precedence are listed in the [Detailed Implementation Plan](#detailed-implementation-plan).

| Category | Concrete IR Subclasses (35 total) | Validation Rule | Resulting Tag & Flags |
| :--- | :--- | :--- | :--- |
| **Unsupported** (1) | `Unsupported` | Silently normalize to bare `Unsupported()` (`operands=()`), skipping descendant traversal. | `UNSUPPORTED`, `has_unsupported=True` |
| **Column** (1) | `Column` | Case-sensitive lookup in `bq_types` (raising `TypeError` on non-`BQType` values). Degrade if missing. | `bq_type`, `can_be_nan=(bq_type is FLOAT64)` |
| **Null literal** (1) | `NullLiteral` | Valid leaf; parent operators control where `NULL` is permitted. | `NULL` |
| **Scalar literals** (6) | `BoolLiteral`, `IntLiteral`, `FloatLiteral`, `StringLiteral`, `DateLiteral`, `TimestampLiteral` | Map to `BOOL`, `INT64`, `FLOAT64`, `STRING`, `DATE`; `TimestampLiteral` maps to `DATETIME` when timezone-naive (`tz is None`), else `TIMESTAMP`. | `bq_type`, `can_be_nan=(FloatLiteral and NaN)` |
| **List literal** (1) | `ListLiteral` | Tag as `BQType.ARRAY` so all non-`IsIn` operators reject it as a concrete opaque type. Element checks run inside `IsIn`. | `BQType.ARRAY` |
| **Logical binary** (2) | `And`, `Or` | Degrade if either child is a concrete `BQType` other than `BOOL` (blocks integer `&`/`\|` and `True \| int_col`). Require at least one child to be `BOOL` (degrading `(UNSUPPORTED, UNSUPPORTED)`, `(NULL, NULL)`, and `(UNSUPPORTED, NULL)`). Keep `(BOOL, BOOL)`, `(BOOL, UNSUPPORTED)`, and `(BOOL, NULL)`. | `BOOL`, `has_unsupported=(left or right)` |
| **Logical unary** (1) | `Not` | Require child tag `BOOL` (keeps `Or(BOOL, Unsupported)` for De Morgan splitting; `sql/base.py` still drops `Not(And(..., Unsupported))`). Degrade non-`BOOL` (blocks integer `~`), `NULL`, and bare `UNSUPPORTED`. | `BOOL`, `has_unsupported=child` |
| **Null checks** (2) | `IsNull`, `IsNotNull` | Require concrete `BQType`, no `Unsupported` descendant, and tag not `ARRAY` (allows 10 scalars + `JSON`, `GEOGRAPHY`, `STRUCT`; degrades `ARRAY`, `ListLiteral`, `NULL`, `UNSUPPORTED`). | `BOOL` |
| **Coalesce / FillNull** (2) | `Coalesce`, `FillNull` | Require non-empty operands, all concrete `BQType`, no `Unsupported` descendant, and valid `_resolve_implicit_casts` with `_COMMON_SUPERTYPE_CASTS` (rejects `OPAQUE_BQ_TYPES` including 1-operand `Coalesce(json_col)`). | `resolved`, `can_be_nan=any(child)` |
| **Ternary** (1) | `Ternary` | See the [6-case rule below](#ternarypred-truthy-falsy-6-case-rule). | See rule below |
| **Multi-branch When** (1) | `When` | Unreachable at Stage 2 (synthesized only in Stage 3 by `rewrite_when`). Fail closed to `Unsupported()`. | `UNSUPPORTED`, `has_unsupported=True` |
| **Comparisons** (6) | `Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq` | Require both sides concrete `BQType`, no `Unsupported` descendant, non-opaque, and valid `_resolve_implicit_cast` with `_COMMON_SUPERTYPE_CASTS`. If `resolved` is not `FLOAT64`, accept. If `FLOAT64`, degrade direct `FloatLiteral(nan)` operands and apply the [4-case rule below](#rewrite-free-float64-comparison-4-case-rule). | `BOOL` |
| **Membership** (1) | `IsIn` | Require LHS concrete non-opaque `BQType` with no `Unsupported` descendant, and RHS is a `ListLiteral` (rejecting `ARRAY` columns). Require the list to be non-empty and homogeneous, with every element a non-null, non-`NaN`, non-opaque scalar. Check `_resolve_implicit_cast(lhs_type, elem_type, implicit_casts=_IS_IN_IMPLICIT_CASTS)` (`(NUMERIC, INT64)` only). | `BOOL` |
| **Float predicates** (4) | `IsNan`, `IsNotNan`, `IsInfinite`, `IsFinite` | Require no `Unsupported` descendant and child tag in `{FLOAT64, INT64}`. | `BOOL` |
| **Unary string ops** (2) | `Uppercase`, `Lowercase` | Require no `Unsupported` descendant and child tag `STRING`. | `STRING` |
| **Binary string ops** (3) | `StartsWith`, `EndsWith`, `Contains` | Require both children have no `Unsupported` descendant and tag `STRING`. | `BOOL` |

#### `Ternary(pred, truthy, falsy)` 6-Case Rule

Compute `any_unsup = pred.has_unsupported or truthy.has_unsupported or falsy.has_unsupported` once so `has_unsupported` on nested `NULL`-tagged branches is never lost. First require `pred.tag` in `{BQType.BOOL, UNSUPPORTED}` (degrading `NULL`, opaque, or concrete non-`BOOL` predicates). Then check `(truthy.tag, falsy.tag)`:

| Case | Branch Tags `(truthy, falsy)` | Outcome |
| :--- | :--- | :--- |
| 1 | Either branch in `OPAQUE_BQ_TYPES` (including `ListLiteral`) | Degrade (`opaque_type`). |
| 2 | Both branches `UNSUPPORTED` | Degrade (`unsupported_children`). |
| 3 | Both branches `NULL` | Keep `Ternary` with `tag=NULL`, `has_unsupported=any_unsup`. |
| 4 | One `UNSUPPORTED`, the other `BOOL` or `NULL` | Keep `Ternary` with `tag=BOOL`, `has_unsupported=True`. *(In Polars, `pl.when(p).then(unsupported_bool)` defaults `.otherwise()` to `NullLiteral()`; `has_unsupported=True` blocks non-boolean parents while letting `rewrite_boolean_when` preserve partial pushdown.)* |
| 5 | One `UNSUPPORTED`, the other a non-`BOOL` concrete scalar | Degrade (`unsupported_scalar_branch`). |
| 6 | Non-opaque concrete branches (either both concrete, or one concrete and one `NULL`) | Compute `resolved = _resolve_implicit_casts(concrete_branch_tags, implicit_casts=_COMMON_SUPERTYPE_CASTS)` (degrade if `None`). If `resolved is BOOL`, keep with `tag=BOOL`, `has_unsupported=any_unsup`. Otherwise (non-`BOOL` scalar), degrade if `any_unsup`; else keep with `tag=resolved`, `has_unsupported=False`, `can_be_nan=(truthy.can_be_nan or falsy.can_be_nan)`. |

#### Rewrite-Free `FLOAT64` Comparison 4-Case Rule

A "non-`NaN` numeric literal" is an `IntLiteral` or a `FloatLiteral` with `not math.isnan(value)` (finite values plus `+inf` and `-inf`, which all obey Polars' total order where `NaN > +inf`). When `resolved is BQType.FLOAT64` (after rejecting any direct `FloatLiteral(nan)` operand):

1. **Neither side can be `NaN`:** covers `INT64 op FloatLiteral`, `FloatLiteral op INT64`, and non-`NaN` literal-vs-literal -> **accept plain SQL**.
2. **Only left can be `NaN`, right is a non-`NaN` numeric literal:**
    *   `Eq`, `NotEq`, `Lt`, `LtEq` -> **accept plain SQL** (safe for leaf columns and composite `FLOAT64` expressions such as `pl.col("f").fill_null(0.0) < 5.0`).
    *   `Gt`, `GtEq` -> **degrade**.
3. **Only right can be `NaN`, left is a non-`NaN` numeric literal:**
    *   `Eq`, `NotEq`, `Gt`, `GtEq` (mirroring `x == c`, `x != c`, `x < c`, `x <= c`) -> **accept plain SQL**.
    *   `Lt`, `LtEq` (mirroring `x > c`, `x >= c`) -> **degrade**.
4. **All other `FLOAT64` comparisons** (two-sided `col_a op col_b`, `float_col op int_col`, non-literal operands) -> **degrade**.

#### Root Enforcement & Post-Rewrite Safeguards

*   If the root slot's tag is not `BQType.BOOL`, degrade to `Unsupported()` (recording `non_bool_root` when not already `UNSUPPORTED`).
*   Stage 3 (`rewrite_boolean_when` and `rewrite_boolean_literals`) runs *after* Stage 2 and can fold boolean trees into `NullLiteral()` or `Unsupported()` (for example, `True & None -> None`, or `Or(And(Ternary(p, True, True), None), ...)` -> `Or(NullLiteral(), NullLiteral())`). Stage 4 handles all post-rewrite null collapses uniformly without duplicating Stage 3 logic in Stage 2:
    *   `sql/__init__.py` drops bare `NullLiteral()` roots (`is_exact=False`).
    *   `sql/boolean.py`'s existing `emit_ternary_sql` and `emit_when_sql` guards drop compound all-`NULL` `Ternary`/`When` roots (such as `True & pl.when(b == 2).then(None)`).
    *   **New in PR 1B:** `emit_and_sql` and `emit_or_sql` in `sql/boolean.py` return `(None, False)` on `(NullLiteral, NullLiteral)` pairs, and `emit_and_sql` returns `(None, False)` instead of forwarding bare `NullLiteral` when its sibling yields `None`. *(Even though live probes showed BigQuery returns `[]` for `(NULL OR NULL)` without error, this enforces the compiler's `(NULL, NULL)` contract across Stage 3 rewrites.)*

#### Extension Seam for Follow-Up PRs

*   **Follow-up #1 (`FLOAT64` `NaN` lowering):** Adds a helper called from Cases 2–4 of the `FLOAT64` comparison handler under an AST duplication budget, leaving all other rules and `bq_types` signatures unchanged.
*   **Post-release literal / `FillNullWithStrategy` lowering:** Registers new IR handlers (`DecimalLiteral`, `BytesLiteral`, `TimeLiteral`, `FillNullWithStrategy`) in `datatypes.py` without re-introducing `pl.Schema`. *(Note: `FillNullWithStrategy` lowering must still check or reject non-microsecond `TimestampLiteral.unit` values such as `"ns"` or `"ms"` inside composite expressions like `pl.coalesce(dt_col, ns_lit).fill_null(strategy="one")`, where Polars fills `1 ns` rather than `1 us`.)*

### Observability & PII-Safe Logging (PR 1B)

*   Inside `core/compiler/datatypes.py`, check `logger.isEnabledFor(logging.DEBUG)` so log aggregation and formatting are skipped when `DEBUG` logging is disabled.
*   Aggregate degradations per `validate_ir_types()` call by `(node_class, reason_code, tag_names)` and emit **at most one bounded `DEBUG` summary line** per predicate (preventing up to `10_000` log lines on deep degraded ASTs). Do not log when normalizing pre-existing `Unsupported` nodes, and skip traversing their `operands`.
*   Log **only structural metadata** (IR node class name, fixed reason code, and `BQType`/tag names). **Never** log SQL text, column names, scalar/string literals, or row values.
*   Executor `DEBUG` summary lines in `ReadApiExecutor` and `QueryExecutor` remain untouched (and executor tests capturing only executor-module loggers preserve their single-message invariant).

## Alternatives Considered

### Alternative A: Dual `schema=` and `bq_types=` Parameters on Compiler Entry Points

Passing both `schema: pl.Schema` and an optional override `bq_types: Mapping[str, BQType] | None = None` into the compiler.

*   **Pros:** Exposes Polars-specific dtype parameters (`Datetime.time_unit`, `Decimal(precision, scale)`) inside the compiler and avoids constructing `bq_types` before calling `compile_predicate` in tests.
*   **Cons:** Couples `core/compiler/` to `polars.Schema`, introduces override-precedence ambiguity when `schema` and `bq_types` disagree, adds parallel fields to `QueryScan` and `TableScan`, and duplicates dtype conversion across callers.
*   **Reason for Rejection:** Every validation rule in `datatypes.py` (and canonical Arrow-exported BigQuery types `DATETIME("us")`, `TIMESTAMP("us")`, `NUMERIC(38, 9)`) depends solely on `BQType`. Resolving `bq_types` once at the scan boundary gives the compiler a single source of column types.

### Alternative B: Embedding Leaf-Only `FLOAT64` `x > c` -> `(x > c OR IS_NAN(x))` Lowering in PR 1B

Rewriting single-column `FLOAT64` `>` and `>=` comparisons against non-`NaN` numeric literals inside PR 1B's validation pass.

*   **Pros:** Keeps range predicates like `pl.col("price") > 10.0` pushing down in PR 1B with exact 3-valued logic (including under `NOT(...)` via De Morgan splitting).
*   **Cons:** Mixes AST synthesis into a validation pass, doubles node counts on `FLOAT64` range filters (`3 -> 6` nodes, pressuring `rewrite_boolean_when`'s `20_000`-node budget), triggers query-cache misses before full lowering merges, and duplicates logic that Follow-up #1 will replace or extend.
*   **Reason for Rejection:** Public release waits for Follow-up #1. Keeping PR 1B rewrite-free isolates all `FLOAT64` `NaN` lowering and duplication budgeting in one PR while still pushing `==`, `!=`, `<`, and `<=` against non-`NaN` literals.

### Alternative C: Bundling All Validation and Lowering into One ~1,400-LOC PR

Shipping validation together with deferred `FillNullWithStrategy` lowering across 10 BigQuery types, `BytesLiteral`/`DecimalLiteral`/`TimeLiteral` emitters, AST expansion budgets, and `INT64` `IS_NAN`/`IS_INF` constant lowering (`IF(col IS NOT NULL, FALSE, NULL)`).

*   **Pros:** Adds non-numeric `fill_null(strategy="zero"|"one")` and `DecimalLiteral` pushdown in a single merge.
*   **Cons:** Large diff (~1,400 production lines plus extensive tests) mixing type validation with unrelated IR nodes, SQL literal formatters, and budget tracking; includes unnecessary `INT64` `IS_NAN` lowering.
*   **Reason for Rejection:** Live probes confirmed `IS_NAN(INT64)` and `IS_INF(INT64)` already work on both backends with Polars 2.1.0 parity, and `FillNull` validation stops non-numeric `400` errors without rewriting. Splitting into PR 1A, PR 1B, and separate follow-up PRs reduces review risk and avoids unused code.

### Alternative D: Allowing `IS NULL` and `IS NOT NULL` on `BQType.ARRAY`

Treating `BQType.ARRAY` identically to `JSON`, `GEOGRAPHY`, and `STRUCT` for null checks.

*   **Pros:** Uniform rule across all four `OPAQUE_BQ_TYPES`; allows null checks on stored table `ARRAY` columns (though BigQuery table `ARRAY` columns cannot store SQL `NULL`, so `arr IS NOT NULL` prunes no rows).
*   **Cons:** A live probe showed that in `scan_query`, `SELECT 1, CAST(NULL AS ARRAY<INT64>) AS arr |> WHERE (arr IS NOT NULL)` drops row `1`, whereas BigQuery materializes top-level `NULL` arrays as `[]` over Arrow, which local Polars `arr.is_not_null()` keeps.
*   **Reason for Rejection:** Violates the superset invariant by dropping rows in `scan_query`. Blocking `BQType.ARRAY` uniformly gives up no row pruning on stored tables without executor-specific flags.

### Alternative E: API Workarounds for Explicit `schema=` + Load-as-Storage Extension Mode

Handling `scan_table(..., schema={"payload": pl.String()})` on `JSON`/`GEOGRAPHY` columns under load-as-storage mode via: (1) adding a public `bq_types=` parameter to `Client.scan_table()`/`scan_query()`, (2) auto-unwrapping user-supplied `dtypes.JSON`/`GEOGRAPHY` to `pl.String()`, or (3) disabling `STRING` pushdown process-wide whenever load-as-storage mode is active.

*   **Pros:** Avoids `400 INVALID_ARGUMENT` when a user skips server metadata RPCs under load-as-storage mode and writes string predicates on scalar `JSON`/`GEOGRAPHY`.
*   **Cons:** Option (1) exposes the internal `BQType` enum in the public API for a narrow edge case; Option (2) mutates an explicit caller-supplied schema; Option (3) disables pushdown for all `STRING` columns across the process.
*   **Reason for Rejection:** Explicit `schema=` already trusts caller dtypes unchecked to avoid metadata RPCs. Documenting the boundary keeps the public API minimal without disabling pushdown on `STRING` columns.

### Alternative F: Running Type Validation After `rewrite_ir`

Placing `validate_ir_types` between `rewrite_ir` and `compile_ir_conjuncts_to_sql`.

*   **Pros:** Would inspect only post-`rewrite_when` trees and would not need to preserve `NullLiteral` chains or `Or(BOOL, Unsupported)` for `rewrite_de_morgan`.
*   **Cons:** `rewrite_boolean_when` and `rewrite_boolean_literals` assume valid boolean operands. Running them before validation lets `True | int_col` or `False & int_col` fold into `BoolLiteral(True)` / `BoolLiteral(False)` with `is_exact=True`, and rewrites mistyped `Ternary` expressions before errors are caught. *(Note: even when validating before rewriting, `True | (int_col & 1)` degrades the inner bitwise node to `UNSUPPORTED` and folds to `BoolLiteral(True)` — harmless for normal streaming because local Polars rejects `bool & int` against the Arrow schema, except on 0-row outputs hitting `_iter_filter_batches`.)*
*   **Reason for Rejection:** Type validity must be established before boolean-algebra rewrites transform the IR tree.

### Other Minor Implementation Decisions Considered

*   **Module name & layout:** `core/compiler/datatypes.py` (single module, ~180–230 lines) was chosen over a 7-file `typing/` subpackage (which shadows stdlib `typing` and adds boilerplate) and `dtypes.py` (which collides with public `polars_bigquery/dtypes.py`).
*   **`QueryScan.bq_types` default:** Making `bq_types` required keyword-only on internal `QueryScan` was chosen over defaulting to `None` (requires a bypass branch in `compile_query_plan` and disables literal-only filter pushdown) or defaulting to empty `{}` (silently drops all column filters if an internal caller omits `bq_types`).
*   **Fourth type tag / recursive `BQArray`/`BQStruct`:** Tagging `ListLiteral` as `BQType.ARRAY` with an `isinstance(node.right, ListLiteral)` check in `IsIn` avoids an extra wrapper tag (`InListType`), avoids renaming `BQType` to `ScalarType`, and avoids dead recursive dataclasses while nested ops are unsupported.
*   **`NUMERIC` vs. Python `float` lowering:** Lowering `n op float_lit` to `CAST(n AS FLOAT64) op float_lit` could match Polars' lossy `Decimal -> Float64` comparison at the cost of losing `NUMERIC` clustering/pruning eligibility and requiring `FLOAT64` `NaN` handling; it is left out of PR 1B's rewrite-free scope and noted as an optional future rewrite.
*   **Executor `all_filters_exact` / `has_bq_types` log fields:** Rejected as unnecessary (`QueryExecutor` already tracks per-filter `is_exact` internally, neither executor consumes `all_filters_exact`, and `datatypes.py` already logs degradation summaries).

--------------------------------------------------------------------------------

## Risks & Mitigations

| Risk / Limit | Impact | Mitigation |
| :--- | :--- | :--- |
| Accidental public release before Follow-ups #1 and #2 merge | Users on the released version hit full-table scans (and blocked post-filter `LIMIT` in `scan_query`) for `FLOAT64` `>`/`>=` filters. | Add a `# NOTE(release):` comment block in `py-polars-bigquery/pyproject.toml` (matching the existing convention at line 15) alongside release-tracking milestone/issues. |
| TOCTOU schema drift on long-lived `LazyFrame`s | If a table column changes between `scan_table`/`scan_query` creation and `.collect()` (for example, `INT64 -> FLOAT64` widening, or `STRING -> JSON` under load-as-storage mode where Arrow storage remains `pl.String`), cached `bq_types` can be stale. | Accepted limit of scan-time metadata discovery (already true for `pl.Schema`). Callers create fresh scans after DDL changes. |
| Polars version range (`>= 2.0.0, < 3.0.0`) vs. single-version checks (`2.1.0`) | Future Polars `2.x` releases could change coercion rules, `Int64.is_nan()`, or JSON serialization of scalar `nan`/`±inf`. | Document `2.1.0` verification baseline; live-probed `CAST('nan'/'±inf' AS FLOAT64)` already matches Polars `2.1.0`; Follow-up #2 runs CI/integration matrix across supported versions. |
| Collated BigQuery `STRING` columns (for example, `COLLATE 'und:ci'`) | `core/schema.py` ignores `TableFieldSchema.collation`. On case-insensitive columns, `!=`, `<`/`>`, and `NOT STARTS_WITH(...)` can drop case-distinct rows that Polars keeps, and mixed-collation comparisons fail with `400`. | Pre-existing limitation, documented here rather than expanding PR 1A with collation parsing (which cannot protect explicit `schema=` and needs live verification of dataset defaults). |
| No automated live BigQuery tests in PR 1B | Unit tests validate generated SQL against hand-authored expectations until Follow-up #2 merges. | Key rules were verified against live BigQuery (`bigframes-dev`); release is gated on Follow-up #2's automated live matrix. |
| Explicit `schema={"col": pl.String()}` under load-as-storage mode | String/comparison filters on scalar `JSON` or `GEOGRAPHY` push down and fail with `400 INVALID_ARGUMENT`. | Documented in `scan_table` and `scan_query` docstrings with working alternatives (`schema=None`, extension dtypes outside load-as-storage, `TO_JSON_STRING`/`ST_ASTEXT`, or `maintain_order=True`). |
| Pre-existing `exc_info=True` inside `parser/` | Two existing `logger.debug(..., exc_info=True)` calls (`parser/__init__.py:123` and `parser/base.py:398`) can log tracebacks if an unexpected exception fires inside a parser handler. | Known pre-existing gap outside PR 1B's scope; `compile_predicate` and `datatypes.py` remain free of `exc_info=True`. Track cleanup separately. |
| Oversized ASTs, `IN` lists, or SQL length | Expressions above `MAX_AST_NODES` (`10_000`), `MAX_IN_LIST_ELEMENTS` (`10_000`), or `1_000_000` UTF-8 bytes fall back to partial/local evaluation (withholding downstream `LIMIT` in `scan_query`). | Existing caps and `O(K log K)` max-heap pruning stay unchanged in `parser/` and both executors. |

## Non-Functional Requirements

*   **Security & Privacy (PII Safety):**
    *   `core/compiler/datatypes.py` `DEBUG` logs record only IR node class names, fixed reason codes, and `BQType`/tag names — never SQL strings, column names, scalar/string literals, or row values.
    *   `compile_predicate` fallback `DEBUG` logging omits `exc_info=True` so tracebacks cannot emit serialized predicate JSON containing user literals.
    *   Because PR 1B adds no SQL literal formatters, it introduces no new SQL-injection surface. Column identifiers continue passing through `column_to_sql_identifier`.
*   **Performance, Latency & Memory:**
    *   `validate_ir_types` runs iteratively over `flatten_expr_bfs` in `O(N + M)` time and `O(N)` memory, where `N <= MAX_AST_NODES` (`10_000`) and `M` is the total number of elements summed across all `ListLiteral` nodes in the AST (each capped at `MAX_IN_LIST_ELEMENTS = 10_000`), without Python recursion (safe beyond `sys.getrecursionlimit()`; to be verified on 2,500-deep trees in unit tests).
    *   Degrading invalid nodes to bare `Unsupported()` (`operands=()`) shrinks the tree entering `rewrite_ir`, avoiding wasted AST budget in `rewrite_boolean_when`.
    *   No extra BigQuery network RPCs: `bq_types` is extracted in the same pass over already-fetched `tables.get` and `jobs.query` dry-run schemas.
*   **Cost & Billing Economics:**
    *   Preserving `_PARTITIONDATE`, `_PARTITIONTIME`, and implicit `DATE -> DATETIME` coercion protects ingestion-time and `DATETIME`-column partition pruning.
    *   *Narrowed filter shapes:* `FLOAT64` `>`/`>=` literal comparisons (and flipped `<`/`<=`), two-sided `FLOAT64` comparisons, `FLOAT64`-vs-`INT64` column comparisons, `NUMERIC` vs. Python `float` literals, and `LazyFrame.drop_nulls()` on schemas containing `ARRAY` columns degrade to local evaluation (and withhold post-filter `LIMIT` pushdown in `scan_query`), increasing bytes scanned, which may approach `maximum_bytes_billed` or BigQuery's ~10 GB anonymous destination table cap. Note that `NUMERIC` vs. Python `float` (for example, `pl.col("amount") > 10.5`) remains degraded even after `DecimalLiteral` lands unless users switch to `decimal.Decimal` literals or a future `CAST(n AS FLOAT64)` rewrite is added.
*   **Rollout & Rollback:**
    *   PR 1A has no runtime SQL change and merges independently.
    *   PR 1B is a stateless client-side pass with no wire-protocol, storage, or public API changes; rollback is a direct revert or version downgrade.
    *   Hold public package release until Follow-ups #1 and #2 merge on top of PR 1B.

## Additional Resources

*   Empirical probe results summarized in [BigQuery and Polars 2.1.0 Verification Results](#bigquery-and-polars-210-verification-results) (executed against Polars `2.1.0` and BigQuery project `bigframes-dev` on 2026-12-02 and 2026-12-03).
*   Related repository design docs are linked in the header metadata above.

## Future Improvements

*   **Follow-up #1 (release-gating) — `FLOAT64` `NaN` comparison lowering:** Lower `FLOAT64` `>`/`>=` against non-`NaN` numeric literals (for example, `(x > c OR IS_NAN(x))`), `NaN` literals, two-sided `FLOAT64` comparisons, and `FLOAT64`-vs-`INT64` column comparisons under a bounded AST duplication budget.
*   **Follow-up #2 (release-gating) — Live BigQuery system tests & full documentation:** Add automated live integration tests covering Storage Read API `row_restriction` and `jobs.query` pipe syntax across all 14 `BQType`s (including `ARRAY` `CAST(NULL AS ARRAY<T>)`, load-as-storage `JSON`/`GEOGRAPHY`, `NUMERIC` vs. `FLOAT64`, `DATE` vs. `DATETIME`, `CAST('nan'/'±inf' AS FLOAT64)`, and `FLOAT64` `NaN` parity), and update [`docs/source/api/predicate-pushdown.md`](../source/api/predicate-pushdown.md) (including migration guidance for `decimal.Decimal` vs. Python `float` literals).
*   **Post-release — New literal emitters & non-numeric `FillNullWithStrategy` lowering:** Add `DecimalLiteral` (ASCII-digit validated; enables exact pushdown for explicit `decimal.Decimal` literals — does not alter Python `float` vs. `NUMERIC`), `BytesLiteral`, `TimeLiteral`, and deferred `FillNullWithStrategy` IR lowering scoped to canonical BigQuery types (`DATETIME("us")`, `TIMESTAMP("us")`, `NUMERIC(38, 9)`), guarding non-microsecond `TimestampLiteral.unit` inside composite expressions.
*   **Post-release (optional) — Nested pushdown & `NUMERIC`-vs-`float` cast:** `col.is_in(pl.col("arr_col"))` lowered to `col IN UNNEST(arr_col)`, `STRUCT` subfield access, or opt-in `CAST(n AS FLOAT64)` lowering for `NUMERIC` vs. Python `float`.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Execute these changes across two sequential PRs so reviewers can separate schema-type plumbing (**PR 1A**, no SQL behavior change) from type validation and test migration (**PR 1B**). Each created or modified file appears once below; files edited in both PRs note the split clearly.

### Target Files to Create/Modify

#### 1. [`py-polars-bigquery/polars_bigquery/core/types.py`](../../py-polars-bigquery/polars_bigquery/core/types.py) (Modify — PR 1A)

*   **Type / Scope:** Core Python type module.
*   **Rationale:** Provide a single helper to convert an explicit Polars schema into `dict[str, BQType]`, and remove unused helpers (`polars_datetime_time_unit`, `polars_decimal_supports_one`) and the unused `bq_type` parameter on `column_width_rank`.
*   **Proposed Changes:**
    *   Add `polars_schema_to_bq_types(schema: pl.Schema) -> dict[str, BQType]` iterating `schema.items()`, calling `polars_dtype_to_bq_type(dtype)`, and inserting `name: bq_type` only when `bq_type is not None` (omitting unmapped Polars dtypes such as `pl.Categorical`, `pl.Duration`, `pl.Float16`, `pl.Decimal(38, 2)`, or unknown custom extensions). Insert `"polars_schema_to_bq_types"` immediately after `"polars_dtype_to_bq_type"` in `__all__` (following `RUF022` ordering, lines 362–379).
    *   Delete `polars_datetime_time_unit` (lines 300–310) and `polars_decimal_supports_one` (lines 313–317), remove both from `__all__`, and remove the now-unused `from typing import Literal` import (line 9, preventing Ruff `F401`).
    *   Remove the unused keyword-only `bq_type: BQType | None = None` parameter from `column_width_rank` (lines 322–323), remove the `bq_type` docstring paragraph (lines 334–335, **keeping the closing `"""` at line 336**), and remove the early-return branch (lines 337–338), keeping the signature `column_width_rank(dtype: DataType | DataTypeClass) -> int`. Optionally narrow `_BQ_TYPE_WIDTH_RANK` key annotation (line 98) from `BQType | None` to `BQType`.

#### 2. [`py-polars-bigquery/polars_bigquery/core/schema.py`](../../py-polars-bigquery/polars_bigquery/core/schema.py) (Modify — PR 1A)

*   **Type / Scope:** Core BigQuery REST schema extraction module.
*   **Rationale:** Extract authoritative `BQType` values in the same pass as `pl.Schema` so `JSON` and `GEOGRAPHY` retain their BigQuery types under load-as-storage mode, `mode="REPEATED"` yields `BQType.ARRAY`, `_PARTITIONDATE`/`_PARTITIONTIME` stay registered for partition pruning, and REST type tables do not diverge.
*   **Proposed Changes:**
    *   Add `import types` (stdlib), and add `BQType` to the existing `from polars_bigquery.core.types import (...)` block.
    *   Update frozen dataclass `ExtractedSchema` (lines 53–58) with exact field order:
        1. `polars_schema: pl.Schema`
        2. `bq_types: Mapping[str, BQType]` (wrapped in `types.MappingProxyType`)
        3. `skipped_columns: tuple[SkippedColumn, ...]`
    *   Extend `_SCALAR_TYPE_MAP` values to store `(BQType, Callable[[], DataType])` pairs and add `bq_type: BQType` to `_ExtensionTypeSpec` (`BQType.JSON` for `"json"`, `BQType.GEOGRAPHY` for `"geography"`).
    *   Update `_extract_field_dtype` directly (no extra adapter function) to return `tuple[DataType, BQType] | _UnsupportedField`:
        *   Check `mode == "repeated"` first (lines 292–308). If `ext_spec is not None`, return `(extension_dtype_builder(ext_spec.extension_name, List(String()), ext_spec.metadata), BQType.ARRAY)` (preserving outer `pl.Extension(..., List(String()), ...)` wrapping in default mode and registered extension subclasses). Otherwise, recurse on `{**field, "mode": "NULLABLE"}`, return the result immediately if `isinstance(inner_result, _UnsupportedField)`, unpack `inner_dtype, _ = inner_result`, and return `(List(inner_dtype), BQType.ARRAY)`.
        *   Scalar map hits (lines 310–311): unpack `bq_type, dtype_factory` and return `(dtype_factory(), bq_type)`.
        *   Extension map hits (lines 313–318): return `(extension_dtype_builder(ext_spec.extension_name, String(), ext_spec.metadata), ext_spec.bq_type)`.
        *   `"timestamp"` (lines 320–328): when `_is_supported_timestamp_precision(precision)` passes, return `(Datetime(time_unit="us", time_zone="UTC"), BQType.TIMESTAMP)`.
        *   `"record"` / `"struct"` (lines 330–336): assign `struct_result = _extract_struct_dtype(...)`; if `isinstance(struct_result, _UnsupportedField)`, return `struct_result`; otherwise return `(struct_result, BQType.STRUCT)`.
    *   Update internal caller `_extract_struct_dtype` (lines 225–233): check `isinstance(sub_result, _UnsupportedField)`, unpack `sub_dtype, _ = sub_result`, and pass `sub_dtype` to `Field(sub_name, sub_dtype)`.
    *   In `extract_schema_metadata`: collect `bq_types: dict[str, BQType]` for every non-skipped field (`set(bq_types) == set(pl_schema)`). Inside the `time_partitioning` pseudo-column block (lines 473–490), under the existing `seen_names` collision checks, also set `bq_types["_PARTITIONDATE"] = BQType.DATE` and `bq_types["_PARTITIONTIME"] = BQType.TIMESTAMP` alongside the matching `pl_schema` entries. Freeze with `types.MappingProxyType(bq_types)`.
    *   Add `extract_schema_from_fields(fields: Sequence[Mapping[str, Any]], *, extension_dtype_builder: ExtensionDtypeBuilder = build_extension_dtype) -> ExtractedSchema` applying the existing strict validation (raising `UnsupportedTypeError` on `_UnsupportedField`, `ValueError` on duplicate names) and returning `ExtractedSchema(polars_schema=..., bq_types=types.MappingProxyType(bq_types), skipped_columns=())`.
    *   Keep `extract_polars_schema_from_fields(...) -> pl.Schema` as a one-line wrapper returning `extract_schema_from_fields(...).polars_schema`.

#### 3. [`py-polars-bigquery/polars_bigquery/core/plan.py`](../../py-polars-bigquery/polars_bigquery/core/plan.py) (Modify — PR 1A)

*   **Type / Scope:** Core logical scan plan IR.
*   **Rationale:** Carry immutable, validated `bq_types` on both leaf plan nodes (`TableScan` and `QueryScan`) without adding unused `pl.Schema` to `QueryScan`, requiring keyword-only `bq_types` on internal `QueryScan` so internal callers cannot omit column types silently.
*   **Proposed Changes:**
    *   Add imports: `import types`, `from collections.abc import Mapping` (alongside `Sequence`), and `from polars_bigquery.core.types import BQType, polars_schema_to_bq_types`.
    *   Define `_EMPTY_BQ_TYPES: Mapping[str, BQType] = types.MappingProxyType({})`.
    *   Add private helper `_freeze_and_validate_bq_types(value: object, valid_columns: set[str], owner: str) -> Mapping[str, BQType]`:
        *   Raise `TypeError` if `not isinstance(value, Mapping)`.
        *   Allocate `copied: dict[str, BQType] = {}` and `unknown: list[str] = []` (single-pass copy avoids iterating custom `Mapping` implementations twice).
        *   For each `(col, bq_type)` in `value.items()`, check `isinstance(col, str)` and `isinstance(bq_type, BQType)` **first** (raising `TypeError` before any membership check); if `col not in valid_columns`, append `col` to `unknown`; otherwise assign `copied[col] = bq_type`.
        *   After the loop, if `unknown` is non-empty, raise `ValueError` naming `sorted(unknown)` (strict subsets are valid).
        *   Return `_EMPTY_BQ_TYPES` if `not copied`, otherwise `types.MappingProxyType(copied)`.
    *   On `QueryScan` (lines 53–75):
        *   Add **required keyword-only** `bq_types: Mapping[str, BQType] = dataclasses.field(kw_only=True)` (no default; supported on `requires-python = ">=3.11"`).
        *   In `__post_init__`, set `object.__setattr__(self, "bq_types", _freeze_and_validate_bq_types(self.bq_types, set(self.columns), "QueryScan"))`.
        *   Implement `__hash__(self) -> int` returning `hash((self.raw_query, self.columns, self.maintain_order, self.arrow_buffer_compression, self.use_query_cache, self.explicit_schema, self.maximum_bytes_billed, frozenset(self.bq_types.items())))` (order-insensitive, consistent with `Mapping.__eq__`).
    *   On `TableScan` (lines 78–105):
        *   Add `bq_types: Mapping[str, BQType] | None = None`.
        *   In `__post_init__`, if `self.bq_types is None`, compute `raw_bq_types = polars_schema_to_bq_types(copied_schema)`; else use `self.bq_types`. Assign via `object.__setattr__(self, "bq_types", _freeze_and_validate_bq_types(raw_bq_types, set(copied_schema.keys()), "TableScan"))`.
        *   Document in `TableScan`'s docstring that callers using `dataclasses.replace(table_scan, schema=new_schema)` must also pass updated `bq_types=` (or `bq_types=None` to re-derive) to avoid stale types or `ValueError`.

#### 4. [`py-polars-bigquery/polars_bigquery/_read_bigquery.py`](../../py-polars-bigquery/polars_bigquery/_read_bigquery.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope:** Public `Client` scan entry points and docstrings.
*   **Rationale:** Pass `bq_types` from REST metadata, dry-run fields, and explicit `schema=` into `TableScan` and `QueryScan` (PR 1A), and document the limitation when declaring scalar `JSON` or `GEOGRAPHY` as `pl.String()` via explicit `schema=` in load-as-storage mode (PR 1B).
*   **Proposed Changes:**
    *   **PR 1A (`scan_table`, lines 615–661):** When `schema is None`, pass `bq_types=extracted.bq_types` to `TableScan(...)`. When `schema is not None`, omit `bq_types` (or pass `bq_types=None`) so `TableScan.__post_init__` derives it once via `polars_schema_to_bq_types(copied_schema)` without duplicate conversion.
    *   **PR 1A (`scan_query`, lines 907–910, 982–984, and 1014–1022):** When `schema is not None` (lines 907–910), compute `bq_types = polars_bigquery.core.types.polars_schema_to_bq_types(polars_schema)` (matching the existing module-qualified import at lines 18 and 133). When `schema is None` (lines 982–984), call `extract_schema_from_fields(fields)` to obtain both `polars_schema` and `bq_types`. Pass `bq_types=bq_types` to `QueryScan(...)` (line 1014).
    *   **PR 1B (docstrings, lines 543–553 and 810–819):** Immediately after the load-as-storage sentence, add a note stating that explicit `schema=` skips server metadata discovery, so declaring scalar `JSON` or `GEOGRAPHY` columns as `pl.String()` treats them as `STRING` during filter pushdown (causing BigQuery `400 INVALID_ARGUMENT` errors if string or comparison filters are applied). Advise callers filtering on those columns to omit `schema=`, opt out of load-as-storage mode to use default or registered Arrow extension dtypes, or (for `scan_query`) convert in SQL using `TO_JSON_STRING(col)` for `JSON` or `ST_ASTEXT(col)` / `ST_ASGEOJSON(col)` for `GEOGRAPHY`, or keep `maintain_order=True`.

#### 5. [`py-polars-bigquery/tests/unit/core/test_types.py`](../../py-polars-bigquery/tests/unit/core/test_types.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `core/types.py`.
*   **Rationale:** Remove unit tests for deleted helpers and verify `polars_schema_to_bq_types`.
*   **Proposed Changes:**
    *   Remove `polars_datetime_time_unit` import (line 15) and `test_polars_datetime_time_unit` including its `@pytest.mark.parametrize` decorator (**lines 429–444**; deleting only 443–444 would leave the decorator attached to `test_column_width_rank` at line 447).
    *   Remove `test_polars_decimal_supports_one` (lines 254–262) and the `bq_type=` keyword assertions in `test_column_width_rank_unparameterized_decimal_and_bq_type_override` (lines 715–718, renaming the test for its remaining unparameterized decimal checks).
    *   Add unit tests for `polars_schema_to_bq_types` covering all 14 mapped `BQType` values — including `dtypes.JSON`, `dtypes.GEOGRAPHY`, and `pl.Extension(JSON_EXTENSION_NAME, pl.List(pl.String()))` / `pl.Extension(GEOGRAPHY_EXTENSION_NAME, pl.List(pl.String()))` -> `BQType.ARRAY` (arbitrary extension names map to `None`) — omitting `None` entries (`pl.Categorical`, `pl.Duration`, `pl.Decimal(38, 2)`, unknown extensions), and empty schema -> `{}`.

#### 6. [`py-polars-bigquery/tests/unit/core/test_schema.py`](../../py-polars-bigquery/tests/unit/core/test_schema.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `core/schema.py`.
*   **Rationale:** Verify single-pass `(DataType, BQType)` extraction across normal mode, load-as-storage mode, repeated extensions, skipped columns, and partition pseudo-columns.
*   **Proposed Changes:**
    *   Add `extract_schema_metadata` assertions checking:
        *   `bq_types` is a `types.MappingProxyType` with keys matching `polars_schema`.
        *   `BQType.JSON` and `BQType.GEOGRAPHY` are preserved when `extension_dtype_builder` returns `pl.String()` (load-as-storage mode).
        *   Repeated `JSON`/`GEOGRAPHY` (`mode="REPEATED"`) return `BQType.ARRAY` while keeping `extension_dtype_builder` wrapping on `DataType` (verifying lines 102–111, 454–475, and 724–729 stay green).
        *   Skipped unsupported columns (including nested unsupported `STRUCT` subfields) are excluded from `bq_types`.
        *   `"_PARTITIONDATE": BQType.DATE` and `"_PARTITIONTIME": BQType.TIMESTAMP` are added while respecting physical-column and skipped-column shadowing.
    *   Add tests for `extract_schema_from_fields` verifying `polars_schema`, `bq_types` (including load-as-storage `JSON`/`GEOGRAPHY` and `REPEATED`), `skipped_columns == ()`, strict `UnsupportedTypeError`, and duplicate-column `ValueError`. Leave existing `extract_polars_schema_from_fields` tests unchanged.

#### 7. [`py-polars-bigquery/tests/unit/core/test_plan.py`](../../py-polars-bigquery/tests/unit/core/test_plan.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `core/plan.py`.
*   **Rationale:** Update existing `QueryScan(...)` constructor calls for required keyword-only `bq_types=`, and verify freezing, validation errors, subset allowance, and `QueryScan` hashability.
*   **Proposed Changes:**
    *   Pass `bq_types={}` (or matching typed dicts) to all 21 existing `QueryScan(` call sites (lines `29, 50, 53, 83, 87, 102, 122, 132, 153, 189, 230, 251, 306, 314, 324, 334, 344, 354, 369, 410, 443`).
    *   Append `"bq_types"` to the expected `dataclasses.fields(QueryScan)` list in `test_query_scan_validation_and_immutability` (lines 35–43).
    *   Verify `QueryScan` behavior:
        *   Omitting `bq_types=` raises `TypeError` (and passing it positionally raises `TypeError`).
        *   `isinstance(hash(scan), int)` holds for both empty and populated `bq_types`.
        *   Hash equality is order-independent (`{"a": INT64, "b": STRING}` vs. `{"b": STRING, "a": INT64}`).
        *   Mutating the caller's source `dict` does not mutate `scan.bq_types`.
        *   Strict column subsets are accepted; unknown column keys raise `ValueError` in deterministic sorted order.
        *   Non-`Mapping` (including `None`), non-`str` keys (checked before `ValueError`), and non-`BQType` values (including `{"a": None}` and `{"a": "INT64"}`) raise `TypeError`.
    *   Verify `TableScan` behavior across all three special inputs:
        *   `bq_types=None` (omitted) auto-derives and freezes `bq_types` from `schema` (omitting unmapped Polars dtypes).
        *   Explicit `bq_types={}` stays empty (`_EMPTY_BQ_TYPES`; does **not** auto-derive).
        *   Explicit `bq_types={"payload": BQType.JSON}` overrides `pl.String()` and freezes.
        *   `bq_types={"a": None}`, non-`Mapping`, non-`str` keys, and unknown keys raise `TypeError` / `ValueError`.

#### 8. [`py-polars-bigquery/tests/unit/test_read_bigquery.py`](../../py-polars-bigquery/tests/unit/test_read_bigquery.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `Client.scan_table` and `Client.scan_query`.
*   **Rationale:** Confirm `bq_types` propagation through `Client` under both metadata discovery (including load-as-storage mode) and explicit schemas, and supply required `bq_types=` to the direct `QueryScan` call at line 2399.
*   **Proposed Changes:**
    *   Capture `TableScan` / `QueryScan` created inside the `register_io_source` closure using `patch("polars_bigquery._read_bigquery.TableScan", wraps=TableScan)` and `patch(..., QueryScan, wraps=QueryScan)` (or inspecting `io_source.__closure__`, as in lines 1840–1862).
    *   Verify `scan_table(schema=None)` and `scan_query(schema=None)` attach authoritative `BQType.JSON` / `BQType.GEOGRAPHY` onto `bq_types` even when `as_storage=True` loads them as `pl.String()`.
    *   Verify explicit `schema=` derives `bq_types` via `polars_schema_to_bq_types` (omitting unmapped dtypes) on both `scan_table` and `scan_query`.
    *   Update `test_client_scan_query_with_udf_filter_degrades_gracefully` (line 2399) to pass `bq_types={"a": BQType.INT64}` so PR 1A keeps it passing and PR 1B continues exercising UDF serialization fallback rather than unknown-column degradation.

#### 9. [`py-polars-bigquery/tests/system/test_read_bigquery_integration.py`](../../py-polars-bigquery/tests/system/test_read_bigquery_integration.py) (Modify — PR 1A)

*   **Type / Scope:** Existing live integration test (new live tests are deferred to Follow-up #2).
*   **Rationale:** Line 392 constructs `QueryScan` directly with `Filter(pl.col("n") >= 4)`; passing required `bq_types={"n": BQType.INT64}` satisfies PR 1A's constructor contract and keeps `|> WHERE` pushdown active after PR 1B merges.
*   **Proposed Changes:**
    *   Import `BQType` from `polars_bigquery.core.types` and pass `bq_types={"n": BQType.INT64}` to `QueryScan(...)` at lines 392–396.

#### 10. [`py-polars-bigquery/polars_bigquery/core/compiler/_traversal.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/_traversal.py) & [`rewriter/base.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/rewriter/base.py) (Modify — PR 1B)

*   **Type / Scope:** Shared IR traversal helpers.
*   **Rationale:** Keep stage isolation clean (avoid importing Stage 3 `rewriter/base.py` from Stage 2 `datatypes.py`), and skip traversing `Unsupported.operands` inside `datatypes.py` without duplicating `flatten_expr_bfs`.
*   **Proposed Changes:**
    *   In `_traversal.py`: add optional keyword flag `descend_unsupported: bool = True` to `flatten_expr_bfs(root: Expr, *, descend_unsupported: bool = True) -> tuple[list[Expr], list[tuple[int, ...]]]` (skipping `nodes[curr_idx].children()` when `not descend_unsupported and isinstance(nodes[curr_idx], Unsupported)`).
    *   Move `replace_children` and its `@replace_children.register` handlers (`rewriter/base.py`, lines 21–89) into `_traversal.py`, add `"replace_children"` to `_traversal.__all__`, and re-export `replace_children` from `rewriter/base.py` so existing imports remain intact.

#### 11. `py-polars-bigquery/polars_bigquery/core/compiler/datatypes.py` (Create — PR 1B)

*   **Type / Scope:** New compiler Stage 2 validation module (180–230 lines, single file, no stdlib `typing` collision).
*   **Rationale:** Implement the rewrite-free, iterative schema validation pass between `json_to_ir` and `rewrite_ir`.
*   **Proposed Changes:**
    *   Import `BQType` and existing `OPAQUE_BQ_TYPES` from `polars_bigquery.core.types` (do **not** redefine `OPAQUE_BQ_TYPES`). Import `flatten_expr_bfs` and `replace_children` from `polars_bigquery.core.compiler._traversal`.
    *   Define logger `logging.getLogger(__name__)` (`polars_bigquery.core.compiler.datatypes`).
    *   Define internal types:

        ```python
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


        _UNSUPPORTED_SLOT = _TypedSlot(
            expr=Unsupported(),
            tag=_SpecialTag.UNSUPPORTED,
            has_unsupported=True,
            can_be_nan=False,
        )
        ```

    *   Define degradation counter & helper: when `logger.isEnabledFor(logging.DEBUG)` is `True`, pass a `collections.Counter[tuple[str, str, tuple[str, ...]]]` through the call; `_degrade(node, reason, *tags, counts=...)` increments `counts[(type(node).__name__, reason, tuple(t.name for t in tags))]` (only when `counts is not None`) and always returns `_UNSUPPORTED_SLOT`. At the end of `validate_ir_types`, if `counts` is non-empty, emit **one** bounded `DEBUG` line:
        `logger.debug("Predicate type validation degraded %d node(s): %s", sum(counts.values()), summary)`
        formatting up to the top 10 `(node_cls, reason, tags) x count` items sorted by `(-count, key)` plus `+N more` if truncated (never logging SQL text, column names, literals, or row values).
    *   Define strict `_resolve_implicit_cast(left: BQType, right: BQType, *, implicit_casts: Mapping[tuple[BQType, BQType], BQType]) -> BQType | None` with **no built-in cross-type merges** (`implicit_casts` is required keyword-only, never defaulted):
        *   Return `None` if `left in OPAQUE_BQ_TYPES or right in OPAQUE_BQ_TYPES`.
        *   Return `left` if `left is right`.
        *   Return `implicit_casts.get((left, right))`.
    *   Define `_resolve_implicit_casts(tags: Sequence[BQType], *, implicit_casts: Mapping[tuple[BQType, BQType], BQType]) -> BQType | None`: return `None` when `not tags`; initialize `acc = _resolve_implicit_cast(tags[0], tags[0], implicit_casts=implicit_casts)`; if `acc is None`, return `None`; fold `acc = _resolve_implicit_cast(acc, tag, implicit_casts=implicit_casts)` over `tags[1:]`, returning `None` immediately on mismatch.
    *   Define **two** explicit implicit-cast tables (using `tuple[BQType, BQType]` keys for zero-allocation O(1) lookup, composing `_NUMERIC_IMPLICIT_CASTS` and `_DATE_TO_DATETIME_CASTS`):
        *   `_NUMERIC_IMPLICIT_CASTS`: `(INT64, FLOAT64) -> FLOAT64`, `(FLOAT64, INT64) -> FLOAT64`, `(INT64, NUMERIC) -> NUMERIC`, `(NUMERIC, INT64) -> NUMERIC`.
        *   `_DATE_TO_DATETIME_CASTS`: `(DATE, DATETIME) -> DATETIME`, `(DATETIME, DATE) -> DATETIME`.
        *   `_COMMON_SUPERTYPE_CASTS = _NUMERIC_IMPLICIT_CASTS | _DATE_TO_DATETIME_CASTS` (passed by `Eq`..`LtEq`, `Coalesce`, `FillNull`, and `Ternary` Case 6).
        *   `_IS_IN_IMPLICIT_CASTS = {(BQType.NUMERIC, BQType.INT64): BQType.NUMERIC}` (passed by `IsIn`; asymmetric, excludes `DATE`/`DATETIME` and `INT64`/`FLOAT64`).
    *   Define literal helpers *(keeping `parser/list_.py` isolated in Stage 1 so Stage 1 does not import Stage 2)*:
        *   `_scalar_literal_bq_type(node: Expr) -> BQType | None`: returns `BOOL`, `INT64`, `FLOAT64` (**including `FloatLiteral(nan)`**), `STRING`, `DATE`, or `DATETIME`/`TIMESTAMP` (`node.tz is None`) for the 6 concrete scalar `Literal` subclasses; returns `None` for `NullLiteral`, `ListLiteral`, or any other / non-`Literal` object.
        *   `_list_literal_element_type(node: ListLiteral) -> BQType | None`: validates that the list is non-empty (`bool(node.values)`) and homogeneous, and that every element is a non-null, non-`NaN` (`not (isinstance(elem, FloatLiteral) and math.isnan(elem.value))`), non-opaque scalar literal via `_scalar_literal_bq_type`.
        *   `_is_non_nan_numeric_literal(expr: Expr) -> bool`: returns `True` for `IntLiteral` or `FloatLiteral` with `not math.isnan(expr.value)`.
    *   Define `@functools.singledispatch def _validate_node(node: Expr, children: tuple[_TypedSlot, ...], bq_types: Mapping[str, BQType], counts: ...) -> _TypedSlot` with fail-closed default `_degrade(node, "unhandled_node", counts=counts)`. Register explicit handlers for **all 35 concrete leaf `ir.Expr` subclasses**:
        *   `Unsupported`: silently return `_UNSUPPORTED_SLOT` (no count entry).
        *   `Column`: lookup `bq_type = bq_types.get(node.name)`; if `bq_type is None`, degrade with `unknown_column`; if `not isinstance(bq_type, BQType)`, raise `TypeError(...)`; else return `_TypedSlot(node, bq_type, False, can_be_nan=(bq_type is BQType.FLOAT64))`.
        *   `FloatLiteral`: return `_TypedSlot(node, BQType.FLOAT64, False, can_be_nan=math.isnan(node.value))` (does **not** reject `NaN` at the leaf, matching live probe results).
        *   `When`: fail closed in two lines via `_degrade(node, "unhandled_node", counts=counts)`.
        *   Rebuild kept interior nodes via `replace_children(node, tuple(c.expr for c in children))`.
    *   **Exact reason-code and check-precedence table** (evaluated top-to-bottom within each operator):

        | Operator(s) | Check Order & Emitted Reason Code |
        | :--- | :--- |
        | `Unsupported` | Silent `_UNSUPPORTED_SLOT` (no log). |
        | `Column` | Missing -> `unknown_column` (no tag args). Non-`BQType` -> raise `TypeError`. |
        | `And`, `Or` | Either child in `OPAQUE_BQ_TYPES` -> `opaque_type`; either child concrete non-`BOOL` -> `type_mismatch`; `(UNSUPPORTED, UNSUPPORTED)` -> `unsupported_children`; `(NULL, NULL)` or `(UNSUPPORTED, NULL)` -> `null_operand`; else keep `BOOL`. |
        | `Not` | `tag is UNSUPPORTED` -> `unsupported_children`; `tag is NULL` -> `null_operand`; `tag in OPAQUE_BQ_TYPES` -> `opaque_type`; `tag is not BOOL` -> `type_mismatch`; else keep `BOOL`. |
        | `IsNull`, `IsNotNull` | `has_unsupported` -> `unsupported_children`; `tag is NULL` -> `null_operand`; `tag is ARRAY` -> `opaque_type`; else keep `BOOL`. |
        | `Coalesce`, `FillNull` | `len(children) == 0` -> `invalid_arity`; any `has_unsupported` -> `unsupported_children`; any `tag is NULL` -> `null_operand`; any `tag in OPAQUE_BQ_TYPES` -> `opaque_type`; `_resolve_implicit_casts(..., implicit_casts=_COMMON_SUPERTYPE_CASTS) is None` -> `type_mismatch`; else keep `resolved`. |
        | `Ternary` | Predicate: `NULL` -> `null_operand`; opaque -> `opaque_type`; concrete non-`BOOL` -> `type_mismatch`. Branches: Case 1 -> `opaque_type`; Case 2 -> `unsupported_children`; Case 5 -> `unsupported_scalar_branch`; Case 6 `_resolve_implicit_casts(..., implicit_casts=_COMMON_SUPERTYPE_CASTS) is None` -> `type_mismatch`; Case 6 scalar with `any_unsup` -> `unsupported_scalar_branch`. |
        | `When` / default | `unhandled_node`. |
        | `Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq` | Any `has_unsupported` -> `unsupported_children`; any `NULL` -> `null_operand`; any opaque -> `opaque_type`; `_resolve_implicit_cast(..., implicit_casts=_COMMON_SUPERTYPE_CASTS) is None` -> `type_mismatch`; `resolved is FLOAT64` with direct `FloatLiteral(nan)` or rejected 4-case rule -> `float64_comparison`. |
        | `IsIn` | `l.has_unsupported` -> `unsupported_children`; `l.tag is NULL` -> `null_operand`; `l.tag in OPAQUE_BQ_TYPES` -> `opaque_type`; `not isinstance(node.right, ListLiteral)` or `_list_literal_element_type is None` -> `invalid_in_list`; `_resolve_implicit_cast(l.tag, elem_type, implicit_casts=_IS_IN_IMPLICIT_CASTS) is None` -> `type_mismatch`. |
        | `IsNan`, `IsNotNan`, `IsInfinite`, `IsFinite` | `has_unsupported` -> `unsupported_children`; `NULL` -> `null_operand`; opaque -> `opaque_type`; not in `{FLOAT64, INT64}` -> `type_mismatch`. |
        | `Uppercase`, `Lowercase`, `StartsWith`, `EndsWith`, `Contains` | Any `has_unsupported` -> `unsupported_children`; any `NULL` -> `null_operand`; any opaque -> `opaque_type`; any tag `is not STRING` -> `type_mismatch`. |
        | Root check (`slots[0]`) | `tag is not BOOL` and `tag is not UNSUPPORTED` -> `non_bool_root`. |

    *   Export `validate_ir_types(root: Expr, *, bq_types: Mapping[str, BQType]) -> Expr` (`__all__ = ["validate_ir_types"]`):
        *   If `not isinstance(bq_types, Mapping)`, raise `TypeError(f"bq_types must be a Mapping[str, BQType], got {type(bq_types).__name__}.")`.
        *   Call `nodes, children_map = flatten_expr_bfs(root, descend_unsupported=False)`.
        *   Fill `slots` from index `len(nodes) - 1` down to `0`.
        *   Enforce `slots[0].tag is BQType.BOOL` (otherwise record `non_bool_root` when not already `UNSUPPORTED` and set result to `Unsupported()`).
        *   Emit the single aggregated `DEBUG` log if `counts` is non-empty, and return the validated root `Expr`.

#### 12. [`py-polars-bigquery/polars_bigquery/core/compiler/sql/boolean.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/sql/boolean.py) (Modify — PR 1B)

*   **Type / Scope:** SQL emitter boolean handlers (lines 62–90).
*   **Rationale:** Close the Stage 3 post-rewrite `(NULL, NULL)` bypass (`rewrite_boolean_when` and `rewrite_boolean_literals` can synthesize `NullLiteral` and `Unsupported` after Stage 2 validates). Guarding Stage 4 is complete by structural induction across all rewrites.
*   **Proposed Changes:**
    *   In `emit_and_sql(node: And, child_results)` (lines 62–76): return `(None, False)` if both `node.left` and `node.right` are `NullLiteral`, and when one side has `sql is None`, return `(None, False)` if the surviving sibling is a `NullLiteral` (never forwarding bare `"NULL"`).
    *   In `emit_or_sql(node: Or, child_results)` (lines 79–89): return `(None, False)` if both `node.left` and `node.right` are `NullLiteral`.
    *   Keep existing `NullLiteral` guards in `emit_ternary_sql` (lines 120–121) and `emit_when_sql` (lines 152–156) unchanged.

#### 13. [`py-polars-bigquery/polars_bigquery/core/compiler/__init__.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/__init__.py) (Modify — PR 1B)

*   **Type / Scope:** Core compiler orchestration module.
*   **Rationale:** Insert `validate_ir_types` between `json_to_ir` and `rewrite_ir`, require keyword-only `bq_types: Mapping[str, BQType]`, and move the zero-production-caller helper `predicate_to_row_restriction` into `test_predicates.py`.
*   **Proposed Changes:**
    *   Add imports: `Mapping` from `collections.abc`, `datatypes` from `polars_bigquery.core.compiler`, `validate_ir_types` from `polars_bigquery.core.compiler.datatypes`, and `BQType` from `polars_bigquery.core.types`. Add `"datatypes"` and `"validate_ir_types"` to `__all__` (lines 19–33).
    *   Update `_json_expr_to_compiled_predicate(expr_json: dict[str, Any], *, bq_types: Mapping[str, BQType]) -> CompiledPredicate` (lines 88–93) to run:
        1. `ir_tree = json_to_ir(expr_json)`
        2. `ir_tree = validate_ir_types(ir_tree, bq_types=bq_types)`
        3. `ir_tree = rewrite_ir(ir_tree)`
        4. `conjuncts, is_exact = sql.compile_ir_conjuncts_to_sql(ir_tree)`
        5. `return CompiledPredicate(conjuncts=conjuncts, is_exact=is_exact)`
    *   Update `compile_predicate(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> CompiledPredicate` (lines 96–108): validate `isinstance(bq_types, Mapping)` before the `try`/`except` block (raising `TypeError` even if `predicate.meta.serialize()` fails) and forward `bq_types=bq_types`. Keep the `(RecursionError, json.JSONDecodeError, pl.exceptions.PolarsError)` handler free of `exc_info=True`.
    *   Remove `predicate_to_row_restriction` (lines 29 and 111–113) from production code; define the 3-line helper locally in `test_predicates.py`.

#### 14. [`py-polars-bigquery/polars_bigquery/core/compiler/parser/boolean.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/parser/boolean.py) (Modify — PR 1B)

*   **Type / Scope:** Parser docstring update (no runtime change). *(Note: `parser/temporal.py` lines 38–42 do not mention `polars_datetime_time_unit` and are left untouched.)*
*   **Rationale:** Keep inline documentation accurate so contributors know `parse_fill_null_with_strategy` relies on Stage 2 (`datatypes.py`) to degrade non-numeric `FillNull(expr, IntLiteral(0|1))` expressions.
*   **Proposed Changes:**
    *   Update the docstring of `parse_fill_null_with_strategy` (lines 128–136) to state that `"Zero"` and `"One"` emit `FillNull(expr, IntLiteral(0|1))`, which `core.compiler.datatypes.validate_ir_types` allows for `INT64`, `FLOAT64`, and `NUMERIC` and degrades to `Unsupported()` for all non-numeric types (with typed non-numeric lowering deferred post-release).

#### 15. [`py-polars-bigquery/polars_bigquery/core/executors/read_api.py`](../../py-polars-bigquery/polars_bigquery/core/executors/read_api.py) (Modify — PR 1B)

*   **Type / Scope:** Storage Read API plan compiler.
*   **Rationale:** Pass `source.bq_types` to `compile_predicate` without changing `CompiledReadApiPlan`, the `Slice` loop, the existing `DEBUG` log line, or `column_width_rank` calls.
*   **Proposed Changes:**
    *   In `compile_read_api_plan` (line 283), narrow `source.bq_types` (`assert source.bq_types is not None`, matching non-optional `compile_predicate`) and call `compiler.compile_predicate(op.predicate, bq_types=source.bq_types)`.
    *   Leave `CompiledReadApiPlan`, `ReadApiExecutor.execute`'s `logger.debug(...)` (lines 338–346), and `_select_zero_column_fallback`'s `column_width_rank(dtype)` call unchanged.

#### 16. [`py-polars-bigquery/polars_bigquery/core/executors/query.py`](../../py-polars-bigquery/polars_bigquery/core/executors/query.py) (Modify — PR 1B)

*   **Type / Scope:** GoogleSQL pipe plan compiler.
*   **Rationale:** Pass `source.bq_types` to `compile_predicate` without changing `CompiledQueryPlan` or the existing `DEBUG` log line.
*   **Proposed Changes:**
    *   In `compile_query_plan` (line 480), call `compiler.compile_predicate(op.predicate, bq_types=source.bq_types)`. Existing `partial_filter_barrier` (lines 361–364) blocks post-filter `LIMIT`/`OFFSET` whenever `compiled_pred.is_exact` is `False`.
    *   Leave `CompiledQueryPlan` and `QueryExecutor.execute`'s `logger.debug(...)` (lines 689–703) unchanged.

#### 17. [`py-polars-bigquery/pyproject.toml`](../../py-polars-bigquery/pyproject.toml) (Modify — PR 1B)

*   **Type / Scope:** Mechanical pre-release gate reminder (comment only; no dependency change).
*   **Rationale:** Reuse the existing `# NOTE(release):` convention (lines 15–17) so a release is not cut before Follow-ups #1 and #2 merge.
*   **Proposed Changes:**
    *   Add a `# NOTE(release):` comment next to `version = ...` (line 7) stating that public release waits for Follow-up #1 (`FLOAT64` `NaN` comparison lowering) and Follow-up #2 (live BigQuery integration tests and `predicate-pushdown.md` docs).

#### 18. `py-polars-bigquery/tests/unit/core/test_compiler_datatypes.py` (Create — PR 1B)

*   **Type / Scope:** Dedicated unit test suite for `core/compiler/datatypes.py` and the `sql/boolean.py` null guard (avoids growing the 4,262-line `test_predicates.py`).
*   **Rationale:** Verify every concrete IR subclass, coercion rule, partial-pushdown interaction, live-verified BigQuery/Polars parity rule, deep-tree iterative safety, and bounded PII-safe `DEBUG` logging.
*   **Proposed Changes:**
    *   **Verify reflection completeness:** Walk all subclasses of `ir.Expr` filtered to `cls.__module__.startswith("polars_bigquery.core.compiler.ir.")` and excluding the 5 non-abstract intermediate base classes `{UnaryExpr, BinaryExpr, VariadicExpr, TernaryExpr, Literal}` (or filtering `not cls.__subclasses__()`). Assert `len(concrete) == 35` and every class is present in `_validate_node.registry`. Separately verify a synthetic unknown `Expr` subclass fails closed to bare `Unsupported()`.
    *   **Verify input validation:** Assert non-`Mapping` `bq_types` raises `TypeError` on both `validate_ir_types` and `compile_predicate` (including when `meta.serialize()` fails); assert non-`BQType` values (`{"a": "INT64"}`, `{"a": None}`) raise `TypeError` on `Column` lookup.
    *   **Parametrize the 14×14 implicit-cast matrix:** Verify `_resolve_implicit_cast(a, b, implicit_casts={})` returns `a` only when `a is b` and `a not in OPAQUE_BQ_TYPES` (specifically returning `None` for `(DATE, DATETIME)` and `(INT64, FLOAT64)` with empty `implicit_casts`). Verify both `_COMMON_SUPERTYPE_CASTS` and `_IS_IN_IMPLICIT_CASTS`, including `{NUMERIC, FLOAT64} -> None`, all temporal pairs involving `TIMESTAMP` or `TIME` -> `None`, all `OPAQUE_BQ_TYPES` pairs (including `ARRAY + ARRAY`, `STRUCT + STRUCT`) -> `None`, asymmetric `(INT64, NUMERIC) -> None` for `_IS_IN_IMPLICIT_CASTS`, `_resolve_implicit_casts([], implicit_casts=...) is None`, `_resolve_implicit_casts([BQType.JSON], implicit_casts=...) is None`, and `_resolve_implicit_casts([INT64, FLOAT64, NUMERIC], implicit_casts=_COMMON_SUPERTYPE_CASTS) is None`.
    *   **Verify bitwise, root, and post-rewrite null guards:**
        *   Assert integer `&`, `|`, and `~` degrade via `compile_predicate` to `sql=""` and `is_exact=False`.
        *   Assert `True | int_col` and `False & int_col` degrade (do not fold to `True`/`False`).
        *   Assert bare `NullLiteral`, `INT64`, `STRING`, `JSON`, `ARRAY`, and `ListLiteral` roots degrade via `compile_predicate` to `sql=""` and `is_exact=False`.
        *   Assert `(pl.lit(True) & pl.lit(None)) | (pl.lit(True) & pl.lit(None))`, `((pl.lit(True) & pl.lit(None)) & (pl.lit(True) & pl.lit(None))).is_null()`, `Or(And(Ternary(p, True, True), NullLiteral()), ...)`, `Or(And(Unsupported(), NullLiteral()), ...)`, and `pl.lit(True) & pl.when(pl.col("b") == 2).then(None)` all compile to `sql=""` and `is_exact=False`.
    *   **Verify partial pushdown & `Ternary` 6-case rule:**
        *   Test `And(BOOL, Unsupported)`, De Morgan `Not(Or(BOOL, Unsupported))`, and boolean `Ternary` with `Unsupported` in `predicate`, `truthy`, or `falsy`.
        *   Test nested all-`NULL` `Ternary` carrying `has_unsupported=True` inside both Case 3 (`pl.when(a == 1).then(None).when(unsup).then(None)`) and Case 6 — asserting `pl.when(a == 1).then("ok").when(unsup).then(None) == "ok"` degrades at Stage 2 (`unsupported_scalar_branch`), and `pl.when(a == 1).then(True).when(unsup).then(None)` preserves `has_unsupported=True`.
        *   Assert all-`NULL` chained `.when(...).then(None).when(...).then(None)` compiles via `compile_predicate` to `sql=""` (not `NOT COALESCE(...)`).
        *   Assert wrapped `pl.when(pl.col("a") == 1).then("ok").when(pl.col("b") == 2).then(None) == "ok"` keeps `CASE WHEN`.
        *   Assert `(BOOL, NullLiteral)` stays valid in `And`/`Or`; `(NullLiteral, NullLiteral)` and `(Unsupported, NullLiteral)` degrade.
        *   Assert hand-built empty `Coalesce()` degrades (`invalid_arity`), and hand-built `When(...)` degrades (`unhandled_node`).
    *   **Verify opaque types:** Allow `IS NULL`/`IS NOT NULL` on `JSON`, `GEOGRAPHY`, and `STRUCT`; degrade on `ARRAY` and `ListLiteral`. Reject value comparisons, `IsIn`, string ops, 1-operand `pl.coalesce(pl.col("j")).is_null()`, multi-operand `Coalesce`, `FillNull`, and `Ternary` on all 4 opaque types.
    *   **Verify `DATE` + `DATETIME` implicit coercion:** Assert `dt >= date(2026, 1, 1)`, `d == dt`, `coalesce(d, dt) >= dt_lit`, `d.fill_null(dt) >= dt_lit`, and `when(flag).then(d).otherwise(dt) == dt_lit` emit direct SQL (`is_exact=True`), while `dt.is_in([date(...)])` and mixes with `TIMESTAMP`/`TIME` degrade.
    *   **Verify `FLOAT64` 4-case rule and `±inf`/`NaN` leaves:**
        *   Build `+inf`, `-inf`, and `NaN` scalar literals **directly via `ir.FloatLiteral(float("inf" | "-inf" | "nan"))`** (or pass `{"Literal": {"Float64": "inf" | "-inf" | "nan"}}` to `_json_expr_to_compiled_predicate`), because Polars serializes scalar `nan`/`±inf` as JSON `null` dropped in Stage 1.
        *   Assert `INT64 op FloatLiteral` emits direct comparison SQL without `IS_NAN`.
        *   Assert `FLOAT64` (leaf and composite `fill_null(0.0)`) vs. `IntLiteral` and non-`NaN` `FloatLiteral` (including `+inf`/`-inf`) emits direct SQL for `==`/`!=`/`<`/`<=` (and flipped `==`/`!=`/`>`/`>=`) and degrades for `>`/`>=` (and flipped `<`/`<=`).
        *   Assert `IsNan(FloatLiteral(nan))` and `Eq(FillNull(Column("i"), FloatLiteral(nan)), FloatLiteral(5.0))` preserve `FloatLiteral(nan)` (matching live probes), while `Eq(Column("i"), FloatLiteral(nan))` degrades with `float64_comparison` and `Eq(Column("s"), FloatLiteral(nan))` degrades with `type_mismatch`.
        *   Assert non-literal `FLOAT64` comparisons (`f1 == f2`, `f1 < i1`) degrade (`float64_comparison`).
    *   **Verify float predicates & `FillNull`:** Allow `IsNan`/`IsNotNan`/`IsInfinite`/`IsFinite` on `FLOAT64` and `INT64`, degrading `STRING`/`BOOL`/`NUMERIC`/`DATE`/opaque. Allow `FillNull` (`strategy="zero"|"one"`) on `INT64`, `FLOAT64`, and `NUMERIC`, degrading `BOOL`, `STRING`, `BYTES`, `DATE`, `DATETIME`, `TIME`, `TIMESTAMP`, and opaque.
    *   **Verify `IsIn` & `ListLiteral`:** Allow exact non-opaque scalar match plus `NUMERIC IN (IntLiteral...)`; degrade `FLOAT64 IN (IntLiteral...)`, `INT64 IN (FloatLiteral...)`, `NUMERIC IN (FloatLiteral...)`, `DATE`/`DATETIME` cross-type `IsIn`, `IsIn` with `Column("arr")`, hand-built heterogeneous/null/`NaN`/empty `ListLiteral` (while allowing `StringLiteral("")` inside a non-empty list), and `ListLiteral` outside `IsIn.right`.
    *   **Verify case sensitivity, deep trees, & pruning:** Assert `"Id"` vs. `"id"` degrades (`unknown_column`). Construct 2,500-deep `ir.And` and `ir.Ternary` chains **directly as IR** (feeding a 2,500-deep `Ternary` through JSON exceeds `MAX_AST_NODES = 10_000`) and pass to `validate_ir_types` without `RecursionError`. Assert degraded `Unsupported` has `operands == ()`.
    *   **Verify bounded PII-safe `DEBUG` summary logging:** Capture `polars_bigquery.core.compiler.datatypes` at `DEBUG` level for degraded predicates containing column `"secret_col"` and literal `"secret_val_123"`. Assert exactly 1 summary log line per `validate_ir_types` call (even on 2,500-deep chains), reason codes match, resolved `BQType` names appear on typed rejections (noting `unknown_column` logs carry no `BQType` name), descendants inside pre-existing `Unsupported(operands=...)` emit no counts, and neither `"secret_col"` nor `"secret_val_123"` appears.

#### 19. [`py-polars-bigquery/tests/unit/core/test_predicates.py`](../../py-polars-bigquery/tests/unit/core/test_predicates.py) (Modify — PR 1B)

*   **Type / Scope:** Existing predicate compiler unit test suite (4,262 lines).
*   **Rationale:** Define `predicate_to_row_restriction` locally (moved from `core/compiler/__init__.py`) and pass explicit keyword-only `bq_types=` to every callsite (104 total: 86 `predicate_to_row_restriction`, 16 `compile_predicate`, 2 `_json_expr_to_compiled_predicate`, plus 1 monkeypatch at line 504) using an explicit dict fixture so invalid legacy assertions are caught. *(Audit confirmed zero existing `FLOAT64` `>`/`>=` literal assertions expect non-empty SQL output; no existing SQL expectations change in PR 1B.)*
*   **Proposed Changes:**
    *   Replace the `predicate_to_row_restriction` import with a local helper `def predicate_to_row_restriction(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> str: return compile_predicate(predicate, bq_types=bq_types).sql`.
    *   Add tests verifying missing `bq_types=` and non-`Mapping` `bq_types=` raise `TypeError`.
    *   Apply these callsite-specific `bq_types` overrides:
        *   Line 34 (`(pl.col("id") > 10) | (pl.col("id") < 7.0)`): `"id": BQType.INT64`.
        *   Lines 41–63 (`pl.col("ts") > "2023-08-08"`): `"ts": BQType.STRING`.
        *   Lines 114, 124 (special/Unicode names): `"user's-name 1": BQType.STRING`, `"ユーザー名": BQType.STRING`, `"価格_円": BQType.INT64`.
        *   Lines 153–160 (invalid column identifier `ValueError` tests): `{invalid_col: BQType.INT64}`.
        *   Lines 166–200: `"val": BQType.FLOAT64`.
        *   Line 501 / 504 (monkeypatched `_json_expr_to_compiled_predicate`): accept `*, bq_types`.
        *   `test_is_in_and_string_contains_case_expressions` (lines 699–751): `"ts": BQType.TIMESTAMP` at lines 732–736; `"a": BQType.FLOAT64` at line 747 (`is_in([1.0, float("nan")])`).
        *   `test_coalesce_expression_pushdown` (lines 1781–1856): per-case overrides where `a`/`b` switch `INT64` <-> `STRING` (lines 1810–1817) and `c` switches `INT64` <-> `BOOL` (lines 1830–1833).
        *   `test_fill_null_expression_pushdown` (lines 2987–3052): per-case overrides where `a` switches `INT64` <-> `STRING` (lines 2996–2999, 3021–3024), `b` switches `INT64` <-> `STRING` (lines 3021–3024), and `c` switches `INT64` <-> `BOOL` (lines 3037–3040).
        *   Non-vacuous negative tests requiring `"a": BQType.STRING`: line 1895 (`coalesce(None, a, "default") == "x"`) and lines 3385, 3390, 3395 (`test_drop_nulls_expression_pushdown`).
        *   Line 2349 (all-`NULL` chained `when`) and lines 3272–3286 (`((flag = TRUE) AND NULL) IS NULL`): pass explicit `bq_types` and confirm existing assertions pass unchanged.
        *   Lines 4055, 4122 (direct `_json_expr_to_compiled_predicate` calls): `{"f": BQType.FLOAT64}` and `{"ts_us": BQType.TIMESTAMP}`; lines 4093–4234: `"dt_us": BQType.DATETIME`, `"ts_us": BQType.TIMESTAMP`, `"flag": BQType.BOOL`.

#### 20. [`py-polars-bigquery/tests/unit/core/test_query_executor.py`](../../py-polars-bigquery/tests/unit/core/test_query_executor.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope:** Unit test suite for `QueryExecutor` / `compile_query_plan` (1,060 lines).
*   **Rationale:** Satisfy required keyword-only `QueryScan(..., bq_types=...)` (PR 1A), keep existing filter pushdown tests exercising pushdown under typed columns, and add type-validation executor tests (PR 1B).
*   **Proposed Changes:**
    *   **PR 1A:** Update `_scan(...)` (lines 31–47) to accept `bq_types: Mapping[str, BQType] | None = None`, passing `{col: BQType.INT64 for col in columns}` when `None` (and passing `bq_types` verbatim when supplied, including `{}`). Pass `bq_types={}` to the two direct `QueryScan(` constructors at lines 971 and 998.
    *   **PR 1B:** Supply explicit `STRING` overrides where columns `"a"` or `"b"` are compared to string literals:
        *   Column `"b"` as `BQType.STRING` at lines `66, 581, 597, 609, 625, 649, 675, 723` (keeping `BQType.INT64` at lines `87, 281, 429`).
        *   Inside `test_compile_query_plan_length_guard_tiers_and_utf8` (lines **550–703**): separate typed scans for mixed `{"a": INT64, "b": STRING, "c": INT64}` (lines 580–581, 649–653, 675) vs. `{"a": STRING, "b": STRING, "c": INT64}` (lines 597, 608–609, 625).
        *   `test_query_executor_execute_logging_and_arguments` (lines 713–725): `"b": BQType.STRING`.
        *   `test_compile_query_plan_inner_query_fast_path_and_large_conjunct_scaling`: line **946** (`{"a": BQType.INT64}`) and line **957** (`{"a": BQType.STRING}`).
    *   **PR 1B (new tests):**
        *   Assert `QueryScan(..., maintain_order=False, bq_types={})` fails closed on `Filter(pl.col("a") == 1)` (no `|> WHERE`; `partial_filter_barrier` withholds downstream `Slice`), while keeping `Filter(pl.lit(True))` exact (`|> LIMIT 5` pushed).
        *   Assert authoritative `JSON`/`GEOGRAPHY` `bq_types` degrade string predicates while allowing `IS NULL`/`IS NOT NULL`.
        *   Assert `ARRAY` `IS NOT NULL` degrades to local evaluation.
        *   Confirm the executor-logger `DEBUG` summary emits exactly 1 message (`len(debug_msgs) == 1`) with no leaked table or literal strings.

#### 21. [`py-polars-bigquery/tests/unit/core/test_read_api_executor.py`](../../py-polars-bigquery/tests/unit/core/test_read_api_executor.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope:** Unit test suite for `ReadApiExecutor` / `compile_read_api_plan` (735 lines).
*   **Rationale:** Satisfy required `QueryScan(..., bq_types=...)` at line 42 (PR 1A), verify authoritative `TableScan.bq_types` overrides `pl.String()` under load-as-storage mode, confirm opaque null-check rules and partition pseudo-column pruning, and confirm existing single-line `DEBUG` and `column_width_rank` assertions still hold (PR 1B).
*   **Proposed Changes:**
    *   **PR 1A:** Pass `bq_types={}` to `QueryScan(raw_query="SELECT a FROM t", columns=("a",), bq_types={})` at line 42.
    *   **PR 1B:** Extend `_tscan(...)` (lines 29–38) with `bq_types: Mapping[str, BQType] | None = None` forwarded to `TableScan(...)`. Add tests for `TableScan` with `schema={"payload": pl.String(), "geo": pl.String(), "tags": pl.List(pl.Int64()), "st": pl.Struct({"k": pl.String()}), "_PARTITIONDATE": pl.Date()}` and authoritative `bq_types={"payload": BQType.JSON, "geo": BQType.GEOGRAPHY, "tags": BQType.ARRAY, "st": BQType.STRUCT, "_PARTITIONDATE": BQType.DATE}` confirming:
        *   String comparison on `payload` degrades.
        *   `IS NULL`/`IS NOT NULL` pushes for `payload`, `geo`, and `st`, and degrades for `tags`.
        *   `_PARTITIONDATE` pushes alongside degraded `payload`.
    *   Confirm existing `len(debugs) == 1` (line 405, scoped to the `read_api` executor logger) and `mock_rank.assert_called_once_with(pl.Boolean())` (line 438) pass unchanged.

### Verification Plan

Run all Python tools through `uv run` per `AGENTS.md` and `maskfile.md` (no Rust crate changes are in PR 1A or PR 1B). Add `--no-sync` when running offline.

*   **After PR 1A (no SQL behavior change):**
    *   Targeted unit tests:
        `uv run --project py-polars-bigquery --group test pytest py-polars-bigquery/tests/unit/core/test_types.py py-polars-bigquery/tests/unit/core/test_schema.py py-polars-bigquery/tests/unit/core/test_plan.py py-polars-bigquery/tests/unit/core/test_query_executor.py py-polars-bigquery/tests/unit/core/test_read_api_executor.py py-polars-bigquery/tests/unit/test_read_bigquery.py`
    *   Full unit test suite:
        `uv run --project py-polars-bigquery --group test pytest py-polars-bigquery`
    *   Lint & formatting:
        `uv run --project py-polars-bigquery --group dev ruff check py-polars-bigquery`
        `uv run --project py-polars-bigquery --group dev ruff format --check py-polars-bigquery`
    *   Verify no remaining references to deleted symbols across the whole workspace (including `tests/benchmark` and `tests/system`, which `norecursedirs` excludes from default pytest):
        `rg -n "polars_datetime_time_unit|polars_decimal_supports_one|bq_type=" py-polars-bigquery`
    *   Verify every `QueryScan(` call site supplies `bq_types=`:
        `rg -n "\bQueryScan\(" py-polars-bigquery`
*   **After PR 1B (validation pass, `sql/boolean.py` guard, executor wiring, and split PR 1B docstrings/tests in Items 4, 20, 21):**
    *   Targeted unit tests:
        `uv run --project py-polars-bigquery --group test pytest py-polars-bigquery/tests/unit/core/test_compiler_datatypes.py py-polars-bigquery/tests/unit/core/test_predicates.py py-polars-bigquery/tests/unit/core/test_query_executor.py py-polars-bigquery/tests/unit/core/test_read_api_executor.py py-polars-bigquery/tests/unit/test_read_bigquery.py`
    *   Full unit test suite:
        `uv run --project py-polars-bigquery --group test pytest py-polars-bigquery`
    *   Lint, formatting, and explicit stdlib-shadowing check (`A005` is not in Ruff's default rule set):
        `uv run --project py-polars-bigquery --group dev ruff check py-polars-bigquery`
        `uv run --project py-polars-bigquery --group dev ruff check --select A005 py-polars-bigquery/polars_bigquery/core/compiler/datatypes.py`
        `uv run --project py-polars-bigquery --group dev ruff format --check py-polars-bigquery`
    *   Verify no production code references `predicate_to_row_restriction` and every `compile_predicate` call passes `bq_types=` (covering `tests/benchmark` and `tests/system`):
        `rg -n "predicate_to_row_restriction|compile_predicate\(" py-polars-bigquery`
*   **Test Coverage Criteria:**
    *   Reflection check confirming explicit `_validate_node.registry` handlers for all 35 concrete leaf `ir.Expr` subclasses.
    *   Every cell of the 14×14 `_resolve_implicit_cast` matrix (with `implicit_casts={}`, `_COMMON_SUPERTYPE_CASTS`, and `_IS_IN_IMPLICIT_CASTS`), all 6 `Ternary` cases, all 4 rewrite-free `FLOAT64` comparison cases, and all post-rewrite `(NULL, NULL)` cases exercised with SQL assertions.
*   **Live Integration (deferred release gate — Follow-up #2):**
    *   Optional manual verification after PR 1A and PR 1B with `GOOGLE_CLOUD_PROJECT` configured: `uv run --project py-polars-bigquery --group test pytest py-polars-bigquery/tests/system/test_read_bigquery_integration.py` (confirming the line 392 direct `QueryScan` test passes). The full 14-type live test matrix is deferred to Follow-up #2 before release.
