# Schema-Aware Predicate Compiler (Minimal Type-Checking Pass)

*   **Author:** @tswast
*   **Status:** Implementation in progress (PR 1A: [`#130`](https://github.com/pola-rs/polars-bigquery-client/pull/130); PR 1B in review; release-gating Follow-ups #1–#3 pending)
*   **Created:** 2026-12-02
*   **Last updated:** 2026-12-18
*   **Related design docs:** [Row Predicate Pushdown](./polars_bigquery_scan_table_row_predicate_pushdown.md), [`Client.scan_query()`](./polars_bigquery_scan_query.md), [Linear `rewrite_boolean_when`](./polars_bigquery_boolean_when_rewriter.md), [Schema Mapping and Column Skipping](./polars_bigquery_schema_mapping_and_column_skipping.md)

--------------------------------------------------------------------------------

## Overview

`polars-bigquery-client` pushes Polars `.filter(...)` expressions down to BigQuery as Storage Read API `row_restriction` strings (for `Client.scan_table()`) and GoogleSQL pipe `|> WHERE` clauses (for `Client.scan_query()`). Both executors (`ReadApiExecutor` and `QueryExecutor`) always re-apply the original Polars filter locally on the returned Arrow batches. Pushdown therefore only needs to obey one soundness rule: **BigQuery must accept the SQL without errors and return a superset of the rows that Polars would keep locally.** Returning extra rows is acceptable because local Polars filtering removes them; returning fewer rows loses data, and emitting invalid SQL fails a valid Polars query.

Currently, the predicate compiler translates Polars expressions into GoogleSQL **without knowing the BigQuery type of any column**. This design specifies a minimal, rewrite-free change that makes predicate pushdown schema-aware:

1. Extract a BigQuery column-type map (`bq_types: Mapping[str, BQType]`) once at the scan boundary (`Client.scan_table()` and `Client.scan_query()`), using server metadata when `schema=None` and explicit dtype mapping otherwise.
2. Add an iterative validation pass between expression parsing and IR rewriting that checks every operator against those BigQuery types and replaces invalid, unsupported, or unsafe expressions with the `Unsupported()` IR sentinel node (which downstream passes drop from pushed SQL while marking the predicate inexact).

A rewrite-free pass resolves the `400 INVALID_ARGUMENT` and silent row-drop failures below without adding SQL literal emitters or AST-synthesis complexity (see [Alternative C](#alternative-c-bundling-all-validation-and-lowering-into-one-1400-loc-pr) for a comparison against bundling validation and lowering into one ~1,400-LOC PR). Two limitations remain outside this pass: explicit `schema=` under load-as-storage mode ([trust boundary](#explicit-schema-and-load-as-storage-extension-mode-trust-boundary)) and collated `STRING` columns (a pre-existing limitation; see [Risks & Mitigations](#risks--mitigations)).

Delivery is split across two sequential PRs (**PR 1A**, [`#130`](https://github.com/pola-rs/polars-bigquery-client/pull/130), for type-map propagation and unused-helper removal with no SQL behavior change; **PR 1B** for the validation pass, executor integration, and unit tests) with no public API changes. Public package release waits on the three release-gating follow-up PRs in [Future Improvements](#future-improvements) (see [Rollout & Rollback](#rollout--rollback) for PyPI upload-blocking and hotfix details).

*(Document-wide path convention: unless otherwise qualified, relative module paths live under `py-polars-bigquery/polars_bigquery/` and test paths live under `py-polars-bigquery/tests/`.)*

## The Problem

Polars serializes column references as bare names (`{"Column": "x"}`) without data types attached and reuses the same JSON operators across multiple types. A schema-blind compiler cannot separate valid pushdown from invalid SQL or silent row loss:

1. **Valid Polars queries fail with BigQuery `400 INVALID_ARGUMENT` errors:**
    *   **Integer bitwise operators:** Polars serializes integer bitwise `&`, `|`, and `~` identically to boolean `And`, `Or`, and `Not`. On an `INT64` column, the compiler emits `` (`i` AND 1) `` or `` (NOT `i`) ``, which BigQuery rejects (verified live against Storage Read API).
    *   **Non-numeric `fill_null(strategy="zero"|"one")`:** The parser replaces `"Zero"` and `"One"` with integer literals `0` and `1` (`IFNULL(col, 0)` / `IFNULL(col, 1)`), which succeeds for `INT64`, `FLOAT64`, and `NUMERIC` but fails with `400 INVALID_ARGUMENT` on `BOOL`, `STRING`, `BYTES`, `DATE`, `DATETIME`, `TIME`, `TIMESTAMP`, and semi-structured/nested columns (verified live on `BOOL` and `STRING`).
    *   **Semi-structured and nested ("opaque") columns:** Value comparisons, `is_in`, and string methods on `JSON`, `GEOGRAPHY`, `ARRAY`, and `STRUCT` columns produce invalid SQL (verified live: `` `j_col` = 'x' `` and `` `g_col` = 'x' `` fail on Storage Read API). When users enable **load-as-storage extension mode** (`polars.register_extension_type(..., as_storage=True)` or `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage`), Polars represents scalar `JSON` and `GEOGRAPHY` columns as `pl.String`, so equality and string filters (`==`, `.str.contains()`) are indistinguishable from plain string predicates unless BigQuery's column type is preserved.
    *   **Float predicates on invalid column types:** Calling `.is_nan()` on a `STRING` column fails with `400 INVALID_ARGUMENT` (verified live).
    *   **Incompatible mixed-type temporal operations:** Mixing any two distinct temporal types other than `{DATE, DATETIME}` (including `DATE`/`DATETIME` with `TIMESTAMP`/`TIME`, and `TIMESTAMP` with `TIME`) fails with `400 INVALID_ARGUMENT` on both Storage Read API and `jobs.query` (even though Polars 2.1.0 accepts `Date == Datetime(UTC)`). Implicit `DATE -> DATETIME` casting succeeds in both BigQuery and Polars.
    *   **Non-boolean roots:** A non-`BOOL` root expression (such as a bare `INT64` column or `STRING` expression) produces an invalid `WHERE` clause.

2. **Valid Polars queries silently drop rows (violating the superset invariant):**
    *   **`FLOAT64` `NaN` comparisons:** Polars defines a total order on floating-point values where `NaN` compares greater than every other float (including `+inf`) and `NaN == NaN` is `True`. BigQuery follows IEEE-754, where `NaN > c`, `NaN >= c`, `NaN == NaN`, and `1 < NaN` all evaluate to `FALSE`. For example, on `[1.0, 20.0, NaN, null]` in Polars 2.1.0, `pl.col("x") > 10.0` keeps `[20.0, NaN]`, whereas unmodified comparison SQL (`x > 10.0`, referred to below as "direct SQL") drops `NaN`. Local filtering cannot recover rows BigQuery already filtered out.
    *   **`NUMERIC` vs. `FLOAT64` comparisons:** Polars applies a lossy cast from `Decimal(38, 9)` to `Float64` when comparing against a `Float64` column or Python `float` literal, whereas BigQuery does not apply the same rounding. In live BigQuery and Polars 2.1.0, `NUMERIC '9007199254740993' = 9007199254740992.0` evaluates to `FALSE` in BigQuery and `True` in Polars, so pushing that filter drops matching rows.
    *   **`ARRAY` null checks in `scan_query`:** In BigQuery (verified live), `SELECT 1 AS id, CAST(NULL AS ARRAY<INT64>) AS arr` materializes as an empty array `[]` when exported over Arrow (so local Polars `pl.col("arr").is_not_null()` keeps row `1`), whereas pushing `` |> WHERE (`arr` IS NOT NULL) `` evaluates against the intermediate SQL `NULL` and **drops row `1`**.

3. **Lack of fallback-reason visibility:** Existing debug logs in the executors report only output bytes (`row_restriction_bytes`) or clause counts (`where_clauses`) without recording why a filter degraded to local evaluation. Operators investigating BigQuery scan-cost increases cannot tell which fallback category applied.

## Goals

*   **No compiler-induced `400 INVALID_ARGUMENT` errors:** Eliminate `400` errors on `scan_table` and `scan_query` for integer bitwise `&`/`|`/`~`, non-numeric `fill_null(strategy="zero"|"one")`, opaque columns (`JSON`, `GEOGRAPHY`, `ARRAY`, `STRUCT`), any mixed-type temporal pair other than `{DATE, DATETIME}`, incompatible cross-type `is_in`, float predicates (`is_nan`/`is_not_nan`/`is_infinite`/`is_finite`) on columns other than `FLOAT64`/`INT64`, and non-`BOOL` filter roots. This applies whenever BigQuery column types are known: all `schema=None` scans on uncollated columns, and accurate explicit-`schema=` scans excluding scalar `JSON`/`GEOGRAPHY` declared as `pl.String` (see [trust boundary](#explicit-schema-and-load-as-storage-extension-mode-trust-boundary)).
*   **Preserve the superset invariant (no silent row loss):** Ensure pushed BigQuery SQL returns the same rows as, or a superset of, Polars 2.1.0 local filtering on uncollated columns, including `FLOAT64` `NaN` comparisons, `NUMERIC` vs. `FLOAT64` comparisons, and `ARRAY` null checks in `scan_query`. Set `is_exact=False` on degraded filters (where `is_exact=True` means semantically equivalent SQL and `is_exact=False` means a safe superset, excluding boolean-rewrite absorbing-literal folds such as `False & ...` or `True | ...`; see [Risks & Mitigations](#risks--mitigations)) so `QueryExecutor` never pushes `LIMIT`/`OFFSET` past an inexact filter.
*   **Single scan-boundary column-type map (`bq_types`):** Compute `bq_types` once at the scan boundary with no extra BigQuery RPCs, preserving server `JSON` and `GEOGRAPHY` types on `schema=None` scans even under load-as-storage mode.
*   **Preserve valid existing pushdown (prioritizing partitioned and clustered columns):**
    *   *Preserved:* ingestion-time partition pruning (`_PARTITIONDATE`, `_PARTITIONTIME`) and clustered/partitioned scalar filters (`DATE`, `DATETIME`, `TIMESTAMP`, `INT64`, `STRING`, `BOOL`, and `NUMERIC` with integer literals or `NUMERIC` expressions). Also preserves implicit `DATE -> DATETIME` casting, partial pushdown in `And`/`Or`/boolean `when`, `IS NULL`/`IS NOT NULL` on `JSON`/`GEOGRAPHY`/`STRUCT`, float predicates (`is_nan`/`is_not_nan`/`is_infinite`/`is_finite`) on `FLOAT64` and `INT64`, numeric `fill_null(strategy="zero"|"one")`, `NUMERIC` `is_in` with integer lists, and direct `FLOAT64` `==`/`!=`/`<`/`<=` comparisons (and literal-on-left `c > x` / `c >= x`) against non-`NaN` numeric literals.
    *   *Degraded to local evaluation:* See [Cost & Billing Economics](#cost--billing-economics) for the list of previously pushed shapes degraded for soundness.
*   **No duplicated size guards or public API breaks:** Keep `Client.scan_table()` and `Client.scan_query()` signatures unchanged, and keep the 1 MB (`1_000_000`-byte) UTF-8 query and `row_restriction` size limits solely in `ReadApiExecutor` and `QueryExecutor`.
*   **Iterative execution and PII-safe diagnostics:** Run iteratively without Python recursion (handling trees deeper than Python's recursion limit) and follow the metadata-only `DEBUG` summary contract in [Observability & PII-Safe Logging](#observability--pii-safe-logging).
*   **Document the explicit-`schema=` trust boundary:** Update `Client.scan_table()` and `Client.scan_query()` docstrings in PR 1B to warn callers that explicit `schema=` skips server metadata discovery and is trusted unchecked (via Polars' `register_io_source` default `validate_schema=False`). Declaring scalar `JSON` or `GEOGRAPHY` as `pl.String` under load-as-storage mode, or supplying inaccurate scalar dtypes (including stale schemas after DDL drift), can cause `400` errors or silent row drops.

## Non-Goals

Canonical specifications for all follow-up work live in [Future Improvements](#future-improvements):

*   **Release-gating follow-ups:** Follow-up #1 (`FLOAT64` `NaN` comparison lowering), Follow-up #2 (live BigQuery system tests and full pushdown documentation), and Follow-up #3 (`DecimalLiteral` emitter for exact fractional `NUMERIC` pushdown).
*   **Deferred post-release:** Remaining literal emitters (`BytesLiteral` and `TimeLiteral` — neither of which is currently pushed) and post-parse non-numeric `fill_null(strategy="zero"|"one")` lowering via a future `FillNullWithStrategy` IR node (non-numeric strategy fills previously failed in BigQuery with `400 INVALID_ARGUMENT`, which PR 1B stops). Also deferred: nested element/field pushdown (`.list.*`, `.struct.*`, `IN UNNEST(arr_col)`), optional `CAST(n AS FLOAT64)` lowering for `NUMERIC` vs. Python `float`, aggregates and ordering pushdown, `TableFieldSchema.collation` handling, and Python-version-paired Polars CI expansion.

Explicitly rejected:

*   **`INT64` `is_nan`/`is_not_nan`/`is_infinite`/`is_finite` constant lowering:** Unnecessary because BigQuery accepts `IS_NAN(INT64)` and `IS_INF(INT64)` with Polars 2.1.0 parity.
*   **Public `bq_types=` parameter, schema mutation, or disabling `STRING` pushdown:** Keep `Client.scan_table()` / `Client.scan_query()` free of `bq_types=`, avoid rewriting extension dtypes (`polars_bigquery.dtypes.JSON`/`GEOGRAPHY`) in a user-supplied `schema=`, and keep `STRING` pushdown enabled under load-as-storage mode.
*   **Duplicate 1 MB `row_restriction` size limit:** Do not duplicate the ceiling inside compiler or test-only helpers (such as `predicate_to_row_restriction`, which PR 1B moves to unit tests).

## Open Questions

All semantic and API rules have been verified via offline Polars 2.1.0 checks and live BigQuery probes (`bigframes-dev`, 2026-12-02, 2026-12-03, and 2026-12-18; ephemeral schemas dropped after each run; see [BigQuery and Polars 2.1.0 Verification Results](#bigquery-and-polars-210-verification-results)). No unprobed semantic open questions remain. The previously queued live checks — `NUMERIC IN (1, 2)` on `jobs.query` pipe `|> WHERE`, `{INT64, NUMERIC}` comparisons/`Coalesce`/`FillNull`/`Ternary`/`When` (including parameterized `NUMERIC(10, 2)`), and `BYTES`/`TIME`/`BOOL` ordering — plus post-rewrite compound boolean `NULL` shapes (`(NULL OR NULL) IN (TRUE)`, `(NULL OR NULL) = TRUE`, etc.), `{INT64, FLOAT64}` combinators, and all eight `NaN`-safe `FLOAT64`-vs-`INT64` column comparisons all matched Polars 2.1.0 on both Storage Read API `row_restriction` and `jobs.query` pipe `|> WHERE` (73/73 parity checks, plus 2/2 expected `NaN` row drops on unlowered `f > i` and `i < f`). Follow-up #2 still codifies these into an automated 14-type live system-test suite prior to release.

## Critical User Journeys (CUJs)

`Client.scan_query()` pushes filters only when `maintain_order=False`; `maintain_order=True` bypasses pipe-clause rewriting to preserve row order.

### CUJ 1: Filtering with integer bitwise operators or non-numeric `fill_null(strategy="zero"|"one")`

*   **Given:** A BigQuery table or query scanned via `client.scan_table()` or `client.scan_query(..., maintain_order=False)` containing `INT64` column `flags` and `STRING` column `label`.
*   **When:** The user runs `.filter((pl.col("flags") & 1) == 1)` or `.filter(pl.col("label").fill_null(strategy="zero") == "")`.
*   **Then:** The compiler degrades the invalid sub-expression to `Unsupported()` instead of emitting `` (`flags` AND 1) `` or `` IFNULL(`label`, 0) ``. BigQuery executes without a `400 INVALID_ARGUMENT` error, returns a valid superset of rows, and Polars evaluates the exact filter locally.

### CUJ 2: Filtering on `FLOAT64` columns with `NaN` values or `NUMERIC` columns with floats

*   **Given:** A BigQuery table or query scanned via `client.scan_table()` or `client.scan_query(..., maintain_order=False)` containing `FLOAT64` columns `price` (`[1.0, 20.0, NaN, NULL]`) and `other_price`, and a `NUMERIC` column `amount` (`[9007199254740993.000000000]`).
*   **When:** The user evaluates:
    1. `.filter(pl.col("price") < 10.0)` or `.filter(pl.col("price") == 10.0)` or `.filter(pl.col("price") != 10.0)`
    2. `.filter(pl.col("price") > 10.0)` or `.filter(pl.col("price") > pl.col("other_price"))`
    3. `.filter(pl.col("amount") == float(2**53))`
*   **Then:** Case (1) pushes down direct SQL (`is_exact=True`) matching Polars. Cases (2) and (3) degrade to local Polars evaluation (`is_exact=False`, blocking `QueryExecutor` post-filter `LIMIT` pushdown), so neither `NaN` nor `9007199254740993` rows are dropped.

### CUJ 3: Filtering on `JSON`, `GEOGRAPHY`, `STRUCT`, and `ARRAY` columns (including load-as-storage mode)

*   **Given:** A BigQuery table or query containing `JSON` column `payload`, `GEOGRAPHY` column `geo`, `STRUCT` column `meta_struct`, and `ARRAY` column `tags_arr` is scanned with `schema=None` (metadata or dry-run discovery), optionally with `polars.register_extension_type("google:sqlType:json", as_storage=True)` so `payload` loads as `pl.String`.
*   **When:** The user filters with `pl.col("payload").str.contains("foo")`, `pl.col("payload").is_not_null()`, `pl.col("geo").is_null()`, `pl.col("meta_struct").is_not_null()`, or `pl.col("tags_arr").is_not_null()`.
*   **Then:** `payload.str.contains("foo")` degrades to local evaluation because server metadata recorded `payload` as `BQType.JSON` (no `400` error). Null checks on `payload`, `geo`, and `meta_struct` push down as `IS NULL`/`IS NOT NULL`. `tags_arr.is_not_null()` degrades to local evaluation so `CAST(NULL AS ARRAY<T>)` rows in `scan_query` (materialized as `[]` in Arrow) are preserved.

### CUJ 4: Partial pushdown and ingestion-time partition pruning

*   **Given:** An ingestion-time daily-partitioned table scanned via `client.scan_table()` with `_PARTITIONDATE` (`DATE`) and a `JSON` column `payload`.
*   **When:** The user runs `.filter((pl.col("_PARTITIONDATE") == date(2026, 1, 1)) & (pl.col("payload") == "{}"))`.
*   **Then:** The `JSON` equality degrades to `Unsupported()`, while `_PARTITIONDATE` (recorded in server `bq_types` as `BQType.DATE`) still pushes down as `` (`_PARTITIONDATE` = DATE(TIMESTAMP_SECONDS(20454 * 86400))) `` with `is_exact=False`, preserving partition pruning while keeping local residual filtering.

### CUJ 5: Explicit `schema=` under load-as-storage extension mode

*   **Given:** A user calls `client.scan_table(..., schema={"payload": pl.String})` to skip the `tables.get` metadata call on a table whose `payload` column has BigQuery type `JSON` while load-as-storage mode (`as_storage=True`) is enabled.
*   **When:** The user consults the `scan_table` or `scan_query` docstring.
*   **Then:** The docstring warns that passing `pl.String` for scalar `JSON` or `GEOGRAPHY` skips server metadata and treats the column as `STRING` during filter pushdown, listing the workaround options (summarized in [Explicit `schema=` and Load-as-Storage Extension Mode Trust Boundary](#explicit-schema-and-load-as-storage-extension-mode-trust-boundary)).

### CUJ 6: Diagnosing unexpected pushdown fallback

*   **Given:** An operator investigates increased BigQuery bytes scanned after adding a filter and enables `DEBUG` logging on `polars_bigquery`.
*   **When:** The scan compiles and executes the filter.
*   **Then:** `polars_bigquery.core.compiler.datatypes` emits a single bounded, metadata-only `DEBUG` summary of root-cause `(node_class, reason_code, tag_names)` counts (per [Observability & PII-Safe Logging](#observability--pii-safe-logging)).

## Technical Plan (Architecture)

The design adds two layers without changing public `Client` signatures:

1. **BigQuery column-type extraction and propagation (PR 1A):** Compute a defensively copied, read-only `Mapping[str, BQType]` once at the scan boundary (`core/schema.py` for server-discovered schemas; `core/types.py` for explicit user schemas) and attach it to `TableScan` and `QueryScan` in `core/plan.py`.
2. **Rewrite-free iterative validation pass (PR 1B):** Keep `core/compiler/_traversal.py` focused on generic IR traversal and child reconstruction (free of `core/types.py` and `polars`), and place shared `ListLiteral` scalar-element validation in `core/compiler/_literals.py` for the parser and validation pass. Insert `validate_ir_types(root, *, bq_types)` in `core/compiler/datatypes.py` between `json_to_ir` and `rewrite_ir`, require keyword-only `bq_types` on internal compiler entry points, and pass `source.bq_types` from `ReadApiExecutor` and `QueryExecutor`.

### Compilation Pipeline

```mermaid
flowchart TD
    PolarsExpr["Polars pl.Expr"] --> Serialize["meta.serialize (JSON)"]
    Serialize --> Parse["Stage 1: json_to_ir (parser/)"]
    Parse --> TypeCheck["Stage 2 (NEW): validate_ir_types (datatypes.py)"]
    BQTypes["bq_types: Mapping[str, BQType]"] --> TypeCheck
    TypeCheck --> Rewrite["Stage 3: rewrite_ir (rewriter/)"]
    Rewrite --> SQL["Stage 4: compile_ir_conjuncts_to_sql (sql/)"]
    SQL --> Exec["Stage 5: Executors (read_api.py / query.py) + 1 MB length guard"]
    Exec --> Local["Local Polars residual filter (always re-applied)"]
```

| Stage | Module | Traversal | Input -> Output | Failure / Guardrail Invariant |
| :--- | :--- | :--- | :--- | :--- |
| 1. Parse | `core/compiler/parser/` | Iterative BFS | Polars JSON `dict` -> `ir.Expr` | Caps input at `MAX_AST_NODES = 10_000`; range-checks `INT64` literals `[-(2**63), 2**63 - 1]`, dates, timestamps, and `ListLiteral` bounds (sharing scalar-element validation with Stage 2 via `core/compiler/_literals.py`). Unknown operators become `Unsupported` (which may retain child `operands` when an IR node constructor fails). |
| 2. Validate (new) | `core/compiler/datatypes.py` | Iterative reverse-BFS (`core/compiler/_traversal.py`) | `(ir.Expr, bq_types)` -> `ir.Expr` | Rewrite-free in PR 1B (never synthesizes new IR operators or rewrites IR expressions; sole schema-aware stage emitting IR that is SQL-sound given Stage 3/4's `Unsupported` and `NullLiteral` lowering/drop guards). Follow-up #1 adds bounded `FLOAT64` `NaN` comparison lowering here before Stage 3 so `rewriter/` stays free of `core/types.py` and `polars`. Skips descendants of pre-existing `Unsupported` nodes, replaces invalid or unsafe nodes with bare `Unsupported()` (no operands), and enforces `BQType.BOOL` at the root. |
| 3. Rewrite | `core/compiler/rewriter/` | Iterative BFS | `ir.Expr` -> `ir.Expr` | Schema-free `Expr -> Expr` rewrites (zero `core/types.py` or `polars` imports). Runs `rewrite_boolean_when` (which dynamically computes its remaining budget from `20_000` minus input AST weight), `rewrite_boolean_literals`, `rewrite_when`, and `rewrite_de_morgan`. Preserves partial pushdown on `Unsupported()` children kept by Stage 2. |
| 4. Emit SQL | `core/compiler/sql/` | Iterative reverse-BFS + explicit `And` stack | `ir.Expr` -> `(tuple[str, ...], is_exact)` | Unchanged pure IR-to-SQL serializer (zero `core/types.py` or `polars` imports). Drops bare top-level `NullLiteral` conjuncts (`is_exact=False`) and all-`NULL` `Ternary`/`When` trees; drops inexact children inside non-monotone operators (`Not`, comparisons, `Ternary`, `When`, `IsIn`). |
| 5. Execute | `core/executors/read_api.py`, `core/executors/query.py` | `O(K log K)` max-heap pruning dropping largest top-level `AND` conjuncts (`K` = conjunct count) | `PlanNode` -> Arrow stream -> local Polars residual plan | Sole owner of the `1_000_000`-byte UTF-8 ceilings (`MAX_ROW_RESTRICTION_BYTES` and `MAX_UNRESOLVED_SQL_BYTES`). `QueryExecutor` sets `partial_filter_barrier = True` whenever `is_exact=False` to block post-filter `LIMIT`/`OFFSET` pushdown. |

### `bq_types` Extraction and Propagation

*(Type extraction and propagation ship in **PR 1A**; docstring updates ship in **PR 1B**.)*

The existing `BQType` enum and `OPAQUE_BQ_TYPES` constant in [`core/types.py`](../../py-polars-bigquery/polars_bigquery/core/types.py) define a closed set of **14 supported BigQuery types**:

*   **10 scalar types:** `BOOL`, `INT64`, `FLOAT64`, `NUMERIC`, `STRING`, `BYTES`, `DATE`, `DATETIME`, `TIME`, `TIMESTAMP`.
*   **4 opaque types (`OPAQUE_BQ_TYPES`):** `JSON`, `GEOGRAPHY`, `ARRAY`, `STRUCT`. *(Unsupported BigQuery types such as `BIGNUMERIC`, `INTERVAL`, and `RANGE` are excluded from `BQType`.)*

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

    ESM --> TS["TableScan(table_ref, schema, bq_types=...)"]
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
| `scan_table(schema=None)` | `tables.get` REST metadata via `extract_schema_metadata()` | 0 | Server `BQType.JSON` / `BQType.GEOGRAPHY` preserved even when Polars dtype is `pl.String`. `mode="REPEATED"` yields `BQType.ARRAY`. | Unsupported fields are omitted from both `polars_schema` and `bq_types` (matching existing warning/skip behavior). |
| `scan_query(schema=None)` | `jobs.query` dry-run `bigquerySchema.fields` via `extract_schema_from_fields()` | 0 | Server `BQType.JSON` / `BQType.GEOGRAPHY` preserved even when Polars dtype is `pl.String`. `mode="REPEATED"` yields `BQType.ARRAY`. | Raises `UnsupportedTypeError` (existing strict behavior; no skipping). |
| `scan_table(schema=...)` | Explicit user `schema` via `polars_schema_to_bq_types()` | 0 | Default generic `pl.Extension(...)` and registered extension subclasses (`polars_bigquery.dtypes.JSON`/`GEOGRAPHY`) map to `BQType.JSON`/`BQType.GEOGRAPHY`. Scalar `pl.String` maps to `BQType.STRING` (see [trust boundary below](#explicit-schema-and-load-as-storage-extension-mode-trust-boundary)). `pl.List(pl.String)` maps to `BQType.ARRAY`. | `polars_schema_to_bq_types` omits columns where `polars_dtype_to_bq_type` returns `None` (for example, `pl.Categorical`, `pl.Duration`, `pl.Decimal(38, 2)`, unknown extensions), so references to those columns fail closed to `Unsupported()`. |
| `scan_query(schema=...)` | Explicit user `schema` via `polars_schema_to_bq_types()` | 0 | Same as `scan_table(schema=...)`. | Same as `scan_table(schema=...)`. |

#### Single-Pass Server Extraction (`core/schema.py`)

Extract `(DataType, BQType)` in one pass over each REST `TableFieldSchema` so Polars and BigQuery type tables cannot diverge:

*   Check `mode == "repeated"` (case-insensitively) **first** so `ARRAY<JSON>`, `ARRAY<GEOGRAPHY>`, and repeated scalars/structs map to `BQType.ARRAY` while preserving the outer Arrow extension wrapping built for repeated `JSON`/`GEOGRAPHY` in `DataType`.
    *   *Arrow extension background (see [Schema Mapping and Column Skipping](./polars_bigquery_schema_mapping_and_column_skipping.md)):* Polars 2.0+ loads Arrow extension columns in three modes — **default mode** (`load_as_extension`, generic `pl.Extension(...)`), **registered extension subclasses** (`polars_bigquery.dtypes.JSON`/`GEOGRAPHY`), or **load-as-storage mode** (`as_storage=True` / `load_as_storage`, plain storage `pl.String`). For `ARRAY<JSON>` and `ARRAY<GEOGRAPHY>`, BigQuery's Arrow IPC stream places extension metadata on the **outer** Arrow `List` field rather than the inner `String` element, so Polars represents them as `pl.Extension(..., pl.List(pl.String))`.
*   Attach a read-only `bq_types: Mapping[str, BQType]` to `ExtractedSchema`, including `"_PARTITIONDATE": BQType.DATE` and `"_PARTITIONTIME": BQType.TIMESTAMP` under the existing physical- and skipped-column collision checks.
*   Replace `extract_polars_schema_from_fields` with `extract_schema_from_fields(...) -> ExtractedSchema` for `scan_query(schema=None)` (keeping a local compatibility wrapper inside `unit/core/test_schema.py`).

#### Explicit-Schema Conversion (`core/types.py`)

Add `polars_schema_to_bq_types(schema: pl.Schema) -> dict[str, BQType]`, delegating each column to [`polars_dtype_to_bq_type`](../../py-polars-bigquery/polars_bigquery/core/types.py) and omitting `None` entries. One-to-one dtypes (`Boolean`, `String`, `Binary`, `Date`, `Time`, `List`, `Struct`) map directly to their corresponding `BQType`; the table below highlights conditional and multi-dtype mappings:

| Polars Dtype Family | Mapped `BQType` | Notes |
| :--- | :--- | :--- |
| Signed/unsigned integers (`Int8`..`Int128`, `UInt8`..`UInt64`) | `INT64` | BigQuery exports signed `INT64`; integer literals are bounds-checked to `[-(2**63), 2**63 - 1]` during parsing. |
| Floating-point (`Float32`, `Float64`) | `FLOAT64` | Both map to BigQuery `FLOAT64`. |
| `Decimal(p, s)` | `NUMERIC` | Mapped only when `p <= 38`, `0 <= s <= 9`, `s <= p`, and `p - s <= 29` (`Decimal(38, 2)` returns `None` because `38 - 2 = 36 > 29`; `Decimal(9, 9)` maps to `NUMERIC`). |
| `Datetime` (timezone-naive / timezone-aware) | `DATETIME` / `TIMESTAMP` | Naive (`time_zone=None`) maps to `DATETIME`; timezone-aware maps to `TIMESTAMP`. |
| `JSON` / `GEOGRAPHY` extensions (scalar `String` / repeated `List(String)`) | `JSON` / `GEOGRAPHY` / `ARRAY` | Repeated extension storage maps to `ARRAY`. |

Unused Polars dtype-inspection helpers in `core/types.py` are removed in PR 1A so `Mapping[str, BQType]` is the sole compiler contract (see [Detailed Implementation Plan](#detailed-implementation-plan)).

#### Explicit `schema=` and Load-as-Storage Extension Mode Trust Boundary

*(Docstring updates ship in **PR 1B**.)*

Polars `pl.Schema` carries no per-column custom metadata. Under load-as-storage mode (`as_storage=True` or `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage`), Arrow streams yield `pl.String` for scalar `JSON` and `GEOGRAPHY` columns, so declaring `polars_bigquery.dtypes.JSON` in `schema=` does not match the returned `pl.String` batches. When a caller passes an explicit `schema={"payload": pl.String}` to skip server metadata RPCs, the client maps `pl.String` to `BQType.STRING`, so string or comparison filters on `payload` push down and fail in BigQuery with `400 INVALID_ARGUMENT`. Likewise, because `register_io_source` keeps Polars' `validate_schema=False` default, explicit scalar `schema=` dtypes are trusted unchecked and govern pushdown safety: inaccurate scalar dtypes or table DDL drift (such as `INT64 -> FLOAT64`) can cause `400` errors or silent `NaN` row drops.

The `scan_table` and `scan_query` docstrings document both risks alongside load-as-storage guidance, advising callers to omit `schema=` for server metadata discovery, opt out of load-as-storage mode for extension dtypes, disable all predicate pushdown via `QueryOptFlags(predicate_pushdown=False)` (noting this also disables partition and cluster pruning), or — on `scan_query` — cast to `STRING` in SQL (`TO_JSON_STRING`/`ST_ASTEXT`/`ST_ASGEOJSON`) or keep `maintain_order=True`. Concrete docstring bullets live in [Item 4](#4-py-polars-bigquerypolars_bigquery_read_bigquerypy-modify--pr-1a--pr-1b).

`ARRAY<JSON>` and `ARRAY<GEOGRAPHY>` remain protected under load-as-storage mode because `pl.List(pl.String)` maps to `BQType.ARRAY`.

### PlanNode, Compiler, and Executor Contracts

*(Plan node changes ship in **PR 1A**; compiler entry points and executor integration ship in **PR 1B**. Concrete helper signatures and dataclass mechanics live in the [Detailed Implementation Plan](#detailed-implementation-plan).)*

`Client.scan_table()` and `Client.scan_query()` register a Python `source_generator` callback via Polars' `register_io_source`. When `.collect()` runs, the callback wraps the scan's leaf plan node (`TableScan` or `QueryScan`) in a linear `PlanNode` chain of pushed `Filter`, `Slice`, and `Project` operators, compiles the plan through `ReadApiExecutor` or `QueryExecutor` to execute the BigQuery request, and always re-applies any residual `Filter` locally over yielded Arrow batches.

#### Plan Nodes (`core/plan.py`)

Both leaf scan nodes store a validated, defensively copied, read-only `Mapping[str, BQType]` (required keyword-only, no default). Validation raises `TypeError` on non-`Mapping` values, non-`str` keys, and non-`BQType` values, raises `ValueError` on keys not present in the scan's schema or columns, and allows partial subsets of the scan's columns (including `{}`, when all explicit-schema columns have unmapped Polars dtypes and references to them fail closed).

*   **`TableScan`:** Retains `schema: pl.Schema` (required for zero-column fallback projections, which read one column when an operation such as `.len()` requests zero columns). Both `schema=None` and explicit-`schema=` paths pass `bq_types` explicitly (`extracted.bq_types` or `polars_schema_to_bq_types(polars_schema)`). Remains unhashable.
*   **`QueryScan`:** Internal plan node (not exported from `polars_bigquery.__init__`). Does **not** add `schema: pl.Schema` (unused by `QueryExecutor`). Requires keyword-only `bq_types` to prevent silent full-table-scan regressions when an internal caller omits column types, and is unhashable (consistent with `TableScan` and `Filter`; `QueryScan` is never hashed in production).

#### Internal Compiler Entry Points (`core/compiler/`)

Every internal compiler entry point requires keyword-only `bq_types: Mapping[str, BQType]` (never `pl.Schema`, never optional); `CompiledPredicate` holds the emitted SQL `(conjuncts, is_exact)` pair:

```python
def validate_ir_types(root: Expr, *, bq_types: Mapping[str, BQType]) -> Expr: ...
def _json_expr_to_compiled_predicate(
    expr_json: dict[str, Any], *, bq_types: Mapping[str, BQType]
) -> CompiledPredicate: ...
def compile_predicate(
    predicate: pl.Expr, *, bq_types: Mapping[str, BQType]
) -> CompiledPredicate: ...
```

Passing a non-`Mapping` `bq_types` raises `TypeError` eagerly at entry to `compile_predicate`, `_json_expr_to_compiled_predicate`, and `validate_ir_types` (before predicate serialization or JSON/IR parsing, so `compile_predicate`'s `except (RecursionError, json.JSONDecodeError, pl.exceptions.PolarsError):` handler cannot mask a caller's `TypeError` on an unserializable expression, while serialization errors and `RecursionError` on valid `Mapping` inputs still fall back to empty `CompiledPredicate((), False)` with zero data loss). Looking up a referenced `Column` whose `bq_types` value is not a `BQType` (including explicit `{"col": None}`) raises `TypeError`. The test-only `predicate_to_row_restriction` wrapper is removed from production code and `__all__` (moved into unit tests).

#### Executor Integration (`core/executors/`)

*   `compile_read_api_plan` and `compile_query_plan` pass `bq_types=source.bq_types` into `compiler.compile_predicate(...)`.
*   Neither `CompiledReadApiPlan` nor `CompiledQueryPlan` gains new fields: `QueryExecutor` already uses per-filter `compiled_pred.is_exact` to set `partial_filter_barrier = True`, and existing executor `DEBUG` summaries remain unchanged.

### Validation Pass Design (`core/compiler/datatypes.py`)

*(Ships in **PR 1B**.)*

Stage 2 validates each IR node bottom-up against `bq_types`, replacing invalid or unsafe subtrees with bare `Unsupported()` without synthesizing new IR operators or rewriting IR expressions.

#### BigQuery and Polars 2.1.0 Verification Results

The rules below were verified against Polars 2.1.0 and live BigQuery probes (`bigframes-dev`, 2026-12-02, 2026-12-03, and 2026-12-18; ephemeral schemas dropped after each run) across Storage Read API `row_restriction` and `jobs.query` pipe `|> WHERE`:

| Check | Live BigQuery Result (Storage Read API & `jobs.query`) | Polars 2.1.0 Result | Rule |
| :--- | :--- | :--- | :--- |
| `SELECT 1, CAST(NULL AS ARRAY<INT64>) AS arr` + `\|> WHERE (arr IS NOT NULL)` | Arrow exports `[]`; `\|> WHERE arr IS NOT NULL` drops row `1`. | Local `arr.is_not_null()` keeps row `1` (`[]`). | Degrade `BQType.ARRAY` on **all** operators, including `IsNull`/`IsNotNull`. |
| `JSON`, `GEOGRAPHY`, `STRUCT` with `IS NULL` / `IS NOT NULL` | Succeeded on both backends; separates SQL `NULL` from JSON `'null'` and `STRUCT(NULL, NULL)`. `j_col = 'x'` and `g_col = 'x'` fail with `400`. | Matches. | Allow `IsNull`/`IsNotNull` on `JSON`, `GEOGRAPHY`, `STRUCT`; degrade all other operators. |
| `IS_NAN(int_col)` and `IS_INF(int_col)` | Succeeded on both backends via `INT64 -> FLOAT64` implicit cast (`NULL -> NULL`). `IS_NAN(s_col)` returns `400`. | `Int64.is_nan()`/`is_infinite()` -> `[False, None]`; `Decimal`/`String` raise `InvalidOperationError`. | Allow `{FLOAT64, INT64}` on `IsNan`/`IsNotNan`/`IsInfinite`/`IsFinite`; degrade all other types. |
| `INT64` vs. `FLOAT64` at `2**53` (`9007199254740993 = 9007199254740992.0`) and `Coalesce`/`FillNull`/`Ternary`/`When` | `TRUE` on both backends (`>` is `FALSE`); 11/11 `COALESCE`/`IFNULL`/`IF`/`CASE WHEN` checks succeeded on both backends (2026-12-18). | Matches (`True` for `=`, `False` for `>`, 11/11 combinators). | Allow `{INT64, FLOAT64} -> FLOAT64` implicit cast on comparisons, `Coalesce`, `FillNull`, and `Ternary`; follow the [4-case `FLOAT64` rule below](#rewrite-free-float64-comparison-4-case-rule). |
| `{INT64, NUMERIC}` (`NUMERIC(38, 9)` and parameterized `NUMERIC(10, 2)` vs. `INT64` across `==`, `!=`, `<`, `<=`, `>`, `>=`, `2**53 + 1`, `INT64` bounds, `coalesce`, `fill_null`, `when`, `is_in`) | 24/24 `NUMERIC(38, 9)` checks (including `INT64_MIN`/`INT64_MAX`, `2**53 + 1`, and `jobs.query` pipe `\|> WHERE` `n IN (1, 2)`) and 4/4 `NUMERIC(10, 2)` checks succeeded on both backends with zero precision loss (2026-12-18). | Matches all 28/28 checks (exact `Decimal(38, s)` widening; note `read_table` exports `NUMERIC(10, 2)` as `Decimal(10, 2)` and still matches `n10 < INT64_MAX` without overflow). | Allow symmetric `{INT64, NUMERIC} -> NUMERIC` implicit cast on comparisons, `Coalesce`, `FillNull`, and `Ternary`, and asymmetric `(NUMERIC, INT64)` on `IsIn`. |
| `NUMERIC` vs. `FLOAT64` at `2**53` (`NUMERIC '9007199254740993' = 9007199254740992.0`) | `FALSE` in BigQuery. | `True` in Polars (lossy `Decimal -> Float64`). | Degrade `NUMERIC` + `FLOAT64` on all operators. |
| `DATE` vs. `DATETIME` (`dt >= DATE(...)`, `d = dt`, `COALESCE`, `IFNULL`, `IF`, `CASE WHEN`) | All succeeded on both backends, implicitly casting `DATE` to `DATETIME` (`00:00:00`), returning the same rows as Polars. | Matches (`Date` widens to `Datetime`). `dt.is_in([date])` raises `InvalidOperationError`. | Keep `BQType.DATE` and `BQType.DATETIME` separate with no general type merge. Opt into `DATE -> DATETIME` implicit casting explicitly per verified operator (`Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq`, `Coalesce`, `FillNull`, `Ternary`); keep `IsIn` same-type. |
| `DATE`/`DATETIME` vs. `TIMESTAMP`/`TIME` (`d = ts`, `dt = ts`, `d = t`, `dt = t`) | All fail with `400 INVALID_ARGUMENT` (`No matching signature`) on both backends. | `dt == Datetime(UTC)` raises `SchemaError`; `d == Datetime(UTC)` returns `Boolean`. | Degrade all mixed-type temporal pairs other than `{DATE, DATETIME}`. |
| `FLOAT64` vs. non-`NaN` non-null literal `c` | `NaN == c`: `FALSE`; `NaN != c`: `TRUE`; `NaN < c`: `FALSE`; `NaN <= c`: `FALSE`; `NaN > c`: `FALSE`; `NaN >= c`: `FALSE`; `1 < NaN`: `FALSE`. | `NaN == c`: `False`; `NaN != c`: `True`; `NaN < c`: `False`; `NaN <= c`: `False`; `NaN > c`: `True`; `NaN >= c`: `True`; `1 < NaN`: `True`. | Direct SQL only for the `NaN`-safe directions against non-`NaN` numeric literals; degrade all others per the [4-case `FLOAT64` rule below](#rewrite-free-float64-comparison-4-case-rule). |
| `CAST('nan' / 'inf' / '-inf' AS FLOAT64)` (`IS_NAN`, `IFNULL(i, nan) = 5.0`, `COALESCE(i, nan) IS NULL`, `f op ±inf`) | All succeeded on both backends: `IS_NAN(nan)` keeps all rows, `IFNULL(i, nan) = 5.0` keeps only rows with `i = 5`, `COALESCE(i, nan) IS NULL` keeps no rows, `f < / <= / = inf` and `f != -inf` match; `f > -inf` drops the `NaN` row. | Matches all except `f > -inf` (keeps `NaN` row, already degraded by `>` rule). Polars 2.1.0 serializes scalar `nan`/`±inf` as JSON `null`, so this rule governs direct IR/JSON inputs and future Polars versions. | Degrade `FloatLiteral(nan)` directly to `Unsupported()` at the leaf in PR 1B (unreachable from Polars 2.1.0 `.filter()`, safe interim fallback on `main` until Follow-up #1 replaces it). Allow `±inf` as non-`NaN` numeric literals under the 4-case rule. |
| `BYTES`, `TIME`, and `BOOL` ordering (`=`, `!=`, `<`, `<=`, `>`, `>=`) | 18/18 checks (6 per type) succeeded on both backends (2026-12-18), including unsigned byte order (`\x00 < \x7f < \x80 < \xff`), empty/prefix `BYTES`, microsecond `TIME`, `FALSE < TRUE`, and `NULL`s. | Matches all 18/18 checks. | Allow same-type comparisons on `BYTES`, `TIME`, and `BOOL`. |
| `f_col` vs. `i_col` column comparisons (with `NaN`, `±inf`, `NULL`, and `2**53` vs. `2**53 + 1`) | All 8 `NaN`-safe directions (`f ==/!=/</<= i`, `i ==/!=/>/>= f`) matched on both backends (2026-12-18; earlier probe also verified `f < i` and `f != i` on `(NaN, NULL)`). Unlowered `f > i` and `i < f` dropped `NaN` rows as expected. | Matches on the 8 `NaN`-safe directions; keeps `NaN` rows on `f > i` and `i < f`. | Deferred to Follow-up #1 to keep PR 1B's literal-only rule narrow (8 safe directions can emit direct SQL without lowering). |
| `IFNULL(col, 0) = 0` (`fill_null(strategy="zero"\|"one")`) | `INT64`, `NUMERIC`, and `FLOAT64` succeed; `BOOL` and `STRING` fail with `400`. | Numeric fills `0`/`1`; `Boolean` fills `False`/`True`; `String`/`Binary` fills `""`/`b""` (`zero`) and raises `InvalidOperationError` (`one`); temporal fills epoch + `0`/`1` unit. | Allow `INT64`, `FLOAT64`, `NUMERIC`; degrade all non-numeric types. *(Explicit `Decimal(p, s)` with `p == s` cannot represent `1` and fails locally in Polars with `ComputeError`.)* |
| `IsIn` across numeric types | `n_col IN (1, 2)` (plus `NOT (n_col IN (1, 2))`, `2**53 + 1`, `INT64_MIN`, and `NUMERIC(10, 2)`) succeeds on both Storage Read API and `jobs.query` pipe `\|> WHERE` (2026-12-18); `NaN IN (1.0, 2.0)` is `FALSE`. | `Decimal.is_in([1, 2])` succeeds (matching `2**53 + 1` and `INT64_MIN`); `Float64.is_in([1, 2])`, `Int64.is_in([1.0, 2.0])`, and `Decimal.is_in([1.0])` raise `InvalidOperationError`. | Same-type non-opaque match (LHS == list element) **plus** `NUMERIC` LHS with `INT64` list elements. Degrade all other mixed-type pairs and opaque LHS. |
| `(BOOL & NULL)` / `(BOOL \| NULL)` and compound `(NULL OR NULL)` / `(NULL AND NULL)` shapes | `TRUE AND NULL` = `NULL`, `FALSE AND NULL` = `FALSE`; 8/8 compound shapes — `(NULL OR NULL)`, `((NULL OR NULL) IN (TRUE))`, `((NULL OR NULL) = TRUE)`, `((NULL OR NULL) != TRUE)`, `(NOT (NULL OR NULL))`, `((NULL AND NULL) = FALSE)` returning `[]`, and `((NULL OR NULL) IS NULL)` / `((NULL AND NULL) IS NULL)` returning all rows — succeeded on both backends (2026-12-18, no `400`). | `[True, False, None] & None` -> `[None, False, None]`; `.is_null()` -> `[True, False, True]`. Bool-typed `((True & None) \| (True & None))` and all 8 derived shapes match. | Allow `(BOOL, NULL)` and `(NULL, BOOL)` in `And`/`Or`; degrade `(NULL, NULL)` and concrete non-`BOOL` at Stage 2. Leave Stage 4 `core/compiler/sql/boolean.py` unmodified (post-rewrite `BOOL`-typed compound `NULL` shapes execute without error with Polars parity). |

#### Three Node Type Tags

Each evaluated IR node carries a validated expression, a type tag in one of **three categories**, an unsupported-presence flag (`True` when the node itself is or contains `Unsupported()`), and a `NaN`-possibility flag (`True` if the tag is `BQType.FLOAT64` and the value may evaluate to `NaN`):

1. **Concrete `BQType`** (any of the 14 enum values in `core/types.py`): values with a known BigQuery type. Inline `ListLiteral` nodes are tagged `BQType.ARRAY` so every non-`IsIn` operator degrades them as a concrete opaque type.
2. **`NULL`:** untyped `NullLiteral` (or a `Ternary` whose output branches are both `NULL`), adapting to a sibling branch's concrete type.
3. **`UNSUPPORTED`:** a subtree replaced with bare `Unsupported()`. Pruning degraded subtrees prevents them from consuming `rewrite_boolean_when`'s node budget, while keeping `UNSUPPORTED` distinct from a concrete mismatched `BQType` so partial pushdown survives inside `And`, `Or`, and boolean `Ternary`.

#### Per-Operator Implicit-Cast Rules

Implicit-cast resolution performs **no global cross-type merges**. Given two concrete `BQType` operands and an operator's explicitly selected implicit-cast table:

*   Either operand in `OPAQUE_BQ_TYPES` -> incompatible (even when equal, so `ARRAY + ARRAY` and `STRUCT + STRUCT` never match).
*   Equal non-opaque types -> that type.
*   Pair present in the operator's implicit-cast table -> mapped target `BQType`.
*   All other pairs (including `{NUMERIC, FLOAT64}`, any mixed-type temporal pair involving `TIMESTAMP` or `TIME`, `BOOL` + `INT64`, `STRING` + `BYTES`) -> incompatible.

Multi-operand expressions (`Coalesce`, `FillNull`) degrade empty inputs and single opaque operands (such as `Coalesce(json_col)`), folding left-to-right and short-circuiting on mismatch. Every operator explicitly selects between **two** implicit-cast tables (so future operators cannot inherit `DATE -> DATETIME` implicitly; exact table and helper names live in [Item 11](#11-py-polars-bigquerypolars_bigquerycorecompilerdatatypespy-create--pr-1b)):

| Cast Table | Operators | Allowed Implicit Casts (Beyond Equal Non-Opaque Types) | Symmetry / Associativity |
| :--- | :--- | :--- | :--- |
| **Common supertype** | `Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq`, `Coalesce`, `FillNull`, `Ternary` (Case 6) | `{INT64, FLOAT64} -> FLOAT64`, `{INT64, NUMERIC} -> NUMERIC`, `{DATE, DATETIME} -> DATETIME` | Symmetric, associative (`{INT64, FLOAT64, NUMERIC}` incompatible) |
| **`IsIn` membership** | `IsIn` | `(NUMERIC, INT64) -> NUMERIC` only *(no `DATE`/`DATETIME`, no `INT64`/`FLOAT64`)* | Asymmetric (LHS `NUMERIC`, list elements `INT64`) |

#### Operator Validation Summary (All 35 Concrete `ir.Expr` Subclasses)

Every concrete `ir.Expr` subclass has an explicit handler in Stage 2; any unrecognized subclass fails closed to `Unsupported()`. The canonical per-subclass handler specification (exact tag, flag propagation, and check order) lives in [Item 11](#11-py-polars-bigquerypolars_bigquerycorecompilerdatatypespy-create--pr-1b). Summary by category:

*   **Sentinels & columns:** Pre-existing `Unsupported` normalizes to bare `Unsupported()` without logging (see [Observability & PII-Safe Logging](#observability--pii-safe-logging)) and without traversing its `operands`. `When` (synthesized only in Stage 3) fails closed to `Unsupported()`. `Column` performs case-sensitive lookup in `bq_types`, degrading when absent, raising `TypeError` on non-`BQType` values (such as `None`), and marking `FLOAT64` columns as potentially `NaN`.
*   **Literals:** `NullLiteral` maps to `NULL`. The five fixed-type scalar literals (`BoolLiteral`, `IntLiteral`, `FloatLiteral`, `StringLiteral`, `DateLiteral`) map to `BOOL`, `INT64`, `FLOAT64`, `STRING`, and `DATE` respectively, with `FloatLiteral(nan)` degraded directly to `Unsupported()` in PR 1B. `TimestampLiteral` maps to `DATETIME` when timezone-naive (`tz is None`), or `TIMESTAMP` otherwise. `ListLiteral` is tagged `BQType.ARRAY`, sharing scalar-element validation across Stages 1 and 2 via `core/compiler/_literals.py`.
*   **Boolean logic (`And`, `Or`, `Not`):** `And`/`Or` degrade concrete non-`BOOL` operands (blocking integer bitwise `&`/`|`) and `(NULL, NULL)` as type mismatches, and degrade `(UNSUPPORTED, UNSUPPORTED)` and `(UNSUPPORTED, NULL)` (in either order) without logging. Otherwise they require at least one `BOOL` child, keeping `(BOOL, BOOL)`, `(BOOL, UNSUPPORTED)`, and `(BOOL, NULL)` in either order for partial pushdown. `Not` requires child tag `BOOL` (keeping `Or(BOOL, Unsupported)` for De Morgan splitting), degrading integer `~` and `NULL` as type mismatches and `UNSUPPORTED` without logging.
*   **Null checks (`IsNull`, `IsNotNull`):** Allow all 10 scalar types plus `JSON`, `GEOGRAPHY`, and `STRUCT` when the operand neither is nor contains `Unsupported()`. Degrade `ARRAY` (including `ListLiteral`), `NULL`, and `UNSUPPORTED`.
*   **Value combinators (`Coalesce`, `FillNull`, `Ternary`):** `Coalesce` and `FillNull` require non-empty concrete non-opaque operands that neither are nor contain `Unsupported()`, resolved via the common-supertype table and propagating `NaN` possibility across children. `Ternary` follows the [6-case rule below](#ternarypred-truthy-falsy-6-case-rule).
*   **Comparisons & membership (`Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq`, `IsIn`):** Comparisons require two concrete non-opaque operands that neither are nor contain `Unsupported()`, resolved via the common-supertype table. Pairs resolving to non-`FLOAT64` types pass directly; pairs resolving to `FLOAT64` follow the [4-case rule below](#rewrite-free-float64-comparison-4-case-rule). `IsIn` requires a concrete non-opaque LHS, a validated homogeneous scalar `ListLiteral` RHS (degrading `ARRAY` columns), and compatibility under the `IsIn` membership table (equal non-opaque types, plus `(NUMERIC, INT64)`).
*   **Float & string operators:** `IsNan`, `IsNotNan`, `IsInfinite`, and `IsFinite` accept `{FLOAT64, INT64}`. `Uppercase`/`Lowercase` (returning `STRING`) and `StartsWith`/`EndsWith`/`Contains` (returning `BOOL`) require `STRING` operand(s). All require that every operand neither is nor contains `Unsupported()`.

#### `Ternary(pred, truthy, falsy)` 6-Case Rule

Polars parses chained `pl.when(p1).then(t1).when(p2).then(t2).otherwise(f)` expressions into right-nested `Ternary(p1, t1, Ternary(p2, t2, f))` nodes (defaulting an omitted `.otherwise()` to `NullLiteral()`). Stage 3 later converts those nested `Ternary` chains into multi-branch `When` (`CASE WHEN`) nodes via `rewrite_boolean_when` or `rewrite_when`.

Stage 2 tracks whether any child (`pred`, `truthy`, or `falsy`) is or contains `Unsupported()` so propagation flags on nested `NULL`-tagged branches are preserved. First require `pred` to have tag `BOOL` or `UNSUPPORTED` (degrading `NULL` or any concrete non-`BOOL` predicate, including opaque types). Then evaluate `(truthy, falsy)` (exact check ordering lives in [Item 11](#11-py-polars-bigquerypolars_bigquerycorecompilerdatatypespy-create--pr-1b)):

| Case | Branch Tags `(truthy, falsy)` | Outcome |
| :--- | :--- | :--- |
| 1 | Either branch in `OPAQUE_BQ_TYPES` (including `ListLiteral`) | Degrade as a type mismatch. |
| 2 | Both branches `UNSUPPORTED` | Degrade without logging (cascading propagation). |
| 3 | Both branches `NULL` | Keep `Ternary` with tag `NULL`, preserving whether any child is or contains `Unsupported()`. Outer typed branches still see nested degradation, while valid all-`NULL` inner tails remain compatible with outer typed branches. |
| 4 | One `UNSUPPORTED`, the other `BOOL` or `NULL` | Keep `Ternary` with speculative tag `BOOL` and mark it as containing `Unsupported()`. *(Because an omitted `.otherwise()` defaults to `NullLiteral()`, the degraded branch's original type is unknown; marking it blocks non-boolean parents while letting Stage 3 preserve partial pushdown for boolean chains.)* |
| 5 | One `UNSUPPORTED`, the other a non-`BOOL` concrete scalar | Degrade without logging (cascading propagation). |
| 6 | Non-opaque concrete branches (both concrete, or one concrete and one `NULL`) | If either branch is a non-`BOOL` scalar and any child (`pred`, `truthy`, or `falsy`) is or contains `Unsupported()`, degrade without logging *before* cast resolution so a speculative Case 4 `BOOL` tag cannot trigger a spurious `STRING`/`BOOL` type-mismatch log. Otherwise, resolve both concrete branches via the common-supertype table (or adopt the single concrete branch when the other is `NULL`). Keep `BOOL` with its unsupported-presence flag and non-`BOOL` scalars with combined `NaN` possibility. |

#### Rewrite-Free `FLOAT64` Comparison 4-Case Rule

A "non-`NaN` numeric literal" is an `IntLiteral` or a non-`NaN` `FloatLiteral` (finite values plus `+inf` and `-inf`, which all obey Polars' total order where `NaN > +inf`; `FloatLiteral(nan)` is already degraded to `Unsupported()` at the leaf in PR 1B). When the resolved common supertype is `BQType.FLOAT64`:

1. **Neither side can be `NaN`:** for example, `INT64 op FloatLiteral`, `FloatLiteral op INT64`, composite `FLOAT64` expressions that cannot produce `NaN`, and non-`NaN` literal-vs-literal -> **accept direct SQL**.
2. **Only left can be `NaN`, right is a non-`NaN` numeric literal:**
    *   `Eq`, `NotEq`, `Lt`, `LtEq` -> **accept direct SQL** (safe for leaf columns and composite `FLOAT64` expressions such as `pl.col("f").fill_null(0.0) < 5.0`).
    *   `Gt`, `GtEq` -> **degrade**.
3. **Only right can be `NaN`, left is a non-`NaN` numeric literal:**
    *   `Eq`, `NotEq`, `Gt`, `GtEq` (mirroring `x == c`, `x != c`, `x < c`, `x <= c`) -> **accept direct SQL**.
    *   `Lt`, `LtEq` (mirroring `x > c`, `x >= c`) -> **degrade**.
4. **All other `FLOAT64` comparisons** (comparisons where at least one side can be `NaN` and the other is not a numeric literal, such as `col_a op col_b` or `float_col op int_col`) -> **degrade**.

#### Root Enforcement & Post-Rewrite Safeguards

*   If the root node's tag is not `BQType.BOOL`, degrade to `Unsupported()` (recording `non_bool_root` when not already `UNSUPPORTED`).
*   Stage 3 (`rewrite_boolean_when` and `rewrite_boolean_literals`) runs *after* Stage 2 and can fold boolean trees in two ways:
    *   **Null-producing folds:** Stage 4 handles post-rewrite null folds (such as `True & None -> None` or `(True & None) | (True & None) -> Or(NullLiteral(), NullLiteral())`) without modifying `core/compiler/sql/boolean.py`: it flattens top-level `And` trees, drops bare top-level `NullLiteral()` conjuncts (`is_exact=False`), drops compound all-`NULL` `Ternary`/`When` trees, and leaves `And`/`Or` emission intact (live probes confirmed `(NULL OR NULL)` and `((NULL AND NULL) IS NULL)` execute without error with Polars parity).
    *   **Absorbing-literal folds:** Because Stage 2 keeps `And(BOOL, UNSUPPORTED)` and `Or(BOOL, UNSUPPORTED)` for partial pushdown, Stage 3 can fold absorbing-literal boolean trees to `BoolLiteral(True)` or `BoolLiteral(False)` (`WHERE FALSE`, `is_exact=True`); see [Risks & Mitigations](#risks--mitigations) for the accepted zero-row local-error caveat on oversized-slice streaming paths.

#### Extension Seam for Follow-Up PRs

*   **Follow-up #1 (`FLOAT64` `NaN` lowering) & `FloatLiteral(nan)` cleanup:** PR 1B keeps Stage 2 rewrite-free; Follow-up #1 extends Stage 2 (`core/compiler/datatypes.py`) with bounded `FLOAT64` `NaN` comparison lowering (and, already live-probed on 2026-12-18, direct SQL for `NaN`-safe directions on non-literal comparisons where only one side can be `NaN`, i.e., `not right.can_be_nan` / `not left.can_be_nan`). To cap expansion against the shared `20_000`-node ceiling without introducing a `datatypes.py -> rewriter/` dependency or duplicating budget logic, extract `MAX_BOOLEAN_WHEN_REWRITE_NODES` (e.g., as `MAX_AST_EXPANSION_NODES`) and `_node_self_weight` from `core/compiler/rewriter/boolean.py` into schema-free `core/compiler/_traversal.py` (or a small schema-free `core/compiler/_budget.py`). Stage 3 remains unchanged and free of `core/types.py` and `polars`, and `validate_ir_types` preserves its Stage 3/4-guarded SQL-soundness contract. Also remove PR 1B's temporary `FloatLiteral(nan)` leaf degradation (see [Future Improvements](#future-improvements)).
*   **Follow-up #3 (`DecimalLiteral`) & post-release literal / `FillNullWithStrategy` lowering:** Follow-up #3 (release-gating) adds `DecimalLiteral` for exact fractional `NUMERIC` pushdown; post-release work adds `BytesLiteral`, `TimeLiteral`, and `FillNullWithStrategy`. Each requires registering new IR handlers without re-introducing `pl.Schema`, and extending the shared scalar-literal helper in `core/compiler/_literals.py` once across Stages 1 and 2.

### Observability & PII-Safe Logging

*(Ships in **PR 1B**; exact log formatting, tag caps, and sorting live in [Item 11](#11-py-polars-bigquerypolars_bigquerycorecompilerdatatypespy-create--pr-1b).)*

Stage 2 emits bounded, metadata-only diagnostics:

*   Skip aggregation and formatting when `DEBUG` logging is disabled on `polars_bigquery.core.compiler.datatypes`.
*   Aggregate **root-cause** degradations per `validate_ir_types()` call by `(node_class, reason_code, tag_names)` using **four coarse reason codes**:
    *   `unknown_column`: column name absent from `bq_types`.
    *   `float64_comparison`: `FLOAT64` comparison degraded by the 4-case `NaN` rule.
    *   `non_bool_root`: final root tag is not `BQType.BOOL`.
    *   `type_mismatch`: all other type, arity, opaque, null-operand, invalid `IsIn`/list, `FloatLiteral(nan)` leaf, or unhandled-node degradations (for example, `Eq:type_mismatch[JSON,STRING]` or `IsNull:type_mismatch[ARRAY]`).
*   Emit **at most one bounded `DEBUG` summary line** per predicate, bounded in both tag count per key and total displayed entries (with an overflow count).
*   Skip logging when normalizing pre-existing `Unsupported` nodes (without traversing their `operands`), and do not count cascading propagation when any node degrades solely because a required child already degraded — uniformly across all 35 subclasses so secondary propagation cannot evict root causes from the summary. All strict operators (every concrete subclass other than `And`, `Or`, `Not`, and `Ternary`) check whether any operand is or contains `Unsupported()` *before* checking concrete operand type tags, so speculative Case 4 `BOOL` tags never trigger spurious `type_mismatch` logs (see [Item 11](#11-py-polars-bigquerypolars_bigquerycorecompilerdatatypespy-create--pr-1b) for exact check order).
*   Log **only structural metadata** (`node_class`, `reason_code`, and `tag_names`). **Never** log SQL text, column names, literal values, or row values.
*   Executor `DEBUG` summary lines in `ReadApiExecutor` and `QueryExecutor` remain untouched: executor `degraded_reason=None` means "no 1 MB SQL length truncation," not "no Stage 2 type fallback." Operators investigating pushdown drops should enable `DEBUG` on the root `polars_bigquery` logger (not `polars_bigquery.core.executors` alone) so the Stage 2 summary line appears alongside the executor summary.

## Alternatives Considered

The seven design alternatives below explain why PR 1A and PR 1B adopt a rewrite-free validation pass before Stage 3 (`rewrite_ir`) backed by a single `Mapping[str, BQType]`.

### Alternative A: Dual `schema=` and `bq_types=` Parameters on Compiler Entry Points

Passing both `schema: pl.Schema` and an optional override `bq_types: Mapping[str, BQType] | None = None` into the compiler.

*   **Pros:** Exposes Polars-specific dtype parameters (`Datetime.time_unit`, `Decimal(precision, scale)`) inside the compiler and avoids constructing `bq_types` before calling `compile_predicate` in tests.
*   **Cons:** Couples `core/compiler/` to `pl.Schema`, introduces override-precedence ambiguity when `schema` and `bq_types` disagree, adds parallel fields to `QueryScan` and `TableScan`, and duplicates dtype conversion across callers.
*   **Reason for Rejection:** Every validation rule in `core/compiler/datatypes.py` depends solely on `BQType` because BigQuery exports canonical Arrow types (`DATETIME("us")`, `TIMESTAMP("us")`, `NUMERIC(38, 9)`). Resolving `bq_types` once at the scan boundary gives the compiler a single source of column types.

### Alternative B: Embedding Leaf-Only `FLOAT64` `x > c` -> `(x > c OR IS_NAN(x))` Lowering in PR 1B

Rewriting single-column `FLOAT64` `>` and `>=` comparisons against non-`NaN` numeric literals inside PR 1B's validation pass.

*   **Pros:** Keeps range predicates like `pl.col("price") > 10.0` pushing down in PR 1B with exact 3-valued logic (including under `NOT(...)` via De Morgan splitting).
*   **Cons:** Mixes AST-duplicating lowering into PR 1B's validation diff (making type-checking harder to review independently), doubles node counts on `FLOAT64` range filters (`3 -> 6` nodes, consuming more of the `20_000`-node AST expansion budget), and splits leaf-only lowering into PR 1B while deferring general `FLOAT64` lowering to Follow-up #1.
*   **Reason for Rejection:** Public release waits for Follow-up #1. Keeping PR 1B rewrite-free lets reviewers audit type validation separately and lands all bounded `FLOAT64` `NaN` lowering together in Follow-up #1, while PR 1B still pushes `==`, `!=`, `<`, and `<=` against non-`NaN` literals.

### Alternative C: Bundling All Validation and Lowering into One ~1,400-LOC PR

Shipping validation with post-parse `FillNullWithStrategy` lowering across 10 scalar BigQuery types, `BytesLiteral`/`DecimalLiteral`/`TimeLiteral` emitters, AST expansion budgets, and `INT64` `IS_NAN`/`IS_INF` constant lowering (`IF(col IS NOT NULL, FALSE, NULL)`).

*   **Pros:** Adds non-numeric `fill_null(strategy="zero"|"one")` and `DecimalLiteral` pushdown in a single merge.
*   **Cons:** Large diff (~1,400 production lines plus unit and literal-emitter test suites) mixing type validation with unrelated IR nodes, SQL literal emitters, and budget tracking; includes unnecessary `INT64` `IS_NAN` lowering.
*   **Reason for Rejection:** Live probes confirmed `IS_NAN(INT64)` and `IS_INF(INT64)` already work on both backends with Polars 2.1.0 parity, and `FillNull` validation stops non-numeric `400` errors without rewriting. Standalone `DecimalLiteral` is kept in its own release-gating follow-up (Follow-up #3) because it adds a new SQL literal emitter (and does not fix `NUMERIC` vs. Python `float`), while ensuring the next release still offers an exact, cluster-pruning fractional `NUMERIC` pushdown path. Splitting into PR 1A, PR 1B, and separate follow-up PRs reduces review risk.

### Alternative D: Allowing `IS NULL` and `IS NOT NULL` on `BQType.ARRAY`

Treating `BQType.ARRAY` identically to `JSON`, `GEOGRAPHY`, and `STRUCT` for null checks.

*   **Pros:** Uniform rule across all four `OPAQUE_BQ_TYPES`; allows `arr IS NULL` on stored table `ARRAY` columns (which prunes 100% of rows because BigQuery table `ARRAY` columns cannot store SQL `NULL`, whereas `arr IS NOT NULL` prunes zero rows).
*   **Cons:** A live probe showed that in `scan_query`, `SELECT 1, CAST(NULL AS ARRAY<INT64>) AS arr |> WHERE (arr IS NOT NULL)` drops row `1`, whereas BigQuery materializes top-level `NULL` arrays as `[]` over Arrow, so local Polars `arr.is_not_null()` keeps row `1`.
*   **Reason for Rejection:** Violates the superset invariant by dropping rows in `scan_query`. Degrading `BQType.ARRAY` across both executors avoids executor-specific flags; it sacrifices no row pruning for `arr IS NOT NULL` on stored tables (only `arr IS NULL`, which always matches zero rows on non-nullable table `ARRAY` columns).

### Alternative E: API or Pushdown Workarounds for Explicit `schema=` + Load-as-Storage Extension Mode

Four options were evaluated for `scan_table(..., schema={"payload": pl.String})` on `JSON`/`GEOGRAPHY` columns under load-as-storage mode:

1. Adding a public `bq_types=` parameter to `Client.scan_table()`/`scan_query()`.
2. Auto-unwrapping user-supplied `dtypes.JSON`/`GEOGRAPHY` to `pl.String`.
3. Disabling `STRING` pushdown process-wide whenever load-as-storage mode is active.
4. Disabling `STRING` pushdown other than `IS NULL`/`IS NOT NULL` only on explicit-`schema=` scans (`schema is not None`) while load-as-storage mode is active for `google:sqlType:json` or `google:sqlType:geography`.

*   **Pros:** Avoids `400 INVALID_ARGUMENT` when a user skips server metadata RPCs under load-as-storage mode and writes string predicates on scalar `JSON`/`GEOGRAPHY`. Option (4) leaves `schema=None` scans and `IS NULL`/`IS NOT NULL` intact.
*   **Cons:** Option (1) exposes the internal `BQType` enum in the public API; Option (2) rewrites an explicit caller-supplied schema; Option (3) disables pushdown for all `STRING` columns across the process; Option (4) disables `STRING` pushdown (including on clustered `STRING` columns) for explicit-`schema=` tables containing zero `JSON`/`GEOGRAPHY` columns whenever `POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR=load_as_storage` is set, and couples `polars_schema_to_bq_types` to mutable process-global extension state.
*   **Reason for Rejection:** Keeping `STRING` pushdown enabled takes precedence; server-side `400` errors at query time are acceptable when callers omit metadata discovery and BigQuery column types cannot be distinguished from `pl.String`. Documenting the boundary avoids adding public API parameters and preserves `STRING` pushdown on clustered and unclustered columns.

### Alternative F: Running Type Validation After `rewrite_ir`

Placing `validate_ir_types` between `rewrite_ir` and `compile_ir_conjuncts_to_sql`.

*   **Pros:** Would inspect only post-`rewrite_when` trees and would not need to preserve `NullLiteral` chains or `Or(BOOL, Unsupported)` for `rewrite_de_morgan`.
*   **Cons:** `rewrite_boolean_when` and `rewrite_boolean_literals` assume valid boolean operands. Running them before validation lets `True | int_col` or `False & int_col` fold directly into `BoolLiteral(True)` / `BoolLiteral(False)` with `is_exact=True`, and rewrites mistyped `Ternary` expressions before errors are caught. *(For the narrower accepted edge case where pre-rewrite validation still permits Stage 3 absorbing-literal folds on degraded `Unsupported()` subtrees, see [Risks & Mitigations](#risks--mitigations).)*
*   **Reason for Rejection:** Type validity must be established before boolean-algebra rewrites transform the IR tree.

### Alternative G: Reading `TableFieldSchema.collation` in PR 1A/1B

Inspecting BigQuery's `TableFieldSchema.collation` metadata in `core/schema.py` during PR 1A/1B to omit non-binary-collated `STRING` columns from `bq_types` (or track a `collated_columns: frozenset[str]` set to degrade non-null predicates).

*   **Pros:** Prevents silent row loss on case-insensitive `STRING` columns (`COLLATE 'und:ci'`) and mixed-collation `400` errors on `schema=None` scans with zero extra RPCs and zero cluster-pruning loss (BigQuery forbids clustering on collated columns).
*   **Cons:** `TableFieldSchema.collation` behavior on Storage Read API `row_restriction` and `jobs.query` dry-run `bigquerySchema.fields` has not yet been live-probed; preserving `IS NULL`/`IS NOT NULL` on collated `STRING` would require either adding a synthetic 15th value to `BQType` or threading a parallel `collated_columns` field through `ExtractedSchema`, `TableScan`, `QueryScan`, and every compiler entry point.
*   **Reason for Rejection:** Deferred post-release to keep `Mapping[str, BQType]` closed and avoid shipping unprobed collation handling inside PR 1A/1B (see [Future Improvements](#future-improvements)).

### Other Implementation Decisions Considered

*   **Module name & layout:** A single module `core/compiler/datatypes.py` was chosen over a multi-file `core/compiler/typing/` subpackage (which shadows stdlib `typing` and adds module scaffolding) and `core/compiler/dtypes.py` (which collides with public `dtypes.py`).
*   **`TableScan` / `QueryScan` `bq_types` contract & hashability:** Requiring keyword-only `bq_types` on both leaf scan nodes (`TableScan` and `QueryScan`) avoids nullable annotations, implicit derivation inside `core/plan.py`, and silent full-table scans from defaulting to `{}`. Declining to add a custom `QueryScan.__hash__` makes `QueryScan` unhashable like `TableScan` and `Filter` (updating the existing `hash(scan)` assertion in `unit/core/test_plan.py`) with no manual field-tuple drift risk.
*   **Fourth type tag / recursive `BQArray`/`BQStruct`:** Tagging `ListLiteral` as `BQType.ARRAY` with a `ListLiteral` check in `IsIn` removes the need for an extra wrapper tag (`InListType`), renaming `BQType` to `ScalarType`, or adding unused recursive dataclasses while nested operators are unsupported.
*   **`NUMERIC` vs. Python `float` lowering:** Lowering `n op float_lit` to `CAST(n AS FLOAT64) op float_lit` could match Polars' lossy `Decimal -> Float64` comparison at the cost of losing `NUMERIC` clustering/pruning eligibility and requiring `FLOAT64` `NaN` handling; it stays outside PR 1B's rewrite-free scope and is tracked as an optional future rewrite.
*   **`DEBUG` vs. `WARNING` for type degradation:** `DEBUG` was chosen over `WARNING` (which executors emit only on 1 MB SQL length truncation) because the client does not claim full Polars predicate pushdown coverage, routine fallback is already silent in Stage 1 (`parser/`) and Stage 3 (`rewriter/`), and warning on every unsupported filter would flood normal logs. Adding global warn-once state or public telemetry hooks for a diagnostics-only path is disproportionate complexity; in production, `scan_query` SQL is also directly inspectable in `INFORMATION_SCHEMA.JOBS`, while `scan_table` `row_restriction` regressions can be reproduced with the root `polars_bigquery` logger set to `DEBUG` (or by calling `compile_predicate` directly).
*   **Adding `all_filters_exact`, reason summaries, or `has_bq_types` fields to `CompiledPredicate` / executor `DEBUG` summaries:** Rejected to avoid cross-layer plumbing on a diagnostics-only path — `QueryExecutor` already tracks per-filter `is_exact` internally, neither executor consumes `all_filters_exact`, `core/compiler/datatypes.py` already emits a single bounded `DEBUG` summary line, and `has_bq_types` is redundant once `bq_types` is required. Note that executor `degraded_reason=None` specifically means "no 1 MB SQL length truncation," so operators should enable `DEBUG` on the root `polars_bigquery` logger rather than `polars_bigquery.core.executors` alone.

## Risks & Mitigations

| Risk / Limit | Impact | Mitigation |
| :--- | :--- | :--- |
| Accidental public release before Follow-ups #1–#3 merge | Users on the released version (or direct `main` installs before Follow-ups #1 and #3 merge) fall back to full-table scans on `FLOAT64` `>`/`>=` filters (losing post-filter `LIMIT` pushdown on `Client.scan_query()`), lack `DecimalLiteral` for exact fractional `NUMERIC` pushdown, and lack automated 14-type live tests (see [Cost & Billing Economics](#cost--billing-economics)). | Block accidental PyPI uploads, check for `Private ::` classifiers / `# NOTE(release):` comments at the top of `release-procedure.md` before bumping versions, and sequence PR 1B -> Follow-up #1 -> Follow-up #2 -> Follow-up #3 before release (see [Rollout & Rollback](#rollout--rollback)). |
| Ongoing `NUMERIC` vs. Python `float` cluster-pruning regression | Filtering clustered `NUMERIC` columns with Python `float` literals (for example, `pl.col("amount") > 100.5`) remains degraded even after Follow-ups #1–#3 ship (unless callers switch to `decimal.Decimal` literals once Follow-up #3 lands, or an opt-in `CAST(n AS FLOAT64)` rewrite is added) — losing cluster pruning, scanning/streaming full partitions into client RAM (including on `Client.scan_table()`, which lacks `maximum_bytes_billed`), and risking BigQuery's ~10 GB anonymous destination table hard failure limit on `Client.scan_query()` *after* incurring bytes-scanned billing, with degradation logged only at `DEBUG`. | Document in Follow-up #2 (`docs/source/api/predicate-pushdown.md`) and release notes, including `decimal.Decimal` literals (Follow-up #3) and the workarounds summarized in [Cost & Billing Economics](#cost--billing-economics). |
| Time-of-check to time-of-use (TOCTOU) schema drift on long-lived `LazyFrame`s | If a table column changes between `scan_table`/`scan_query` creation and `.collect()` (for example, `INT64 -> FLOAT64` widening, or `STRING -> JSON` under load-as-storage mode where Arrow storage remains `pl.String`), cached `bq_types` can be stale. Because `register_io_source` keeps Polars' `validate_schema=False` default, `INT64 -> FLOAT64` drift (or an inaccurate explicit scalar `schema=`) can push down direct SQL (`x > 10.0`) and silently drop `NaN` rows without raising a `400` or Arrow schema error. | Accepted limit of scan-time metadata discovery (already true for `pl.Schema`). Callers create fresh scans after DDL changes and supply accurate dtypes when using explicit `schema=` (warned in PR 1B docstrings). |
| Stage 3 absorbing-literal folds on mistyped subtrees (`WHERE FALSE` / zero-row streaming) | Stage 2 keeps `And(BOOL, UNSUPPORTED)` / `Or(BOOL, UNSUPPORTED)` for partial pushdown, so Stage 3 folds `True \| (int_col & 1)` to `BoolLiteral(True)` and `False & (int_col & 1)` (or `when(int_col & 1).then(False).otherwise(False)`) to `BoolLiteral(False)` (`WHERE FALSE`, `is_exact=True`). Normal execution applies the residual filter locally via Polars even on zero-row frames (including after a zero-column projection), so Polars still raises its local type error; only the incremental batch-streaming fallback — used for oversized slices — returns an empty DataFrame without invoking the filter when BigQuery yields zero batches. | Accepted edge case matching pre-existing executor behavior for any zero-row filter (for example, `(a == -999) & (int_col & 1)`). Pushing `LIMIT`/`OFFSET` past `WHERE FALSE` still produces zero rows (no data loss). |
| Polars version range (`>= 2.0.0, < 3.0.0`) vs. single-version probes (`2.1.0`) | Minimum version `2.0.0` was not manually probed, and future Polars `2.x` releases could change implicit cast rules or `Int64.is_nan()` behavior. | Document the `2.1.0` verification baseline and include a compact offline Polars `DataFrame.filter(...)` semantic-invariant test in PR 1B ([Item 17](#17-py-polars-bigquerytestsunitcoretest_compiler_datatypespy-create--pr-1b)) so existing unit CI lanes (`--resolution lowest` on Python 3.11 and `--resolution highest --upgrade` on Python 3.12–3.14 in `.github/workflows/test-py-polars-unit.yml`) enforce runtime parity across `polars >= 2.0.0, < 3.0.0`. Track Python-version-paired Polars CI expansion post-release in [Future Improvements](#future-improvements). |
| Collated BigQuery `STRING` columns (for example, `COLLATE 'und:ci'`) | `core/schema.py` ignores `TableFieldSchema.collation`. On case-insensitive columns, `!=`, `<`/`>`, `NOT STARTS_WITH(...)`, and negated `IN` (`NOT (s IN (...))`) can drop case-distinct rows that Polars keeps, and mixed-collation comparisons fail with `400`. | Pre-existing limitation; Goals apply to uncollated `STRING` (see [Alternative G](#alternative-g-reading-tablefieldschemacollation-in-pr-1a1b)). Document in Follow-up #2 (`docs/source/api/predicate-pushdown.md`). For `scan_query`, strip collation in SQL with `SELECT COLLATE(col, '') AS col`; for `scan_table`, switch to `scan_query` with `COLLATE(col, '')` (or disable predicate pushdown via `QueryOptFlags(predicate_pushdown=False)`, noting it also disables partition and cluster pruning). Track `TableFieldSchema.collation` handling post-release in [Future Improvements](#future-improvements). |
| No automated live BigQuery tests in PR 1B | Unit tests validate generated SQL against hand-authored expectations until Follow-up #2 merges. | Core verification checks above were run against live BigQuery (`bigframes-dev`); release waits for Follow-up #2's automated 14-type live matrix. |
| Explicit `schema={"col": pl.String}` under load-as-storage mode | String/comparison filters on scalar `JSON` or `GEOGRAPHY` push down and fail with `400 INVALID_ARGUMENT`. | Documented in `scan_table` and `scan_query` docstrings with the workarounds in [Explicit `schema=` and Load-as-Storage Extension Mode Trust Boundary](#explicit-schema-and-load-as-storage-extension-mode-trust-boundary). |
| Oversized ASTs, `IN` lists, or SQL strings | Expressions above `MAX_AST_NODES` (`10_000`), `MAX_IN_LIST_ELEMENTS` (`10_000`), or `1_000_000` UTF-8 bytes fall back to partial/local evaluation (withholding downstream `LIMIT` in `scan_query`). | Existing caps and `O(K log K)` max-heap pruning (dropping the largest top-level `AND` conjuncts first to stay under 1 MB) stay unchanged in `core/compiler/parser/` and both executors. |

## Non-Functional Requirements

### Security & Privacy (PII Safety)

*   `core/compiler/datatypes.py` follows the metadata-only contract in [Observability & PII-Safe Logging](#observability--pii-safe-logging).
*   `compile_predicate` fallback `DEBUG` logging omits `exc_info=True` so tracebacks cannot emit serialized predicate JSON containing user literals.
*   Because PR 1B adds no SQL literal emitters, it introduces no new SQL-injection surface. Column identifiers continue passing through existing identifier-quoting logic (`core/compiler/sql/base.py`).

### Performance, Latency & Memory

*   `validate_ir_types` runs iteratively in a single breadth-first/reverse-breadth-first pass in `O(N + M)` time and `O(N)` memory without Python recursion (to be verified on 2,500-deep trees in unit tests). Here `N <= MAX_AST_NODES` (`10_000`) is the IR node count and `M` is the sum of elements across all `ListLiteral` nodes (each capped at `MAX_IN_LIST_ELEMENTS = 10_000`).
*   Degrading invalid nodes to bare `Unsupported()` shrinks the tree entering `rewrite_ir`, avoiding wasted AST expansion budget in `rewrite_boolean_when`.
*   No extra BigQuery network RPCs: `bq_types` is extracted in the same pass over already-fetched `tables.get` and `jobs.query` dry-run schemas.

### Cost & Billing Economics

*   **Partitioned & clustered column priority:** Preserving pushdown on `_PARTITIONDATE`, `_PARTITIONTIME`, `DATE`/`DATETIME` (including implicit `DATE -> DATETIME`), `TIMESTAMP`, `INT64`, `STRING`, and `BOOL` protects partition and cluster pruning. BigQuery does not allow clustering on `FLOAT64`, `ARRAY`, `JSON`, `STRUCT`, or collated `STRING`, so degrading `FLOAT64` `>`/`>=` or `ARRAY` null checks does not drop cluster pruning. `NUMERIC` *is* clusterable in BigQuery, so `NUMERIC` filters against integer literals or `NUMERIC` columns retain cluster pruning while fractional `NUMERIC` filters wait for `DecimalLiteral`.
*   **Soundness-degraded filter shapes (previously pushed):**
    *   `FLOAT64` `>`/`>=` literal comparisons (and literal-on-left `c < x` / `c <= x`), non-literal `FLOAT64`-vs-`FLOAT64` comparisons (such as `col_a op col_b`), and `FLOAT64`-vs-`INT64` column comparisons (restored in Follow-up #1).
    *   `NUMERIC` vs. `FLOAT64` columns and Python `float` literals (no fractional `NUMERIC` literal pushes down until release-gating Follow-up #3's `DecimalLiteral` PR merges; `NUMERIC` vs. `FLOAT64` columns and Python `float` literals remain degraded even afterward unless callers switch to `decimal.Decimal` or a future `CAST(n AS FLOAT64)` rewrite is added). Interim workarounds are SQL `WHERE` filtering in `scan_query` or integer-bound expressions (such as `pl.col("amount") >= 101` or `(pl.col("amount") >= 100) & (pl.col("amount") <= 101)` alongside a local fractional filter like `> 100.5`).
    *   `ARRAY` `IS NULL` / `IS NOT NULL` — including the `ARRAY` conjunct inside `LazyFrame.drop_nulls()`. Polars lowers `drop_nulls()` to `all_horizontal(is_not_null(...))`, which Stage 1 folds into `And`: non-`ARRAY` columns **still push down** `IS NOT NULL` via partial pushdown, and only the `ARRAY` conjunct degrades (setting `is_exact=False`). On stored tables, `ARRAY` columns cannot hold SQL `NULL`, so `scan_table` loses zero row pruning for `drop_nulls()`.
*   **Backend billing differences:**
    *   `Client.scan_query()` runs BigQuery query jobs (incurring on-demand bytes-scanned billing unless under capacity pricing, bounded by `maximum_bytes_billed`). BigQuery's ~10 GB anonymous destination table limit is a **hard failure limit**, not a cost safeguard: if degrading a selective `NUMERIC` (or interim `FLOAT64`) filter materializes more than ~10 GB of unfiltered rows into the anonymous destination table, `scan_query()` fails with a BigQuery error *after* incurring bytes-scanned billing. Setting `is_exact=False` also blocks `QueryExecutor` post-filter `LIMIT` pushdown on internal `Filter -> Slice` plans (though Polars currently keeps post-filter `.limit(n)` above `register_io_source`).
    *   `Client.scan_table()` streams over the Storage Read API with **no** `maximum_bytes_billed` parameter and no destination table cap; degraded filters scan additional Storage Read API bytes and transfer those rows to client memory for local filtering.

### Rollout & Rollback

*   PR 1A has no runtime SQL change and merges independently.
*   PR 1B is a stateless client-side pass with no wire-protocol, storage, or public API changes; rollback is a direct revert or version downgrade.
*   Public release waits until Follow-ups #1–#3 merge on top of PR 1B. PR 1B adds the `"Private :: Do Not Upload"` classifier (which PyPI unconditionally rejects) alongside a `# NOTE(release):` comment in `py-polars-bigquery/pyproject.toml` to prevent accidental PyPI uploads during that window, adds a top-of-file checklist item in [`release-procedure.md`](../../release-procedure.md) to check for `Private ::` classifiers and `# NOTE(release):` comments before bumping versions (so `arrow-bigquery` is not bumped or published ahead of a blocked `polars-bigquery` upload), and places a temporary `!!! warning` banner in [`docs/source/api/predicate-pushdown.md`](../source/api/predicate-pushdown.md) (because `.github/workflows/deploy-docs.yml` publishes on every push to `main`). The classifier, note, and temporary banner are removed once Follow-ups #1–#3 merge (see [Item 16](#16-py-polars-bigquerypyprojecttoml-modify--pr-1b)). Any emergency patch release during that window branches from prior release tag `v0.4.0`. Direct `main`-branch installs between PR 1B and Follow-up #1 experience temporary full-table scans on `FLOAT64` `>`/`>=` filters.

## Future Improvements

*   **Follow-up #1 (release-gating) — `FLOAT64` `NaN` comparison lowering & `FloatLiteral(nan)` cleanup:** Add bounded `FLOAT64` `NaN` comparison lowering inside Stage 2 (`core/compiler/datatypes.py`) — lowering `FLOAT64` `>`/`>=` against non-`NaN` numeric literals (for example, `(x > c OR IS_NAN(x))`), `NaN` literals, and non-literal `FLOAT64`-vs-`FLOAT64` comparisons (such as `col_a op col_b`), and (live-probed on 2026-12-18) restoring direct SQL for `NaN`-safe directions on non-literal comparisons where only one side can be `NaN` (`not right.can_be_nan` for `==`/`!=`/`<`/`<=` such as `f_col op i_col`, and mirrored `not left.can_be_nan` for `==`/`!=`/`>`/`>=` such as `i_col op f_col`). Extract `MAX_BOOLEAN_WHEN_REWRITE_NODES` (e.g., as `MAX_AST_EXPANSION_NODES = 20_000`) and `_node_self_weight` from `core/compiler/rewriter/boolean.py` into schema-free `core/compiler/_traversal.py` (or a small schema-free `core/compiler/_budget.py`) so Stage 2 and Stage 3 share one cap and weight helper without introducing a `datatypes.py -> rewriter/` import or duplicating budget tracking; `rewrite_boolean_when`'s dynamic input-weight budget and `rewrite_de_morgan` then work unchanged. This preserves `validate_ir_types`'s Stage 3/4-guarded SQL-soundness contract and keeps `core/compiler/rewriter/` free of `core/types.py` and `polars`. Also remove PR 1B's temporary `FloatLiteral(nan)` leaf degradation (marking `FloatLiteral(nan)` as `FLOAT64` that can be `NaN`) and replace the corresponding leaf-degradation tests in `unit/core/test_compiler_datatypes.py`.
*   **Follow-up #2 (release-gating) — Live BigQuery system tests & full documentation:**
    *   Add automated live system tests covering Storage Read API `row_restriction` and `jobs.query` pipe syntax across all 14 `BQType`s — including `ARRAY` `CAST(NULL AS ARRAY<T>)`, load-as-storage `JSON`/`GEOGRAPHY`, `NUMERIC` vs. `FLOAT64`, `{INT64, NUMERIC}` comparisons/`Coalesce`/`FillNull`/`Ternary` and `NUMERIC IN (1, 2)` on `jobs.query`, `BYTES`/`TIME`/`BOOL` ordering, `DATE` vs. `DATETIME`, `CAST('nan'/'±inf' AS FLOAT64)`, post-rewrite `NULL OR NULL` / `((NULL OR NULL) IN (TRUE))` / `((NULL OR NULL) = TRUE)` / `((NULL AND NULL) IS NULL)` boolean parity, `{INT64, FLOAT64}` `Coalesce`/`FillNull`/`Ternary`/`When` combinators, and `FLOAT64` `NaN` parity (including `FLOAT64` vs. `INT64` non-literal comparisons).
    *   Replace the temporary pre-release `!!! warning` banner in [`docs/source/api/predicate-pushdown.md`](../source/api/predicate-pushdown.md) with full per-operator documentation covering schema-aware rules, collated `STRING` caveats, `NUMERIC` vs. Python `float` (and `decimal.Decimal` once Follow-up #3 merges), and the workarounds summarized in [Cost & Billing Economics](#cost--billing-economics).
*   **Follow-up #3 (release-gating) — `DecimalLiteral` emitter:** Add `DecimalLiteral` (ASCII-digit validated; enables exact, cluster-pruning pushdown for explicit `decimal.Decimal` literals — does not alter Python `float` vs. `NUMERIC`), extending `core/compiler/_literals.py` once across Stages 1 and 2 with live BigQuery verification so the next public release does not leave clustered `NUMERIC` users without a fractional pushdown path.
*   **Post-release — Remaining literal emitters & non-numeric `FillNullWithStrategy` lowering:** Add `BytesLiteral`, `TimeLiteral`, and post-parse `FillNullWithStrategy` IR lowering scoped to canonical BigQuery types (`DATETIME("us")`, `TIMESTAMP("us")`, `NUMERIC(38, 9)`), extending `core/compiler/_literals.py` once across Stages 1 and 2.
*   **Post-release — Multi-version Polars CI coverage:** Pair additional Polars `2.x` minor versions with Python versions in `.github/workflows/test-py-polars-unit.yml` to limit CI matrix growth (building on Python 3.11's existing `--resolution lowest` lane).
*   **Post-release — Collated `STRING` handling:** Inspect `TableFieldSchema.collation` on `schema=None` scans; either degrade predicates other than `IS NULL`/`IS NOT NULL` on non-binary-collated columns (sacrificing zero cluster pruning because BigQuery forbids clustering on collated `STRING` columns) or emit `COLLATE(col, '')` after live-probing Storage Read API `row_restriction` and `jobs.query` dry-run `collation` metadata.
*   **Post-release (optional) — Nested pushdown, aggregates/ordering, & `NUMERIC`-vs-`float` cast:** Support `col.is_in(pl.col("arr_col"))` lowered to `col IN UNNEST(arr_col)`, `STRUCT` subfield access, aggregates and ordering pushdown, or opt-in `CAST(n AS FLOAT64)` lowering for `NUMERIC` vs. Python `float`.
*   **Follow-up — `TableFieldSchema` element validation & `extract_schema_metadata` deduplication:** Harden pre-existing per-field validation in `core/schema.py` (`extract_schema_metadata`, `extract_schema_from_fields`, and `_extract_field_dtype`) so malformed `fields` elements (non-`Mapping` entries, missing `"name"`, or non-`str` `"name"`/`"type"`/`"mode"`) raise `BigQueryError` instead of raw `KeyError`/`TypeError`/`AttributeError`, and handle duplicate top-level column names consistently in `extract_schema_metadata` so a column cannot appear in both `polars_schema`/`bq_types` and `skipped_columns`.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Execute these changes across two sequential PRs so reviewers can separate schema-type propagation (**PR 1A**, no SQL behavior change) from type validation, executor integration, and predicate-test migration (**PR 1B**). Each created or modified file appears once below; files edited in both PRs label the PR 1A and PR 1B changes explicitly.

### Target Files to Create/Modify

#### 1. [`py-polars-bigquery/polars_bigquery/core/types.py`](../../py-polars-bigquery/polars_bigquery/core/types.py) (Modify — PR 1A)

*   **Type / Scope:** Core Python type module.
*   **Rationale:** Provide a single helper to convert an explicit Polars schema into `dict[str, BQType]`, and remove unused Polars dtype helpers (`polars_datetime_time_unit`, `polars_decimal_supports_one`) and the unused `bq_type` parameter on `column_width_rank` (which selects the narrowest column for `ReadApiExecutor`'s zero-column fallback projections).
*   **Proposed Changes:**
    *   Add `polars_schema_to_bq_types(schema: pl.Schema) -> dict[str, BQType]`, validating `isinstance(schema, pl.Schema)` (raising `TypeError` otherwise), iterating `schema.items()`, calling `polars_dtype_to_bq_type(dtype)`, and inserting `name: bq_type` only when `bq_type is not None` (omitting unmapped Polars dtypes such as `pl.Categorical`, `pl.Duration`, `pl.Float16`, `pl.Decimal(38, 2)`, or unknown extensions). Export `"polars_schema_to_bq_types"` in `__all__`.
    *   Delete `polars_datetime_time_unit` and `polars_decimal_supports_one`, remove both from `__all__`, and drop the now-unused `from typing import Literal` import.
    *   Remove the unused keyword-only `bq_type: BQType | None = None` parameter, its docstring paragraph, and its early-return branch from `column_width_rank`, keeping `column_width_rank(dtype: DataType | DataTypeClass) -> int`. Narrow `_BQ_TYPE_WIDTH_RANK` key annotation from `BQType | None` to `BQType` (the dict stores only the 14 `BQType` enum values; `None` is handled explicitly by returning `7`).

#### 2. [`py-polars-bigquery/polars_bigquery/core/schema.py`](../../py-polars-bigquery/polars_bigquery/core/schema.py) (Modify — PR 1A)

*   **Type / Scope:** Core BigQuery REST schema extraction module.
*   **Rationale:** Extract server `BQType` values in the same pass as `pl.Schema` so `JSON` and `GEOGRAPHY` retain their BigQuery types under load-as-storage mode, `mode="REPEATED"` yields `BQType.ARRAY`, `_PARTITIONDATE`/`_PARTITIONTIME` stay registered for partition pruning, and REST-to-Polars and REST-to-`BQType` lookup tables do not diverge. Replace `extract_polars_schema_from_fields` with `extract_schema_from_fields` (defining a new local compatibility wrapper in `tests/unit/core/test_schema.py`, Item 6).
*   **Proposed Changes:**
    *   Add `import types` and add `BQType` to the `polars_bigquery.core.types` import block.
    *   Append `bq_types: Mapping[str, BQType]` (wrapped in `types.MappingProxyType`) as field #3 on frozen slotted dataclass `ExtractedSchema` (`slots=True`, after `polars_schema` and `skipped_columns`), and update `extract_schema_metadata`'s docstring summary to include BigQuery types.
    *   Extend `_SCALAR_TYPE_MAP` values to `(BQType, Callable[[], DataType])` pairs and add `bq_type: BQType` to `_ExtensionTypeSpec` (`BQType.JSON` for `"json"`, `BQType.GEOGRAPHY` for `"geography"`).
    *   Update `_extract_field_dtype` to return `tuple[DataType, BQType] | _UnsupportedField` (updating its docstring mention of `extract_polars_schema_from_fields()` to `extract_schema_from_fields()`):
        *   Check `mode == "repeated"` first (`_extract_field_dtype` normalizes `mode` with `.casefold()`). If `ext_spec is not None`, return `(extension_dtype_builder(ext_spec.extension_name, List(String()), ext_spec.metadata), BQType.ARRAY)` (preserving outer `pl.Extension(..., List(String()), ...)` wrapping in default mode and for registered extension subclasses). Otherwise, recurse on `{**field, "mode": "NULLABLE"}`; if that returns `_UnsupportedField`, return it unchanged, else unpack `inner_dtype, _` and return `(List(inner_dtype), BQType.ARRAY)`.
        *   Scalar map hits: unpack `bq_type, dtype_factory` and return `(dtype_factory(), bq_type)`.
        *   Extension map hits: return `(extension_dtype_builder(ext_spec.extension_name, String(), ext_spec.metadata), ext_spec.bq_type)`.
        *   `"timestamp"`: when `_is_supported_timestamp_precision(precision)` passes, return `(Datetime(time_unit="us", time_zone="UTC"), BQType.TIMESTAMP)`.
        *   `"record"` / `"struct"`: call `_extract_struct_dtype(...)`; if that returns `_UnsupportedField`, return it unchanged, else return `(struct_result, BQType.STRUCT)`.
    *   Update `_extract_struct_dtype` to unpack `sub_dtype, _` from non-`_UnsupportedField` results before passing `sub_dtype` to `Field(sub_name, sub_dtype)`.
    *   In `extract_schema_metadata`: collect `bq_types: dict[str, BQType]` for every non-skipped field (`set(bq_types) == set(pl_schema)`), add `"_PARTITIONDATE": BQType.DATE` and `"_PARTITIONTIME": BQType.TIMESTAMP` under the existing `seen_names` collision checks, and freeze with `types.MappingProxyType(bq_types)`.
    *   Replace `extract_polars_schema_from_fields` with `extract_schema_from_fields(fields: Sequence[Mapping[str, Any]], *, extension_dtype_builder: ExtensionDtypeBuilder = build_extension_dtype) -> ExtractedSchema`, keeping strict `UnsupportedTypeError` / duplicate-name `ValueError` validation and returning `ExtractedSchema(polars_schema=..., skipped_columns=(), bq_types=types.MappingProxyType(bq_types))`.

#### 3. [`py-polars-bigquery/polars_bigquery/core/plan.py`](../../py-polars-bigquery/polars_bigquery/core/plan.py) (Modify — PR 1A)

*   **Type / Scope:** Core logical scan plan IR.
*   **Rationale:** Carry read-only, validated `bq_types` on both leaf plan nodes (`TableScan` and `QueryScan`) without adding unused `pl.Schema` to `QueryScan`, preventing silent omission or implicit derivation inside `core/plan.py`.
*   **Proposed Changes:**
    *   Add imports: `import os`, `import types`, `Mapping`, `Set as AbstractSet` from `collections.abc`, and `BQType` from `polars_bigquery.core.types`.
    *   Define `_EMPTY_BQ_TYPES: Mapping[str, BQType] = types.MappingProxyType({})`, `_MAX_UNKNOWN_COLUMNS_DISPLAY = 5`, and helper `_freeze_and_validate_bq_types(value: object, valid_columns: AbstractSet[str], owner: str) -> Mapping[str, BQType]`:
        *   Raise `TypeError(f"{owner}.bq_types must be a Mapping[str, BQType], got {type(value).__name__}.")` if `not isinstance(value, Mapping)`.
        *   Iterate `value.items()` in one pass. For each `(col, bq_type)`, validate `isinstance(col, str)` (raising `TypeError`) and `isinstance(bq_type, BQType)` (raising `TypeError` naming `col`) before any membership check; collect unknown keys in `unknown` and store valid entries in `copied` only while `unknown` is empty.
        *   If `unknown` is non-empty, sort it and raise `ValueError`. Display up to `_MAX_UNKNOWN_COLUMNS_DISPLAY` entries (`... and {remaining} more; set POLARS_VERBOSE=1 to show all`) unless `os.environ.get("POLARS_VERBOSE") == "1"` (which includes `pl.Config(verbose=True)`), in which case format the full sorted list `f"{owner}.bq_types contains unknown column(s): {sorted_unknown!r}."` (subsets, including `{}`, are valid).
        *   Return `_EMPTY_BQ_TYPES` if `not copied`, otherwise `types.MappingProxyType(copied)`.
    *   On `QueryScan` and `TableScan`:
        *   Add required keyword-only `bq_types: Mapping[str, BQType] = dataclasses.field(kw_only=True)` and freeze/validate it in `__post_init__` via `_freeze_and_validate_bq_types(...)`, reusing `column_set = set(self.columns)` in `QueryScan` and passing `copied_schema.keys()` in `TableScan`.
        *   Do **not** implement custom `QueryScan.__hash__` or `__reduce__`: `MappingProxyType` makes `QueryScan` unhashable, unpicklable, and incompatible with `copy.deepcopy()` (consistent with `TableScan` and `Filter`; document this in `QueryScan`'s, `TableScan`'s, and `PlanNode`'s docstrings).
        *   Note in `TableScan`'s and `QueryScan`'s docstrings that callers using `dataclasses.replace` (or `copy.replace`) with updated `schema` (`TableScan`) or `columns`/`raw_query` (`QueryScan`) must also pass updated `bq_types=`, and add a `TODO(tswast)` comment on `PlanNode` tracking a potential future migration of `TableScan`/`QueryScan` (and `PlanNode`) off `@dataclass`.

#### 4. [`py-polars-bigquery/polars_bigquery/_read_bigquery.py`](../../py-polars-bigquery/polars_bigquery/_read_bigquery.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope:** Public `Client` scan entry points and docstrings.
*   **Rationale:** Pass `bq_types` from REST metadata, dry-run fields, and explicit `schema=` into `TableScan` and `QueryScan` (PR 1A), and document the explicit-`schema=` trust boundary (PR 1B).
*   **Proposed Changes:**
    *   **PR 1A (explicit-schema helper & `Client.scan_table`):** Replace `_normalize_schema`, `_extract_bignumeric_columns`, and `_register_io_source_safe` with `_resolve_explicit_schema(schema)` (normalizes a non-empty `pl.Schema`, rejects `BIGNUMERIC` eagerly before `PlanNode`/executor creation, and returns `(polars_schema, polars_schema_to_bq_types(polars_schema))`) and call `polars.io.plugins.register_io_source(...)` directly (server-discovered paths already exclude `BIGNUMERIC`). In `Client.scan_table`, annotate `bq_types: Mapping[str, polars_bigquery.core.types.BQType]` (matching `_read_bigquery.py`'s existing module-qualified `import polars_bigquery.core.types`). Set `bq_types = extracted.bq_types` when `schema is None`, or unpack `polars_schema, bq_types = _resolve_explicit_schema(schema)` when `schema is not None`. Pass `bq_types=bq_types` to `TableScan(...)`.
    *   **PR 1A (`Client.scan_query`):** Annotate `bq_types: Mapping[str, polars_bigquery.core.types.BQType]`. When `schema is not None`, unpack `polars_schema, bq_types = _resolve_explicit_schema(schema)`. When `schema is None`, replace `extract_polars_schema_from_fields(fields)` with `extracted = polars_bigquery.core.schema.extract_schema_from_fields(fields)`, and set `polars_schema = extracted.polars_schema` and `bq_types = extracted.bq_types`. Pass `bq_types=bq_types` to `QueryScan(...)`.
    *   **PR 1B (`scan_table` and `scan_query` docstrings):** Immediately after the load-as-storage sentence, warn that explicit `schema=` skips server metadata discovery and is trusted unchecked (`validate_schema=False`), governing filter pushdown safety: inaccurate scalar dtypes or table DDL drift (such as `INT64 -> FLOAT64`) can cause `400` errors or silent `NaN` row drops, and declaring scalar `JSON` or `GEOGRAPHY` columns as `pl.String` treats them as `STRING` during filter pushdown (causing BigQuery `400 INVALID_ARGUMENT` errors on string or comparison filters). Advise callers filtering on scalar `JSON` or `GEOGRAPHY` under load-as-storage mode to choose one of:
        *   Omit `schema=` to use server metadata discovery (`scan_table` and `scan_query`).
        *   Opt out of load-as-storage mode and use default or registered Arrow extension dtypes (`scan_table` and `scan_query`).
        *   Disable predicate pushdown during collection (forcing local Polars filtering) via `lf.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))` (`scan_table` and `scan_query`). Note that this disables all predicate pushdown on the scan, including `_PARTITIONDATE`/`_PARTITIONTIME` partition pruning and clustered-column pruning; on partitioned or clustered tables, omit `schema=` instead.
        *   Convert in SQL using `TO_JSON_STRING(col)` for `JSON` or `ST_ASTEXT(col)` / `ST_ASGEOJSON(col)` for `GEOGRAPHY` (`scan_query` only).
        *   Keep `maintain_order=True`, which disables SQL filter pushdown (`scan_query` only).

#### 5. [`py-polars-bigquery/tests/unit/core/test_types.py`](../../py-polars-bigquery/tests/unit/core/test_types.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `core/types.py`.
*   **Rationale:** Remove tests for deleted helpers and verify `polars_schema_to_bq_types`.
*   **Proposed Changes:**
    *   Remove `polars_datetime_time_unit` import and `test_polars_datetime_time_unit` (including its `@pytest.mark.parametrize` decorator).
    *   Remove `test_polars_decimal_supports_one` and the `bq_type=` keyword assertions in `test_column_width_rank_unparameterized_decimal_and_bq_type_override` (renaming it to `test_column_width_rank_unparameterized_decimal`).
    *   Add unit tests for `polars_schema_to_bq_types` covering all 14 mapped `BQType` values (including `dtypes.JSON`, `dtypes.GEOGRAPHY`, a registered `pl.BaseExtension` subclass instance, and repeated `pl.Extension(JSON_EXTENSION_NAME, pl.List(pl.String()))` and `pl.Extension(GEOGRAPHY_EXTENSION_NAME, pl.List(pl.String()))` -> `BQType.ARRAY`), omission of unmapped dtypes (`pl.Categorical`, `pl.Enum`, `pl.Duration`, `pl.Float16`, `pl.Array`, `pl.Decimal(38, 2)`, unknown extensions), empty schema returning `{}`, and non-`pl.Schema` inputs raising `TypeError`.

#### 6. [`py-polars-bigquery/tests/unit/core/test_schema.py`](../../py-polars-bigquery/tests/unit/core/test_schema.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `core/schema.py`.
*   **Rationale:** Verify single-pass `(DataType, BQType)` extraction and host a local `extract_polars_schema_from_fields` wrapper for existing tests.
*   **Proposed Changes:**
    *   Add imports (`import types`, `from typing import Any`, and `BQType` from `polars_bigquery.core.types`), replace the `extract_polars_schema_from_fields` import with `extract_schema_from_fields`, and define a local compatibility helper `def extract_polars_schema_from_fields(*args: Any, **kwargs: Any) -> pl.Schema: return extract_schema_from_fields(*args, **kwargs).polars_schema` so all 24 existing test calls remain unchanged.
    *   Add `extract_schema_metadata` assertions verifying that `extracted.bq_types` is a `types.MappingProxyType` with keys matching `polars_schema`, `BQType.JSON`/`BQType.GEOGRAPHY` preservation under load-as-storage `pl.String`, repeated `JSON`/`GEOGRAPHY` fields (`mode="REPEATED"`) returning `BQType.ARRAY` while preserving outer extension wrapping on `DataType`, exclusion of skipped unsupported columns (including nested `STRUCT` subfields), and `_PARTITIONDATE`/`_PARTITIONTIME` registration under existing shadowing rules.
    *   Add `extract_schema_from_fields` tests verifying `polars_schema`, `bq_types` (including load-as-storage and `REPEATED`), `skipped_columns == ()`, strict `UnsupportedTypeError`, and duplicate-column `ValueError`.

#### 7. [`py-polars-bigquery/tests/unit/core/test_plan.py`](../../py-polars-bigquery/tests/unit/core/test_plan.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `core/plan.py`.
*   **Rationale:** Update existing `QueryScan(...)` (21 sites) and `TableScan(...)` (4 sites) constructor calls for required keyword-only `bq_types=`, verify unhashability and defensive freezing, and test validation errors.
*   **Proposed Changes:**
    *   Pass `bq_types={}` (or matching typed dicts) to all existing `QueryScan(...)` and `TableScan(...)` call sites, and append `"bq_types"` to the expected `dataclasses.fields(QueryScan)` list in `test_query_scan_validation_and_immutability`.
    *   Update `test_query_scan_validation_and_immutability` from `assert isinstance(hash(scan), int)` to `with pytest.raises(TypeError, match="unhashable"): hash(scan)` (consistent with `TableScan` and `Filter`).
    *   Verify for both `QueryScan` and `TableScan`: omitting `bq_types=`, passing it positionally, passing non-`Mapping` (including `None`), non-`str` keys (checked before unknown-column `ValueError`), and non-`BQType` values (including `{"a": None}` and `{"a": "INT64"}`) raise `TypeError`; unknown column keys raise `ValueError` listing them in sorted order (truncated to `_MAX_UNKNOWN_COLUMNS_DISPLAY` unless `POLARS_VERBOSE=1`); subsets and `{}` (returning `_EMPTY_BQ_TYPES`) are accepted; caller `dict` mutation and backing-`dict` mutation behind a caller-supplied `types.MappingProxyType` do not mutate `scan.bq_types`; `pickle.dumps` and `copy.deepcopy` raise `TypeError`; and `dataclasses.replace` forwards existing `bq_types` (requiring updated `bq_types=` when dropping a typed column).
    *   Verify for `TableScan` that explicit `bq_types={"payload": BQType.JSON}` overrides a `pl.String` schema column.

#### 8. [`py-polars-bigquery/tests/unit/test_read_bigquery.py`](../../py-polars-bigquery/tests/unit/test_read_bigquery.py) (Modify — PR 1A)

*   **Type / Scope:** Unit test suite for `Client.scan_table` and `Client.scan_query`.
*   **Rationale:** Confirm `bq_types` propagation through `Client` under metadata discovery (including load-as-storage mode) and explicit schemas, and update the direct `QueryScan(...)` call in `test_client_scan_query_with_udf_filter_degrades_gracefully`.
*   **Proposed Changes:**
    *   Import `BQType` from `polars_bigquery.core.types`.
    *   Capture the constructed `TableScan` / `QueryScan` instance (via `io_source.__closure__` or recording `side_effect` wrappers on `TableScan`/`QueryScan`) to verify:
        *   `scan_table(schema=None)` and `scan_query(schema=None)` attach server `BQType.JSON` / `BQType.GEOGRAPHY` even when `as_storage=True` loads them as `pl.String`. Wrap any `pl.register_extension_type(..., as_storage=True)` calls in `try`/`finally: pl.unregister_extension_type(...)` (matching `test_schema.py`'s extension-registration tests) so global Polars extension state is never polluted for later tests.
        *   Explicit `schema=` derives `bq_types` via `polars_schema_to_bq_types` (omitting unmapped dtypes) on both `scan_table` and `scan_query`.
    *   Update `test_client_scan_query_with_udf_filter_degrades_gracefully` to pass `bq_types={"a": BQType.INT64}`.

#### 9. [`py-polars-bigquery/tests/system/test_read_bigquery_integration.py`](../../py-polars-bigquery/tests/system/test_read_bigquery_integration.py) (Modify — PR 1A)

*   **Type / Scope:** Existing live system test (new live tests are deferred to Follow-up #2).
*   **Rationale:** Satisfy required keyword-only `QueryScan(..., bq_types=...)` in `test_scan_query_limit_and_executor_offset` and keep `|> WHERE` pushdown active after PR 1B merges.
*   **Proposed Changes:**
    *   Import `BQType` from `polars_bigquery.core.types` and pass `bq_types={"n": BQType.INT64}` to `QueryScan(...)` in `test_scan_query_limit_and_executor_offset`.

#### 10. [`py-polars-bigquery/polars_bigquery/core/compiler/_traversal.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/_traversal.py), [`py-polars-bigquery/polars_bigquery/core/compiler/_literals.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/_literals.py) (Create), [`py-polars-bigquery/polars_bigquery/core/compiler/rewriter/base.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/rewriter/base.py), and [`py-polars-bigquery/polars_bigquery/core/compiler/parser/list_.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/parser/list_.py) (Modify / Create — PR 1B)

*   **Type / Scope:** Pure IR traversal helpers (`_traversal.py`), shared literal-typing helpers (`_literals.py`), Stage 3 re-export (`rewriter/base.py`), and Stage 1 list parsing (`parser/list_.py`). Stage 4 (`core/compiler/sql/list_.py`) is left untouched.
*   **Rationale:** Keep `_traversal.py`, `rewriter/`, and `sql/` free of `core/types.py` and `polars` imports (preventing circular and cross-layer dependencies), skip traversing `Unsupported.operands` inside Stage 2 (`datatypes.py`), and maintain a single source of truth for homogeneous scalar `ListLiteral` validation across Stages 1 and 2 without coupling `core/compiler/ir/` to `core/types.py`.
*   **Proposed Changes:**
    *   **`_traversal.py`:** Keep dependencies strictly limited to `collections`, `dataclasses`, `functools`, and `polars_bigquery.core.compiler.ir.base` (`BinaryExpr`, `Expr`, `TernaryExpr`, `UnaryExpr`, `Unsupported`, `VariadicExpr`) — zero `core/types.py` or `polars` imports:
        *   Add keyword-only parameter `descend_unsupported: bool = True` to `flatten_expr_bfs(root: Expr, *, descend_unsupported: bool = True) -> tuple[list[Expr], list[tuple[int, ...]]]` (skipping `nodes[curr_idx].children()` when `not descend_unsupported and isinstance(nodes[curr_idx], Unsupported)`).
        *   Move `replace_children` and its five `@replace_children.register` handlers from `rewriter/base.py` into `_traversal.py`.
        *   Export `"flatten_expr_bfs"` and `"replace_children"` in `__all__`.
    *   **`_literals.py` (Create; imported only by `parser/list_.py` and `datatypes.py`):**
        *   Define `scalar_literal_bq_type(node: Expr) -> BQType | None`: dispatches on exact literal class (`type(node)`) via a frozen `types.MappingProxyType` for the four fixed-type literals (`BoolLiteral -> BQType.BOOL`, `IntLiteral -> BQType.INT64`, `StringLiteral -> BQType.STRING`, `DateLiteral -> BQType.DATE`), plus explicit branches for finite/`±inf` `FloatLiteral -> BQType.FLOAT64` and `TimestampLiteral -> BQType.DATETIME` (when `node.tz is None`) or `BQType.TIMESTAMP` (otherwise); returns `None` for `NullLiteral`, `ListLiteral`, `FloatLiteral(nan)`, or non-literal `Expr`s.
        *   Define `list_literal_element_type(values: Sequence[Expr]) -> BQType | None`: iterates via `it = iter(values)` (avoiding a `values[1:]` slice copy), returns `None` when empty or when `first_type = scalar_literal_bq_type(first)` is `None`, and returns `first_type` if every remaining element satisfies `scalar_literal_bq_type(v) is first_type`, else `None`.
        *   Export `"list_literal_element_type"` and `"scalar_literal_bq_type"` in `__all__`.
    *   **`rewriter/base.py`:** Add (and re-export) `from polars_bigquery.core.compiler._traversal import replace_children` (used locally by `rewrite_tree`, imported by `rewriter/boolean.py`, and called by `test_predicates.py`), removing the moved handlers and now-unused imports. Document in the module docstring that `rewriter/` operates on schema-free IR with zero `core/types.py` or `polars` imports (all schema-aware validation and future schema-dependent lowering stay in Stage 2 `datatypes.py`).
    *   **`parser/list_.py`:** Replace `_is_compatible_list_element` inside `construct_list_literal` with `list_literal_element_type(children)` from `core/compiler/_literals.py` (retaining `1 <= len(children) <= MAX_IN_LIST_ELEMENTS` and `parse_ipc_series_to_list_literal`), remove the now-unused `math` and `NullLiteral` imports, and narrow `tuple(children)` to `tuple[Literal, ...]` via `typing.cast` when constructing `ListLiteral`.

#### 11. [`py-polars-bigquery/polars_bigquery/core/compiler/datatypes.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/datatypes.py) (Create — PR 1B)

*   **Type / Scope:** New compiler Stage 2 validation module (named `datatypes.py` to avoid shadowing stdlib `typing`).
*   **Rationale:** Implement the rewrite-free, iterative schema validation pass between `json_to_ir` and `rewrite_ir`.
*   **Proposed Changes:**
    *   Document the stage contract clearly in both the module docstring and `validate_ir_types`'s docstring: (1) Stage 2 is strictly rewrite-free in PR 1B (never synthesizes new IR operators or rewrites expressions; only replaces invalid or unsafe subtrees with bare `Unsupported()`), (2) it is the sole self-contained schema-aware stage so its returned `Expr` is SQL-sound with respect to `bq_types` given Stage 3/4's `Unsupported` and `NullLiteral` lowering/drop guards (not raw SQL emission bypassing Stage 4's `NullLiteral` guards), and (3) future bounded schema-dependent lowering (such as Follow-up #1's `FLOAT64` `NaN` comparison lowering, capped against the `20_000`-node ceiling before `rewrite_ir`) belongs inside Stage 2 so downstream `rewriter/` and `sql/` remain free of `core/types.py` and `polars`.
    *   Import `BQType` and `OPAQUE_BQ_TYPES` from `polars_bigquery.core.types` (do not redefine `OPAQUE_BQ_TYPES`), `flatten_expr_bfs` and `replace_children` from `polars_bigquery.core.compiler._traversal`, and `list_literal_element_type` and `scalar_literal_bq_type` from `polars_bigquery.core.compiler._literals`.
    *   Define logger `logging.getLogger(__name__)`, sentinel `_MISSING = object()`, and internal slot types:
        *   `_SpecialTag(enum.Enum)`: `NULL = "NULL"`, `UNSUPPORTED = "UNSUPPORTED"`; `_TypeTag = BQType | _SpecialTag`.
        *   Frozen slotted dataclass `_TypedSlot(expr: Expr, tag: _TypeTag, has_unsupported: bool, can_be_nan: bool = False)` and singleton `_UNSUPPORTED_SLOT = _TypedSlot(Unsupported(), _SpecialTag.UNSUPPORTED, True, False)`.
    *   Define 4-bucket `DEBUG` summary logging:
        *   When `logger.isEnabledFor(logging.DEBUG)`, allocate `counts: collections.Counter[tuple[str, str, tuple[str, ...]]] = collections.Counter()`; otherwise pass `counts = None`.
        *   `_degrade(node, reason, *tags, counts=...)` records `counts[(type(node).__name__, reason, tuple(t.name for t in tags))] += 1` when `counts is not None` and returns `_UNSUPPORTED_SLOT`. Every `tags` tuple has at most 2 elements.
        *   Allowed `reason` values: `"unknown_column"`, `"float64_comparison"`, `"type_mismatch"`, `"non_bool_root"`.
        *   Cascading propagation (whenever a node degrades solely because a required child already has `has_unsupported=True`) returns `_UNSUPPORTED_SLOT` directly without incrementing `counts` — uniformly across all 35 subclasses.
        *   At the end of `validate_ir_types`, `if counts:` sort `ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))`, format up to 10 entries as `f"{node_cls}:{reason}[{','.join(tags)}] x {count}"` (omitting `[...]` when `tags` is empty) joined by `", "` with `f", +{len(ordered) - 10} more"` on overflow, and emit `logger.debug("Predicate type validation degraded %d node(s): %s", sum(counts.values()), summary)`.
    *   Define implicit-cast tables (wrapped in `types.MappingProxyType` for runtime immutability) and helpers:
        *   `_COMMON_SUPERTYPE_CASTS`: both key directions (6 ordered entries total) for the three symmetric pairs `(BQType.INT64, BQType.FLOAT64) -> BQType.FLOAT64`, `(BQType.INT64, BQType.NUMERIC) -> BQType.NUMERIC`, and `(BQType.DATE, BQType.DATETIME) -> BQType.DATETIME` (used by the six comparison operators `Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq`, plus `Coalesce`, `FillNull`, and `Ternary` Case 6).
        *   `_IS_IN_IMPLICIT_CASTS = types.MappingProxyType({(BQType.NUMERIC, BQType.INT64): BQType.NUMERIC})` (used by `IsIn`; asymmetric).
        *   `_resolve_implicit_cast(left: BQType, right: BQType, *, implicit_casts: Mapping[tuple[BQType, BQType], BQType]) -> BQType | None`: return `None` if either is in `OPAQUE_BQ_TYPES`; return `left` if `left is right`; otherwise return `implicit_casts.get((left, right))`.
        *   `_is_non_nan_numeric_literal(expr: Expr) -> bool` (used by the 4-case `FLOAT64` comparison rule): returns `scalar_literal_bq_type(expr) in (BQType.INT64, BQType.FLOAT64)`.
    *   Define `@functools.singledispatch def _validate_node(node: Expr, children: tuple[_TypedSlot, ...], bq_types: Mapping[str, BQType], counts: collections.Counter[tuple[str, str, tuple[str, ...]]] | None) -> _TypedSlot` with fail-closed default `_degrade(node, "type_mismatch", counts=counts)`. Register explicit handlers for **all 35 concrete `ir.Expr` subclasses**.
        *   On `Column` lookup with a non-`BQType` value, raise `TypeError(f"bq_types values must be BQType, got {type(bq_type).__name__} for column {node.name!r}.")`.
        *   Only `Column` with `BQType.FLOAT64` introduces `can_be_nan=True`.
        *   Rebuild kept interior nodes via `replace_children(node, tuple(c.expr for c in children))`.
    *   **Canonical 35-subclass handler table** (shorthand: bare enum names like `BOOL`, `FLOAT64`, `ARRAY` denote `BQType.*`; `NULL` = `_SpecialTag.NULL`; `UNSUPPORTED` = `_SpecialTag.UNSUPPORTED`; **concrete tag** = `isinstance(tag, BQType)` — neither `NULL` nor `UNSUPPORTED`; `l`/`r` = left/right child slots; `any_unsup = pred.has_unsupported or truthy.has_unsupported or falsy.has_unsupported`; `silent` returns `_UNSUPPORTED_SLOT` without incrementing `counts`):

        | Operator(s) (35 total) | Check Order and Degradation Reason | `*tags` Passed to `_degrade` | Kept Result `(tag, has_unsupported, can_be_nan)` |
        | :--- | :--- | :--- | :--- |
        | `Unsupported` (1) | Always silent `_UNSUPPORTED_SLOT` (descendants skipped in BFS). | — | — (always `_UNSUPPORTED_SLOT`) |
        | `Column` (1) | `bq_type = bq_types.get(node.name, _MISSING)`: if `bq_type is _MISSING` -> `unknown_column`; if not `isinstance(bq_type, BQType)` -> raise `TypeError`. | `()` | `(bq_type, False, bq_type is FLOAT64)` |
        | `NullLiteral` (1) | Always valid leaf. | — | `(NULL, False, False)` |
        | `BoolLiteral`, `IntLiteral`, `StringLiteral`, `DateLiteral`, `TimestampLiteral` (5) | Map via `scalar_literal_bq_type(node)`. | — | `(bq_type, False, False)` |
        | `FloatLiteral` (1) | If `math.isnan(node.value)` -> `type_mismatch` *(temporary PR 1B leaf degradation; removed in Follow-up #1)*. | `(FLOAT64,)` | `(FLOAT64, False, False)` |
        | `ListLiteral` (1) | Always tagged opaque `ARRAY` (validated inside `IsIn`). | — | `(ARRAY, False, False)` |
        | `And`, `Or` (2) | If either child has a concrete tag other than `BOOL` -> `type_mismatch`; when neither child is `BOOL`: if either child is `UNSUPPORTED` (`(UNSUPPORTED, UNSUPPORTED)`, `(UNSUPPORTED, NULL)`, `(NULL, UNSUPPORTED)`) -> silent `_UNSUPPORTED_SLOT`, else `(NULL, NULL)` -> `type_mismatch`. | Non-`BOOL` concrete: `(first_non_bool_tag,)`; `(NULL, NULL)`: `(NULL, NULL)` | `(BOOL, l.has_unsupported or r.has_unsupported, False)` |
        | `Not` (1) | `child.tag is UNSUPPORTED` -> silent `_UNSUPPORTED_SLOT`; `child.tag is not BOOL` -> `type_mismatch`. | `(child.tag,)` | `(BOOL, child.has_unsupported, False)` |
        | `IsNull`, `IsNotNull` (2) | `child.has_unsupported` -> silent `_UNSUPPORTED_SLOT`; `child.tag is NULL` or `child.tag is ARRAY` -> `type_mismatch`. | `(child.tag,)` | `(BOOL, False, False)` |
        | `Coalesce`, `FillNull` (2) | `not children` -> `type_mismatch`; any `c.has_unsupported` -> silent `_UNSUPPORTED_SLOT`; any `c.tag is NULL` -> `type_mismatch`; fold concrete `child_tags` left-to-right with `_resolve_implicit_cast(..., implicit_casts=_COMMON_SUPERTYPE_CASTS)` starting from `acc = _resolve_implicit_cast(child_tags[0], child_tags[0], ...)` (degrading single/leading opaque) -> `type_mismatch` on `None`. | Empty: `()`; `NULL`: `(NULL,)`; leading opaque: `(child_tags[0],)`; pair mismatch: `(acc, bad_tag)` | `(acc, False, any(c.can_be_nan for c in children))` |
        | `Ternary` (1) ([6-case rule](#ternarypred-truthy-falsy-6-case-rule)) | Predicate: `pred.tag not in (BOOL, UNSUPPORTED)` -> `type_mismatch`. Branches: Case 1 (either branch opaque) -> `type_mismatch`; Case 2 (both `UNSUPPORTED`) and Case 5 (one `UNSUPPORTED`, one non-`BOOL` concrete scalar) -> silent `_UNSUPPORTED_SLOT`; Case 3 (both `NULL`) and Case 4 (one `UNSUPPORTED`, one `BOOL`/`NULL`) -> keep; Case 6 (concrete non-opaque, or one concrete + `NULL`): if either branch is a non-`BOOL` concrete scalar and `any_unsup` -> silent `_UNSUPPORTED_SLOT` (checked *before* cast resolution so a speculative Case 4 `BOOL` tag does not trigger a spurious `STRING`/`BOOL` `type_mismatch` log); else adopt single concrete tag (if other is `NULL`) or call `_resolve_implicit_cast(truthy.tag, falsy.tag, implicit_casts=_COMMON_SUPERTYPE_CASTS)` -> `type_mismatch` if `None`. | Bad predicate: `(pred.tag,)`; Case 1: `(first_opaque_tag,)`; Case 6 mismatch: `(truthy.tag, falsy.tag)` | Case 3: `(NULL, any_unsup, False)`; Case 4: `(BOOL, True, False)`; Case 6 `BOOL`: `(BOOL, any_unsup, False)`; Case 6 non-`BOOL`: `(resolved, False, truthy.can_be_nan or falsy.can_be_nan)` |
        | `When` (1; explicitly registered via `_validate_node.register(When, _validate_node.dispatch(object))`, sharing the fail-closed default) | `type_mismatch`. | `()` | — (always `_UNSUPPORTED_SLOT`) |
        | `Eq`, `NotEq`, `Gt`, `GtEq`, `Lt`, `LtEq` (6) ([4-case rule](#rewrite-free-float64-comparison-4-case-rule)) | Either `has_unsupported` -> silent `_UNSUPPORTED_SLOT`; either `tag is NULL` or `(resolved := _resolve_implicit_cast(l.tag, r.tag, implicit_casts=_COMMON_SUPERTYPE_CASTS)) is None` -> `type_mismatch`; `resolved is FLOAT64` degraded by the 4-case rule -> `float64_comparison`. | `(l.tag, r.tag)` | `(BOOL, False, False)` |
        | `IsIn` (1) | `l.has_unsupported or r.has_unsupported` -> silent `_UNSUPPORTED_SLOT`; `l.tag is NULL` or `l.tag in OPAQUE_BQ_TYPES` -> `type_mismatch`; `not isinstance(r.expr, ListLiteral)` -> `type_mismatch`; `(elem_type := list_literal_element_type(r.expr.values)) is None` -> `type_mismatch`; `_resolve_implicit_cast(l.tag, elem_type, implicit_casts=_IS_IN_IMPLICIT_CASTS) is None` -> `type_mismatch`. | Bad LHS / list: `(l.tag,)`; non-`ListLiteral` RHS: `(l.tag, r.tag)`; cast mismatch: `(l.tag, elem_type)` | `(BOOL, False, False)` |
        | `IsNan`, `IsNotNan`, `IsInfinite`, `IsFinite` (4) | `child.has_unsupported` -> silent `_UNSUPPORTED_SLOT`; `child.tag not in (FLOAT64, INT64)` -> `type_mismatch`. | `(child.tag,)` | `(BOOL, False, False)` |
        | `Uppercase`, `Lowercase` (2) | `child.has_unsupported` -> silent `_UNSUPPORTED_SLOT`; `child.tag is not STRING` -> `type_mismatch`. | `(child.tag,)` | `(STRING, False, False)` |
        | `StartsWith`, `EndsWith`, `Contains` (3) | Either `has_unsupported` -> silent `_UNSUPPORTED_SLOT`; either `tag is not STRING` -> `type_mismatch`. | `(first_non_string_tag,)` | `(BOOL, False, False)` |

    *   Export `validate_ir_types(root: Expr, *, bq_types: Mapping[str, BQType]) -> Expr` (`__all__ = ["validate_ir_types"]`): validate `isinstance(bq_types, Mapping)` (raising `TypeError`), run `flatten_expr_bfs(root, descend_unsupported=False)`, populate `slots` bottom-up, apply the root check on `slots[0]` (if `slots[0].tag not in (BQType.BOOL, _SpecialTag.UNSUPPORTED)`, set `result = _degrade(root, "non_bool_root", slots[0].tag, counts=counts).expr`; else set `result = slots[0].expr`), emit the `DEBUG` summary `if counts:`, and return `result`.

#### 12. [`py-polars-bigquery/polars_bigquery/core/compiler/__init__.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/__init__.py) (Modify — PR 1B)

*   **Type / Scope:** Core compiler orchestration module.
*   **Rationale:** Insert `validate_ir_types` between `json_to_ir` and `rewrite_ir`, require keyword-only `bq_types: Mapping[str, BQType]`, and move the test-only `predicate_to_row_restriction` wrapper into `tests/unit/core/test_predicates.py`.
*   **Proposed Changes:**
    *   Import `Mapping`, `datatypes`, `validate_ir_types`, and `BQType`; export `"datatypes"` and `"validate_ir_types"` in `__all__`, and remove `"predicate_to_row_restriction"` from `__all__`.
    *   Update `_json_expr_to_compiled_predicate(expr_json: dict[str, Any], *, bq_types: Mapping[str, BQType]) -> CompiledPredicate` to validate `isinstance(bq_types, Mapping)` up front (raising `TypeError`) and run `json_to_ir -> validate_ir_types -> rewrite_ir -> sql.compile_ir_conjuncts_to_sql`, noting in its docstring that `validate_ir_types` is the sole schema-aware stage (rewrite-free in PR 1B) and produces IR that is SQL-sound against `bq_types` given Stage 3/4's `Unsupported` and `NullLiteral` lowering/drop guards.
    *   Update `compile_predicate(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> CompiledPredicate` to validate `isinstance(bq_types, Mapping)` before calling `predicate.meta.serialize(...)` (via a shared `_require_bq_types_mapping` helper, while keeping the guard in `validate_ir_types`) and forward `bq_types=bq_types`. Validating eagerly avoids wasted serialization/parsing and ensures the existing `except (RecursionError, json.JSONDecodeError, pl.exceptions.PolarsError):` clause cannot mask a `TypeError` on unserializable expressions, while serialization errors and `RecursionError` still return empty `CompiledPredicate((), False)` with zero data loss. Keep the `except` handler free of `exc_info=True`.
    *   Delete `predicate_to_row_restriction` from production code (redefined locally in Item 18).

#### 13. [`py-polars-bigquery/polars_bigquery/core/compiler/parser/boolean.py`](../../py-polars-bigquery/polars_bigquery/core/compiler/parser/boolean.py) (Modify — PR 1B)

*   **Type / Scope:** Parser docstring update (no runtime change).
*   **Rationale:** Document that `parse_fill_null_with_strategy` relies on Stage 2 (`datatypes.py`) to degrade non-numeric `FillNull(expr, IntLiteral(0|1))` expressions.
*   **Proposed Changes:**
    *   Update `parse_fill_null_with_strategy`'s docstring to state that `"Zero"` and `"One"` emit `FillNull(expr, IntLiteral(0|1))`, which `validate_ir_types` allows for `BQType.INT64`, `BQType.FLOAT64`, and `BQType.NUMERIC` and degrades to `Unsupported()` for all non-numeric types.

#### 14. [`py-polars-bigquery/polars_bigquery/core/executors/read_api.py`](../../py-polars-bigquery/polars_bigquery/core/executors/read_api.py) (Modify — PR 1B)

*   **Type / Scope:** Storage Read API plan compiler.
*   **Rationale:** Pass `source.bq_types` into `compile_predicate` without changing `CompiledReadApiPlan`, the `Slice` loop, `DEBUG` logging, or `column_width_rank` calls.
*   **Proposed Changes:**
    *   In `compile_read_api_plan`, pass `bq_types=source.bq_types` to `compiler.compile_predicate(...)`.

#### 15. [`py-polars-bigquery/polars_bigquery/core/executors/query.py`](../../py-polars-bigquery/polars_bigquery/core/executors/query.py) (Modify — PR 1B)

*   **Type / Scope:** GoogleSQL pipe plan compiler.
*   **Rationale:** Pass `source.bq_types` into `compile_predicate` without changing `CompiledQueryPlan` or `DEBUG` logging; existing `partial_filter_barrier` already blocks post-filter `LIMIT`/`OFFSET` whenever `compiled_pred.is_exact` is `False`.
*   **Proposed Changes:**
    *   In `compile_query_plan`, pass `bq_types=source.bq_types` to `compiler.compile_predicate(...)`.

#### 16. [`py-polars-bigquery/pyproject.toml`](../../py-polars-bigquery/pyproject.toml) (Modify — PR 1B)

*   **Type / Scope:** Pre-release PyPI upload block (`Private :: Do Not Upload` classifier + `# NOTE(release):` comment; no dependency change).
*   **Rationale:** Prevent accidental PyPI uploads before Follow-ups #1–#3 merge (PyPI unconditionally rejects any distribution carrying a `Private ::` classifier), alongside the existing `# NOTE(release):` convention.
*   **Proposed Changes:**
    *   Add `"Private :: Do Not Upload"` to `[project].classifiers` next to a `# NOTE(release):` comment stating that public release waits for Follow-up #1 (`FLOAT64` `NaN` comparison lowering), Follow-up #2 (live BigQuery system tests and `docs/source/api/predicate-pushdown.md`), and Follow-up #3 (`DecimalLiteral` emitter for exact fractional `NUMERIC` pushdown), and that both the classifier and note are removed once all three PRs merge.

#### 17. [`py-polars-bigquery/tests/unit/core/test_compiler_datatypes.py`](../../py-polars-bigquery/tests/unit/core/test_compiler_datatypes.py) (Create — PR 1B)

*   **Type / Scope:** Dedicated unit test suite for `core/compiler/datatypes.py` and `core/compiler/_literals.py` (avoids growing the 4,262-line `test_predicates.py`).
*   **Rationale:** Verify every concrete IR subclass, implicit-cast rule, shared `ListLiteral` validation, partial-pushdown interaction, live-verified BigQuery/Polars parity rule, non-recursive handling of deep expression trees, and bounded PII-safe `DEBUG` logging.
*   **Proposed Changes:**
    *   **Reflection completeness, import boundaries, & frozen cast tables:** Recursively walk `ir.Expr` subclasses under `polars_bigquery.core.compiler.ir.*`, excluding the five non-abstract intermediate bases `{UnaryExpr, BinaryExpr, VariadicExpr, TernaryExpr, Literal}`; assert `concrete and concrete <= set(_validate_node.registry)`. Verify a synthetic unknown `Expr` subclass fails closed to bare `Unsupported()`. Use `ast.parse` to assert that `ir/`, `_traversal.py`, `rewriter/`, and `sql/` never import `polars` or `polars_bigquery.core.types` and that `_literals.py` is imported only by `parser/list_.py` and `datatypes.py`; assert `_COMMON_SUPERTYPE_CASTS` and `_IS_IN_IMPLICIT_CASTS` are read-only `types.MappingProxyType` instances.
    *   **Input validation:** Assert non-`Mapping` `bq_types` raises `TypeError` on `validate_ir_types`, `_json_expr_to_compiled_predicate`, and `compile_predicate` (including unserializable `pl.Expr` inputs so `PolarsError` cannot mask `TypeError`); assert non-`BQType` values (`{"a": "INT64"}`, `{"a": None}`) raise `TypeError` on `Column` lookup.
    *   **14×14 implicit-cast matrix:** Parametrize `_resolve_implicit_cast` across `implicit_casts={}`, `_COMMON_SUPERTYPE_CASTS`, and `_IS_IN_IMPLICIT_CASTS` — verifying `{BQType.NUMERIC, BQType.FLOAT64} -> None`, all **cross-type** temporal pairs involving `BQType.TIMESTAMP` or `BQType.TIME` -> `None` (while identical pairs resolve to themselves), all `OPAQUE_BQ_TYPES` pairs (including `BQType.ARRAY` + `BQType.ARRAY` and `BQType.STRUCT` + `BQType.STRUCT`) -> `None`, and asymmetric `(BQType.INT64, BQType.NUMERIC) -> None` for `_IS_IN_IMPLICIT_CASTS`. Verify `Coalesce` degrades empty operands, single opaque `Coalesce(Column("j"))`, and `{BQType.INT64, BQType.FLOAT64, BQType.NUMERIC}`.
    *   **Shared `_literals.py` helpers:** Verify `scalar_literal_bq_type` maps all fixed-type scalar literals, finite/`±inf` `FloatLiteral`, and naive/aware `TimestampLiteral` while returning `None` for `NullLiteral`, `ListLiteral`, `FloatLiteral(nan)`, and non-literal `Expr`s. Verify `list_literal_element_type` accepts homogeneous non-null non-`NaN` scalar lists (including `StringLiteral("")`) and returns `None` for empty, heterogeneous, `NullLiteral`, `ListLiteral`, `FloatLiteral(nan)`, and naive-vs-aware `TimestampLiteral` mixes — and verify Stage 1 (`construct_list_literal`) and Stage 2 (`validate_ir_types` on `IsIn`) share the same validation behavior.
    *   **Bitwise, root, and post-rewrite null guards:** Assert integer `&`/`|`/`~`, `True | int_col`, `False & int_col`, and bare `NullLiteral`, `ListLiteral`, and `BQType.INT64`/`BQType.STRING`/`BQType.JSON`/`BQType.ARRAY` `Column` roots degrade to `sql=""` (`is_exact=False`). Assert `pl.lit(True) & pl.lit(None)` and `pl.lit(True) & pl.when(pl.col("b") == 2).then(None)` compile to `sql=""` (`is_exact=False`), while post-rewrite `BQType.BOOL`-typed `(pl.lit(True) & pl.lit(None)) | (pl.lit(True) & pl.lit(None))` emits `"(NULL OR NULL)"` (`is_exact=True`) and `((pl.lit(True) & pl.lit(None)) & (pl.lit(True) & pl.lit(None))).is_null()` emits `"((NULL AND NULL) IS NULL)"` (`is_exact=True`).
    *   **Partial pushdown & [`Ternary` 6-case rule](#ternarypred-truthy-falsy-6-case-rule):** Test `And(bool_expr, Unsupported())`, De Morgan `Not(Or(bool_expr, Unsupported()))`, boolean `Ternary` with `Unsupported()` in any position, and `(bool_expr, NullLiteral())` vs. `(NullLiteral(), NullLiteral())` / `(Unsupported(), NullLiteral())` in either operand order. Test nested Case 3 and Case 6 non-`BQType.BOOL` chains: `pl.when(pl.col("a") == 1).then(pl.lit("ok")).when(unsup).then(None) == "ok"` and `pl.when(pl.col("a") == 1).then(pl.lit("ok")).when(pl.col("b") == 2).then(unsup).otherwise(None) == "ok"` degrade without logging a synthetic `STRING`/`BOOL` mismatch; `pl.when(pl.col("a") == 1).then(True).when(unsup).then(None)` preserves `has_unsupported=True`; all-`NULL` chained `.when(...).then(None)` compiles to `sql=""`; wrapped `pl.when(pl.col("a") == 1).then(pl.lit("ok")).when(pl.col("b") == 2).then(None) == "ok"` keeps `CASE WHEN`. Assert hand-built `When(...)` degrades (`type_mismatch`).
    *   **Opaque types & `DATE`/`DATETIME` implicit casting:** Allow `IS NULL`/`IS NOT NULL` on `BQType.JSON`, `BQType.GEOGRAPHY`, and `BQType.STRUCT`; degrade on `BQType.ARRAY` and `ListLiteral`; degrade value comparisons, `IsIn`, string ops, multi-operand `Coalesce`, `FillNull`, and `Ternary` on all four opaque types. Assert `BQType.DATE` + `BQType.DATETIME` emits direct SQL (`is_exact=True`) on comparisons, `Coalesce`, `FillNull`, and `Ternary`, while `IsIn` and mixes with `BQType.TIMESTAMP`/`BQType.TIME` degrade.
    *   **[`FLOAT64` 4-case rule](#rewrite-free-float64-comparison-4-case-rule) & `±inf`/`NaN` leaves:** Construct `±inf` and `NaN` literals directly via `ir.FloatLiteral(...)` (or JSON dicts to `_json_expr_to_compiled_predicate`). Assert `BQType.INT64` vs. non-`NaN` `FloatLiteral` (including `±inf`) emits direct SQL without `IS_NAN`; assert `BQType.FLOAT64` (leaf and composite `fill_null(0.0)`) vs. `IntLiteral` and non-`NaN` `FloatLiteral` emits direct SQL for `==`/`!=`/`<`/`<=` (and literal-on-left `lit > f` / `lit >= f`) and degrades `>`/`>=` (and literal-on-left `lit < f` / `lit <= f`); assert `FloatLiteral(nan)` degrades at the leaf (`type_mismatch[FLOAT64]`) across `IsNan`, `FillNull`, and `Eq`; assert non-literal `BQType.FLOAT64` comparisons (`f1 == f2`, `f1 < i1`) degrade (`float64_comparison`).
    *   **Float predicates, `FillNull`, `IsIn`, case sensitivity, deep trees, and operand pruning:**
        *   Verify `IsNan`/`IsNotNan`/`IsInfinite`/`IsFinite` accept only `BQType.FLOAT64` and `BQType.INT64`.
        *   Verify `fill_null(strategy="zero"|"one")` accepts only `BQType.INT64`, `BQType.FLOAT64`, and `BQType.NUMERIC`, alongside value-based `FillNull` over compatible non-opaque scalars.
        *   Verify `IsIn` accepts exact non-opaque scalars plus `BQType.NUMERIC` `IN` `IntLiteral` lists, degrades mixed numeric, `BQType.DATE` + `BQType.DATETIME`, opaque columns, `Column("arr")`, and invalid `ListLiteral` nodes, and propagates silently when Stage 1 degrades `pl.col("a").is_in([])` or `is_in([1.0, float("nan")])`.
        *   Verify `"Id"` vs. `"id"` (`unknown_column`), 2,500-deep direct-IR `And` and `Ternary` chains without `RecursionError`, and degraded `Unsupported.operands == ()`.
    *   **Bounded PII-safe 4-bucket `DEBUG` summary logging:** Capture `polars_bigquery.core.compiler.datatypes` at `DEBUG` level with column `"secret_col"` and literal `"secret_val_123"`. Assert exactly one summary line per `validate_ir_types` call that degrades at least one node (`unknown_column`, `float64_comparison`, `type_mismatch`, `non_bool_root`), and zero summary lines when `counts` is empty (including trees with only pre-existing `Unsupported(operands=...)`). Assert zero cascading count increments — including 2,500 nested `Not` over one `unknown_column`, `And`/`Or` on `(UNSUPPORTED, NULL)` in either order (versus `(NULL, NULL)` logging `type_mismatch[NULL,NULL]`), `IsIn` over a degraded RHS, and `Ternary` Case 6 non-`BQType.BOOL` chains over degraded branches. Assert at most 2 tags on degraded `Coalesce`, summary truncation at 10 unique keys (`+N more`), and absence of `"secret_col"` and `"secret_val_123"`.
    *   **Offline Polars runtime parity invariants (zero BigQuery RPCs):** Add one compact `pl.DataFrame.filter(...)` test covering the runtime Polars assumptions Stage 2 relies on: `Int64.is_nan()`/`is_infinite()`, `{INT64, NUMERIC}` exact `Decimal(38, s)` widening (comparisons, `coalesce`, `fill_null`, `when`, `is_in`, including `> 2**53` and `INT64` bounds), `{INT64, FLOAT64}` at `2**53`, `{DATE, DATETIME}` widening, `FLOAT64` `NaN` total-order comparisons, and `BOOL & NULL` / `BOOL | NULL`. Do **not** pin an assertion to Polars 2.1.0's scalar `nan`/`±inf` JSON `null` serialization quirk (Stage 2 handles both `NullLiteral` and `FloatLiteral(nan)`/`±inf` safely, so pinning that quirk would break `--resolution highest --upgrade` CI if Polars changes float JSON serialization).

#### 18. [`py-polars-bigquery/tests/unit/core/test_predicates.py`](../../py-polars-bigquery/tests/unit/core/test_predicates.py) (Modify — PR 1B)

*   **Type / Scope:** Existing predicate compiler unit test suite (4,262 lines).
*   **Rationale:** Define `predicate_to_row_restriction` locally (moved from `core/compiler/__init__.py`), update all 104 compiler call sites to pass explicit keyword-only `bq_types=`, and update the monkeypatch in `test_predicate_to_row_restriction_root_recursion_error_fallback` to accept `*, bq_types`, using an explicit base mapping so negative assertions do not pass vacuously via `unknown_column`. Zero existing `FLOAT64` `>`/`>=` literal assertions expect non-empty SQL output, so no existing SQL expectations change.
*   **Proposed Changes:**
    *   Add `from collections.abc import Mapping` and `from polars_bigquery.core.types import BQType`, define `def predicate_to_row_restriction(predicate: pl.Expr, *, bq_types: Mapping[str, BQType]) -> str: return compiler.compile_predicate(predicate, bq_types=bq_types).sql`, rewrite all 86 `compiler.predicate_to_row_restriction(...)` calls to use the local helper with `bq_types=`, and pass `bq_types=` to all 16 `compiler.compile_predicate(...)` and 2 `compiler._json_expr_to_compiled_predicate(...)` calls.
    *   Define explicit base mapping `_DEFAULT_BQ_TYPES: dict[str, BQType]` covering all standard test columns (`BQType.INT64`: `a, b, c, d, x, i, id, number, year, keep, keep_col, good, central_index_key`; `BQType.FLOAT64`: `f, val, score, other_col`; `BQType.STRING`: `str, name, prefix, status, company_name, measure_tag, units, tag, s, ts`; `BQType.BOOL`: `active, flag, flag1, flag2`; `BQType.DATE`: `dt, _PARTITIONDATE`; `BQType.DATETIME`: `created_dt, dt_us`; `BQType.TIMESTAMP`: `_PARTITIONTIME, ts_us`).
    *   Add tests verifying missing `bq_types=` and non-`Mapping` `bq_types=` raise `TypeError`.
    *   Apply non-default call-site overrides and signature updates:
        *   Special/Unicode column names (`"user's-name 1"`, `"ユーザー名"` -> `BQType.STRING`; `"価格_円"` -> `BQType.INT64`) and invalid-identifier tests (`{invalid_col: BQType.INT64}`).
        *   Monkeypatched `_json_expr_to_compiled_predicate` in `test_predicate_to_row_restriction_root_recursion_error_fallback`: accept `*, bq_types`.
        *   `test_is_in_and_string_contains_case_expressions`: override `"ts": BQType.TIMESTAMP` and `"a": BQType.FLOAT64` (for `is_in([1.0, float("nan")])`).
        *   Add an optional per-case override parameter to the four parametrized suites where column types vary across cases: `test_coalesce_expression_pushdown` (`a`/`b` `BQType.INT64` <-> `BQType.STRING`, `c` `BQType.INT64` <-> `BQType.BOOL`), `test_coalesce_unsupported_and_degraded_cases` (`"a": BQType.STRING`), `test_fill_null_expression_pushdown` (`a`/`b` `BQType.INT64` <-> `BQType.STRING`, `c` `BQType.INT64` <-> `BQType.BOOL`), and `test_drop_nulls_expression_pushdown` (`"a": BQType.STRING`).
        *   Direct `_json_expr_to_compiled_predicate` calls in `test_float32_literal_widens_through_ieee754_binary32` and `test_nanosecond_datetime_literals_preserve_unit_and_reject_submicrosecond`: pass `{"f": BQType.FLOAT64}` and `{"ts_us": BQType.TIMESTAMP}`.

#### 19. [`py-polars-bigquery/tests/unit/core/test_query_executor.py`](../../py-polars-bigquery/tests/unit/core/test_query_executor.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope:** Unit test suite for `QueryExecutor` / `compile_query_plan`.
*   **Rationale:** Satisfy required keyword-only `QueryScan`/`TableScan` `bq_types=` (PR 1A), preserve existing filter pushdown coverage under typed columns, and add executor-level validation tests (PR 1B).
*   **Proposed Changes:**
    *   **PR 1A:** Add `Mapping` and `BQType` imports. Extend `_scan(...)` with `bq_types: Mapping[str, BQType] | None = None`, defaulting to `{col: BQType.INT64 for col in columns}` when `None` and passing `bq_types` verbatim when supplied (including `{}`). Pass `bq_types={}` to the direct `TableScan(...)` in `test_compile_query_plan_rejects_non_query_scan_leaf` and the direct `QueryScan(...)` calls in `test_query_executor_handles_huge_slice` and `test_query_executor_forwards_maximum_bytes_billed`.
    *   **PR 1B:** Supply explicit `BQType.STRING` overrides where `"a"` or `"b"` is compared against string literals:
        *   `test_compile_query_plan_maintain_order_true_bypasses_pushdown` and `test_query_executor_execute_logging_and_arguments`: `"b": BQType.STRING`.
        *   `test_compile_query_plan_inner_query_fast_path_and_large_conjunct_scaling`: `{"a": BQType.INT64}` for the integer loop and `{"a": BQType.STRING}` for the 2,000-conjunct string loop.
        *   `test_compile_query_plan_length_guard_tiers_and_utf8`: separate typed scans for `{"a": BQType.INT64, "b": BQType.STRING, "c": BQType.INT64}` (`a == 1` / `c == 2` cases) and `{"a": BQType.STRING, "b": BQType.STRING, "c": BQType.INT64}` (`a == "ééé"` and string-`"a"` cases).
    *   **PR 1B (new tests):** Assert `QueryScan(..., maintain_order=False, bq_types={})` fails closed on `Filter(pl.col("a") == 1)` (blocking downstream `Slice`) while keeping `Filter(pl.lit(True))` exact (`|> LIMIT 5` pushed); assert server `BQType.JSON`/`BQType.GEOGRAPHY` degrade string predicates while allowing `IS NULL`/`IS NOT NULL`; assert `BQType.ARRAY` `IS NOT NULL` degrades; confirm `QueryExecutor`'s logger emits one unchanged summary line and `polars_bigquery.core.compiler.datatypes` emits one PII-safe `DEBUG` summary line when a filter degrades.

#### 20. [`py-polars-bigquery/tests/unit/core/test_read_api_executor.py`](../../py-polars-bigquery/tests/unit/core/test_read_api_executor.py) (Modify — PR 1A + PR 1B)

*   **Type / Scope:** Unit test suite for `ReadApiExecutor` / `compile_read_api_plan`.
*   **Rationale:** Satisfy required keyword-only `TableScan`/`QueryScan` `bq_types=` (PR 1A) and verify server `bq_types` precedence over `pl.String`, opaque null-check rules, and partition pruning (PR 1B).
*   **Proposed Changes:**
    *   **PR 1A:** Add `Mapping`, `BQType`, and `polars_schema_to_bq_types` imports. Extend `_tscan(...)` with `bq_types: Mapping[str, BQType] | None = None` (defaulting to `polars_schema_to_bq_types(pl_schema)` when `None`, forwarded verbatim when supplied) and pass `bq_types={}` to the direct `QueryScan(...)` in `test_compile_read_api_plan_rejects_non_table_scan_leaf`.
    *   **PR 1B:** Add `TableScan` tests with load-as-storage `schema={"payload": pl.String(), "geo": pl.String(), "tags": pl.List(pl.Int64()), "st": pl.Struct({"k": pl.String()}), "_PARTITIONDATE": pl.Date()}` paired with server `bq_types={"payload": BQType.JSON, "geo": BQType.GEOGRAPHY, "tags": BQType.ARRAY, "st": BQType.STRUCT, "_PARTITIONDATE": BQType.DATE}` confirming: string comparison on `payload` degrades; `IS NULL`/`IS NOT NULL` pushes for `payload`, `geo`, and `st` and degrades for `tags`; and `_PARTITIONDATE` pushes alongside degraded `payload`. Confirm existing single-`DEBUG`-line logging and `test_zero_column_fallback_short_circuits_on_rank_one_bool` pass unchanged.

### Verification Plan

Run all Python tools through `uv run` per [`AGENTS.md`](../../AGENTS.md) and [`maskfile.md`](../../maskfile.md) (no Rust crate changes are in PR 1A or PR 1B). Add `--no-sync` when running offline.

*   **After PR 1A (no SQL behavior change):**
    *   Targeted unit tests:

        ```bash
        uv run --project py-polars-bigquery --group test pytest \
          py-polars-bigquery/tests/unit/core/test_types.py \
          py-polars-bigquery/tests/unit/core/test_schema.py \
          py-polars-bigquery/tests/unit/core/test_plan.py \
          py-polars-bigquery/tests/unit/core/test_query_executor.py \
          py-polars-bigquery/tests/unit/core/test_read_api_executor.py \
          py-polars-bigquery/tests/unit/test_read_bigquery.py
        ```

    *   Full unit test suite and lint/formatting:

        ```bash
        uv run --project py-polars-bigquery --group test pytest py-polars-bigquery
        uv run --project py-polars-bigquery --group dev ruff check py-polars-bigquery
        uv run --project py-polars-bigquery --group dev ruff format --check py-polars-bigquery
        ```

    *   Verify removed/changed symbols across the workspace (expected matches: zero for `polars_datetime_time_unit` and `polars_decimal_supports_one`; `bq_type=` limited to `_ExtensionTypeSpec(..., bq_type=...)` in `core/schema.py`; `ExtractedSchema(` limited to `core/schema.py`; `extract_polars_schema_from_fields` limited to the local test helper, call sites, and test names in `test_schema.py`):

        ```bash
        rg -n "polars_datetime_time_unit|polars_decimal_supports_one|bq_type=|ExtractedSchema\(|extract_polars_schema_from_fields" \
          py-polars-bigquery py-polars-expressions-testing py-arrow-bigquery docs/source
        ```

    *   Verify every `QueryScan(...)` and `TableScan(...)` call site supplies `bq_types=`:

        ```bash
        rg -n "\b(QueryScan|TableScan)\(" \
          py-polars-bigquery py-polars-expressions-testing py-arrow-bigquery docs/source
        ```

*   **After PR 1B (validation pass, executor integration, and docstrings):**
    *   Targeted unit tests:

        ```bash
        uv run --project py-polars-bigquery --group test pytest \
          py-polars-bigquery/tests/unit/core/test_compiler_datatypes.py \
          py-polars-bigquery/tests/unit/core/test_predicates.py \
          py-polars-bigquery/tests/unit/core/test_query_executor.py \
          py-polars-bigquery/tests/unit/core/test_read_api_executor.py \
          py-polars-bigquery/tests/unit/test_read_bigquery.py
        ```

    *   Full unit test suite, lint/formatting, and explicit stdlib-shadowing check (`A005` is not in Ruff's default rule set):

        ```bash
        uv run --project py-polars-bigquery --group test pytest py-polars-bigquery
        uv run --project py-polars-bigquery --group dev ruff check py-polars-bigquery
        uv run --project py-polars-bigquery --group dev ruff check --select A005 \
          py-polars-bigquery/polars_bigquery/core/compiler/datatypes.py
        uv run --project py-polars-bigquery --group dev ruff format --check py-polars-bigquery
        ```

    *   Verify no production code references `predicate_to_row_restriction` and every `compile_predicate(...)` / `_json_expr_to_compiled_predicate(...)` call supplies `bq_types=`:

        ```bash
        rg -n "predicate_to_row_restriction|compile_predicate\(|_json_expr_to_compiled_predicate\(" \
          py-polars-bigquery py-polars-expressions-testing py-arrow-bigquery docs/source
        ```

*   **Test Coverage Criteria:**
    *   Verify via reflection that `_validate_node.registry` covers every concrete `ir.Expr` subclass under `polars_bigquery.core.compiler.ir.*`.
    *   Exercise every cell of the 14×14 `_resolve_implicit_cast` matrix (with `implicit_casts={}`, `_COMMON_SUPERTYPE_CASTS`, and `_IS_IN_IMPLICIT_CASTS`), shared `_literals.list_literal_element_type` across Stages 1 and 2, all six `Ternary` cases, all four rewrite-free `FLOAT64` comparison cases, post-rewrite `NULL OR NULL` / `NULL AND NULL` / top-level `NullLiteral` conjunct parity cases with SQL assertions, and the offline Polars `DataFrame.filter(...)` semantic-invariant parity test.
*   **Live Integration:**
    *   Optional manual verification after PR 1A and PR 1B with `GOOGLE_CLOUD_PROJECT` configured (confirming `test_scan_query_limit_and_executor_offset` passes); the full 14-type live matrix runs in Follow-up #2:

        ```bash
        uv run --project py-polars-bigquery --group test pytest \
          py-polars-bigquery/tests/system/test_read_bigquery_integration.py
        ```
