# Releasing polars-bigquery

- Check `py-arrow-bigquery/pyproject.toml` and `py-polars-bigquery/pyproject.toml` for `"Private :: ..."` classifiers or `# NOTE(release):` comments before bumping any versions so a blocked `polars-bigquery` PyPI upload cannot leave `arrow-bigquery` released ahead of it.
- Update the version in `py-arrow-bigquery/pyproject.toml`.
- Update the version in `py-arrow-bigquery/arrow_bigquery/core/version.py`.
- Update the version in `py-polars-bigquery/pyproject.toml`, **and** update its `"arrow-bigquery >= <version>"` minimum dependency pin to match the released `arrow-bigquery` version so users always get matching Rust schema decoding / FFI safety behavior.
- Update the version in `py-polars-bigquery/polars_bigquery/core/version.py`.
- Update uv lock files against public PyPI (so local/internal proxy indices like Airlock aren't written to `uv.lock`): `uv lock --default-index https://pypi.org/simple`.
- Send PR.
- Merge.
- Trigger Build Wheels workflow.
- Download the wheels.
- Test locally with a downloaded built wheel in a fresh isolated environment (requires Application Default Credentials and `GOOGLE_CLOUD_PROJECT`):

  ```bash
  uv run --isolated --no-project --no-sources \
    --with /path/to/arrow_bigquery-<version>-cp311-abi3-<platform>.whl \
    --with ./py-polars-bigquery \
    python - <<'EOF'
  import os

  import arrow_bigquery
  import polars as pl
  import polars_bigquery

  print("arrow-bigquery:", arrow_bigquery.__version__, arrow_bigquery.__file__)
  print("polars-bigquery:", polars_bigquery.__version__, polars_bigquery.__file__)

  with polars_bigquery.Client(quota_project_id=os.environ["GOOGLE_CLOUD_PROJECT"]) as client:
      lf = client.scan_table("bigquery-public-data.usa_names.usa_1910_2013")
      df = (
          lf.filter((pl.col("state") == "WA") & (pl.col("year") >= 2000))
          .select(["name", "year", "number"])
          .head(5)
          .collect()
      )
      print(df)
  EOF
  ```
- Tag and publish a GitHub Release (not yet implemented: triggers the `Release` workflow to publish `arrow-bigquery` and `polars-bigquery` to PyPI).
- Share on social media.
