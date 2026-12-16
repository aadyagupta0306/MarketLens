"""Step 1 of the data pipeline: extract a filtered subset of Open Food Facts.

Reads the official Open Food Facts Parquet dump on Hugging Face with DuckDB,
WITHOUT downloading the whole 7+ GB file: DuckDB fetches only the columns we
ask for, and keeps only products that are

    * listed in the chosen country (default: United Kingdom), and
    * tagged with at least one of our target categories, and
    * not marked obsolete.

The result is saved to data/raw/off_candidates.parquet, so this slow step runs
ONCE. prepare_dataset.py then samples from that file.

Usage (PowerShell, from the project folder, venv active):
    python fetch_off_subset.py --describe          # quick schema check
    python fetch_off_subset.py                     # full filtered extract
    python fetch_off_subset.py --source C:/path/food.parquet   # if you downloaded it
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from src import config

WANTED_COLUMNS = [
    "code", "product_name", "brands", "brands_tags", "categories", "categories_tags",
    "countries_tags", "ingredients_text", "ingredients_n", "nutriments", "images",
    "nutriscore_grade", "nutriscore_score", "nova_group", "completeness",
    "last_modified_t", "obsolete", "lang",
]
REQUIRED_COLUMNS = ["code", "product_name", "categories_tags", "countries_tags",
                    "ingredients_text", "nutriments", "images"]


def sql_str(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def connect(remote: bool) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    if not remote:
        return con
    for stmt in ("INSTALL httpfs", "LOAD httpfs", "SET http_retries = 8",
                 "SET enable_progress_bar = true"):
        try:
            con.execute(stmt)
        except Exception as exc:  # setting names can differ between DuckDB versions
            print(f"  (note: '{stmt}' skipped: {exc.__class__.__name__})")
    return con


def describe(con, source: str) -> dict[str, str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet({sql_str(source)})").fetchall()
    return {r[0]: r[1] for r in rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=config.HF_FOOD_PARQUET_URL,
                    help="URL or local path of food.parquet (default: Hugging Face)")
    ap.add_argument("--country", default=config.DEFAULT_COUNTRY_TAG,
                    help="countries_tags value to keep, e.g. en:united-kingdom")
    ap.add_argument("--out", default=str(config.CANDIDATES_FILE))
    ap.add_argument("--describe", action="store_true",
                    help="only print the schema of the columns we use, then exit")
    args = ap.parse_args()

    con = connect(remote=args.source.startswith(("http://", "https://", "hf://")))
    print(f"Source: {args.source}")
    t0 = time.time()
    schema = describe(con, args.source)
    print(f"Schema read in {time.time() - t0:.1f}s ({len(schema)} columns)")

    missing = [c for c in REQUIRED_COLUMNS if c not in schema]
    if missing:
        print(f"ERROR: required columns missing from source: {missing}")
        return 1
    columns = [c for c in WANTED_COLUMNS if c in schema]
    skipped = [c for c in WANTED_COLUMNS if c not in schema]

    if args.describe:
        print("\nColumns MarketLens uses (name -> DuckDB type):")
        for c in columns:
            print(f"  {c:20s} {schema[c]}")
        if skipped:
            print(f"\nOptional columns not present (fine): {skipped}")
        return 0

    tag_list = "[" + ", ".join(sql_str(t) for t in config.ALL_CANDIDATE_TAGS) + "]"
    where = [
        f"list_contains(countries_tags, {sql_str(args.country)})",
        f"list_has_any(categories_tags, {tag_list})",
    ]
    if "obsolete" in schema:
        where.append("coalesce(obsolete, false) = false")

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = config.ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    query = (
        f"SELECT {', '.join(columns)} FROM read_parquet({sql_str(args.source)}) "
        f"WHERE {' AND '.join(where)}"
    )
    print("\nRunning filtered extract (this streams only the needed columns; on a")
    print("typical connection expect roughly 5-30 minutes for the remote file).")
    print(f"Filters: country={args.country}, tags={config.ALL_CANDIDATE_TAGS}")
    t0 = time.time()
    con.execute(f"COPY ({query}) TO {sql_str(out_path.as_posix())} (FORMAT parquet, COMPRESSION zstd)")
    elapsed = time.time() - t0

    n = con.execute(f"SELECT count(*) FROM read_parquet({sql_str(out_path.as_posix())})").fetchone()[0]
    per_tag = con.execute(
        f"SELECT t, count(*) FROM (SELECT unnest(categories_tags) AS t "
        f"FROM read_parquet({sql_str(out_path.as_posix())})) "
        f"WHERE t IN {tuple(config.ALL_CANDIDATE_TAGS)} GROUP BY t ORDER BY 2 DESC"
    ).fetchall()

    print(f"\nDone in {elapsed / 60:.1f} min. Candidate products: {n:,}")
    print("Products per candidate category tag (a product can carry several):")
    for tag, cnt in per_tag:
        print(f"  {tag:25s} {cnt:,}")

    meta = {
        "source": args.source,
        "country_tag": args.country,
        "category_tags": config.ALL_CANDIDATE_TAGS,
        "excluded_obsolete": "obsolete" in schema,
        "columns": columns,
        "n_candidates": int(n),
        "per_tag_counts": {t: int(c) for t, c in per_tag},
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duckdb_version": duckdb.__version__,
        "query": query,
        "elapsed_seconds": round(elapsed, 1),
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}\nSaved: {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())