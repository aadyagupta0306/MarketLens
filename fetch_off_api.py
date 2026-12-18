"""Fast alternative to fetch_off_subset.py: get the candidate products from the
official Open Food Facts search API instead of the 7+ GB Parquet dump.

One request returns up to 100 UK products in one category group, with only the
fields we need. The script respects the documented search limit of 10 requests
per minute (it waits ~6.5 s between requests), so ~50 requests take ~6 minutes.

The output has the SAME format as fetch_off_subset.py, so prepare_dataset.py
works unchanged:
    data/raw/off_candidates.parquet
    data/raw/off_candidates.json

The API only pages through the first 1,000 results of one search, so a group
can return at most 1,000 products per sort order. Runs are MERGED into the
existing candidates file (use --fresh to start over), so you can top up one
group, or add a different --sort to reach products beyond the first 1,000.

Usage (VS Code terminal, venv active):
    python fetch_off_api.py                               # all groups
    python fetch_off_api.py --groups Crisps Biscuits      # top up two groups
    python fetch_off_api.py --sort created_t              # another 1,000 per group
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src import config

API_URL = "https://world.openfoodfacts.org/api/v2/search"
FIELDS = [
    "code", "product_name", "product_name_en", "brands", "categories_tags", "countries_tags",
    "ingredients_text", "ingredients_text_en", "ingredients_n", "nutriments", "images",
    "image_front_url", "nutriscore_grade", "nova_group", "completeness", "last_modified_t",
    "lang", "obsolete",
]
MAX_SEARCH_RESULTS = 1000   # the API refuses pages beyond the first 1,000 results
FRONT_URL_RE = re.compile(r"/(front_[a-z]{2,3})\.(\d+)\.\d+\.jpg")


def _num(v, cast=float):
    try:
        return None if v in (None, "") else cast(float(v))
    except (TypeError, ValueError):
        return None


def _lang_list(main_text, en_text) -> list[dict]:
    out = []
    if isinstance(main_text, str) and main_text.strip():
        out.append({"lang": "main", "text": main_text})
    if isinstance(en_text, str) and en_text.strip():
        out.append({"lang": "en", "text": en_text})
    return out


def to_dump_format(p: dict) -> dict:
    """Convert one API product into the same nested layout as the Parquet dump."""
    nutr = p.get("nutriments") or {}
    nutriments = [{"name": k, "100g": _num(nutr.get(f"{k}_100g"))} for k in config.NUTRIENTS]
    kj = _num(nutr.get("energy-kj_100g"))
    if kj is None and (nutr.get("energy_unit") in (None, "", "kJ")):
        kj = _num(nutr.get("energy_100g"))  # 'energy' is stored in kJ
    nutriments.append({"name": "energy-kj", "100g": kj})

    images = []
    for key, v in (p.get("images") or {}).items():
        if str(key).startswith("front_") and isinstance(v, dict):
            images.append({"key": str(key), "imgid": None if v.get("imgid") is None else str(v.get("imgid")),
                           "rev": None if v.get("rev") is None else str(v.get("rev"))})
    if not images and isinstance(p.get("image_front_url"), str):
        m = FRONT_URL_RE.search(p["image_front_url"])
        if m:
            images.append({"key": m.group(1), "imgid": None, "rev": m.group(2)})

    return {
        "code": str(p.get("code") or ""),
        "product_name": _lang_list(p.get("product_name"), p.get("product_name_en")),
        "brands": p.get("brands") if isinstance(p.get("brands"), str) else None,
        "categories_tags": [str(t) for t in (p.get("categories_tags") or [])],
        "countries_tags": [str(t) for t in (p.get("countries_tags") or [])],
        "ingredients_text": _lang_list(p.get("ingredients_text"), p.get("ingredients_text_en")),
        "ingredients_n": _num(p.get("ingredients_n"), int),
        "nutriments": nutriments,
        "images": images,
        "nutriscore_grade": p.get("nutriscore_grade") if isinstance(p.get("nutriscore_grade"), str) else None,
        "nova_group": _num(p.get("nova_group"), int),
        "completeness": _num(p.get("completeness")),
        "last_modified_t": _num(p.get("last_modified_t"), int),
        "lang": p.get("lang") if isinstance(p.get("lang"), str) else None,
        "obsolete": bool(p.get("obsolete")) and p.get("obsolete") not in ("", "0", 0, False),
    }


SCHEMA = pa.schema([
    ("code", pa.string()),
    ("product_name", pa.list_(pa.struct([("lang", pa.string()), ("text", pa.string())]))),
    ("brands", pa.string()),
    ("categories_tags", pa.list_(pa.string())),
    ("countries_tags", pa.list_(pa.string())),
    ("ingredients_text", pa.list_(pa.struct([("lang", pa.string()), ("text", pa.string())]))),
    ("ingredients_n", pa.int64()),
    ("nutriments", pa.list_(pa.struct([("name", pa.string()), ("100g", pa.float64())]))),
    ("images", pa.list_(pa.struct([("key", pa.string()), ("imgid", pa.string()), ("rev", pa.string())]))),
    ("nutriscore_grade", pa.string()),
    ("nova_group", pa.int64()),
    ("completeness", pa.float64()),
    ("last_modified_t", pa.int64()),
    ("lang", pa.string()),
    ("obsolete", pa.bool_()),
])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--country", default="united-kingdom", help="country tag in English, e.g. united-kingdom")
    ap.add_argument("--groups", nargs="*", default=list(config.CATEGORY_RULES),
                    help="category groups to fetch (default: all)")
    ap.add_argument("--sort", default="", help="API sort_by, e.g. created_t, last_modified_t, "
                    "product_name (default: API default = popularity)")
    ap.add_argument("--max-per-group", type=int, default=MAX_SEARCH_RESULTS,
                    help="max products per group in this run (API limit: 1,000)")
    ap.add_argument("--fresh", action="store_true", help="ignore the existing candidates file")
    ap.add_argument("--page-size", type=int, default=100)
    ap.add_argument("--wait", type=float, default=6.5, help="seconds between requests (limit: 10/min)")
    ap.add_argument("--contact", default="", help="your email, added to the User-Agent")
    ap.add_argument("--api-url", default=API_URL, help=argparse.SUPPRESS)
    args = ap.parse_args()

    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=3,
            status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])))
    s.mount("http://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1)))
    s.headers["User-Agent"] = config.USER_AGENT + (f" ({args.contact})" if args.contact else "")

    unknown = [g for g in args.groups if g not in config.CATEGORY_RULES]
    if unknown:
        print(f"ERROR: unknown groups {unknown}. Choose from {list(config.CATEGORY_RULES)}")
        return 1
    limit = min(args.max_per_group, MAX_SEARCH_RESULTS)

    # ---- merge with what we already have --------------------------------- #
    products: dict[str, dict] = {}
    old_meta: dict = {}
    meta_path = config.CANDIDATES_FILE.with_suffix(".json")
    if config.CANDIDATES_FILE.exists() and not args.fresh:
        for rec in pq.read_table(config.CANDIDATES_FILE).to_pylist():
            products[rec["code"]] = rec
        if meta_path.exists():
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"Merging into existing file: {len(products):,} products already saved")
    n_start = len(products)

    per_group: dict[str, dict] = {}
    n_requests, t0 = 0, time.time()
    for group in args.groups:
        tags = config.CATEGORY_RULES[group]
        got, new, total, page = 0, 0, None, 1
        while got < limit:
            params = {
                "categories_tags": "|".join(tags),      # '|' = OR across the group's tags
                "countries_tags_en": args.country,
                "fields": ",".join(FIELDS),
                "page_size": args.page_size,
                "page": page,
            }
            if args.sort:
                params["sort_by"] = args.sort
            data = None
            for attempt in range(1, 4):                 # up to 3 tries per page
                if n_requests:
                    time.sleep(args.wait)
                try:
                    r = s.get(args.api_url, params=params, timeout=60)
                    n_requests += 1
                    if r.status_code == 401:            # past the 1,000-result window
                        break
                    r.raise_for_status()
                    data = r.json()
                    break
                except (requests.RequestException, ValueError) as exc:
                    cool = 60 * attempt
                    print(f"  ! {group} page {page}: {exc.__class__.__name__} "
                          f"(try {attempt}/3) - server busy, waiting {cool}s")
                    time.sleep(cool)
            if data is None:
                print(f"  ! {group}: stopping at page {page} (server limit or still busy)")
                break
            total = data.get("count", 0) if total is None else total
            batch = data.get("products") or []
            for p in batch:
                rec = to_dump_format(p)
                if rec["code"] and not rec["obsolete"] and rec["code"] not in products:
                    products[rec["code"]] = rec
                    new += 1
            got += len(batch)
            print(f"  {group:18s} page {page:>3}: +{len(batch):>3}  ({got:,} of {total:,} available)"
                  f"  · {len(products):,} unique so far · {time.time() - t0:,.0f}s")
            if len(batch) < args.page_size or got >= total:
                break
            page += 1
        per_group[group] = {"available": int(total or 0), "fetched": int(got), "new": int(new)}

    if not products:
        print("ERROR: no products fetched. Check your internet connection and try again.")
        return 1

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(products.values()), schema=SCHEMA)
    pq.write_table(table, config.CANDIDATES_FILE, compression="zstd")

    group_counts: dict[str, int] = {}
    for rec in products.values():
        tags = set(rec["categories_tags"])
        for g, gtags in config.CATEGORY_RULES.items():
            if tags & set(gtags):
                group_counts[g] = group_counts.get(g, 0) + 1
    tag_counts: dict[str, int] = {}
    for rec in products.values():
        for t in rec["categories_tags"]:
            if t in config.ALL_CANDIDATE_TAGS:
                tag_counts[t] = tag_counts.get(t, 0) + 1
    runs = old_meta.get("runs", [])
    runs.append({"at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "country": args.country,
                 "groups": args.groups, "sort": args.sort or "default (popularity)",
                 "per_group": per_group, "new_products": len(products) - n_start,
                 "n_requests": n_requests})
    meta = {
        "source": f"{API_URL} (Open Food Facts search API v2)",
        "country_tag": ", ".join(sorted({f"en:{r.get('country', 'united-kingdom')}" for r in runs})),
        "category_tags": config.ALL_CANDIDATE_TAGS,
        "excluded_obsolete": True,
        "runs": runs,
        "candidates_per_group": group_counts,
        "n_candidates": len(products),
        "per_tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: -kv[1])),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    config.CANDIDATES_FILE.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min, {n_requests} requests. "
          f"New products this run: {len(products) - n_start:,}")
    for g, v in per_group.items():
        print(f"  {g:18s} fetched {v['fetched']:,} of {v['available']:,} available ({v['new']:,} new)")
    print(f"\nTotal saved candidates: {len(products):,}")
    for g in config.CATEGORY_RULES:
        print(f"  {g:18s} {group_counts.get(g, 0):,}")
    print(f"Saved {config.CANDIDATES_FILE.relative_to(config.ROOT)} (+ .json)")
    print("Next: python prepare_dataset.py --n 100 --contact your.email")
    return 0


if __name__ == "__main__":
    sys.exit(main())