"""Step 2 of the data pipeline: clean, sample, download images, build thumbnails.

Reads data/raw/off_candidates.parquet (made by fetch_off_subset.py), applies
transparent inclusion/exclusion rules, draws a reproducible category-balanced
sample, downloads one front-of-pack image per product, validates it, makes a
square thumbnail, and writes the cleaned dataset.

Sampling is stable: every product gets a fixed random rank from hash(seed, barcode),
so a larger --n is a SUPERSET of a smaller one and already-downloaded images
are reused. Re-running never re-downloads images that are already valid.

Usage (PowerShell, venv active):
    python prepare_dataset.py --n 100                 # validation sample
    python prepare_dataset.py --n 600                 # minimum working dataset
    python prepare_dataset.py --n 2500                # final target
    python prepare_dataset.py --n 100 --no-download   # rebuild from images already on disk

Outputs:
    data/products.csv, data/products.parquet       cleaned metadata (one row per product)
    data/dataset_information.json                  provenance, licence, parameters
    images/product_images/<barcode>.jpg            downloaded images (~400 px)
    images/thumbnails/<barcode>.jpg                256x256 padded thumbnails
    outputs/dataset_quality_report.json            counts, exclusions, completeness
    outputs/exclusion_log.csv, outputs/download_log.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from src import config, off_utils


# --------------------------------------------------------------------------- #
# 1. Flatten + clean candidate records
# --------------------------------------------------------------------------- #
def flatten_record(rec: dict) -> dict:
    name, name_lang = off_utils.pick_language_text(rec.get("product_name"))
    ingr, ingr_lang = off_utils.pick_language_text(rec.get("ingredients_text"))
    category, matched = off_utils.assign_category(rec.get("categories_tags"))
    front = off_utils.select_front_image(rec.get("images"))
    row = {
        "code": str(rec.get("code") or "").strip(),
        "product_name": off_utils.clean_text(name),
        "product_name_lang": name_lang,
        "brand": off_utils.first_brand(rec.get("brands")),
        "category": category,
        "category_tags_matched": "|".join(matched),
        "market": next((m for tag, m in config.MARKETS.items()
                        if tag in (rec.get("countries_tags") or [])), "Other"),
        "n_category_groups_matched": sum(
            any(t in matched for t in tags) for tags in config.CATEGORY_RULES.values()),
        "ingredients_text": off_utils.clean_text(ingr),
        "ingredients_lang": ingr_lang,
        "ingredients_n": rec.get("ingredients_n"),
        "nutriscore_grade": (rec.get("nutriscore_grade") or "").lower() or None,
        "nova_group": rec.get("nova_group"),
        "completeness": rec.get("completeness"),
        "last_modified_t": rec.get("last_modified_t"),
        "front_image_key": str(front.get("key")) if front else "",
        "_front": front,
    }
    row.update(off_utils.extract_nutrients(rec.get("nutriments")))
    return row


def exclusion_reason(row: dict) -> str:
    """First failing inclusion rule, or '' if the product is eligible."""
    if not row["code"]:
        return "missing_barcode"
    if not row["product_name"]:
        return "missing_product_name"
    if not row["category"]:
        return "no_target_category"
    if row["_front"] is None:
        return "no_front_image"
    if len(row["ingredients_text"]) < 10:
        return "missing_ingredients_text"
    if row["ingredients_lang"] not in ("en", "main"):
        return "ingredients_not_english_or_main"
    problems = off_utils.nutrition_problems(row)
    if problems:
        return "nutrition:" + problems[0]
    return ""


def stable_rank(code: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{code}".encode()).hexdigest()


# --------------------------------------------------------------------------- #
# 2. Images
# --------------------------------------------------------------------------- #
def make_session(user_agent: str) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": user_agent})
    return s


def validate_image(img: Image.Image) -> tuple[Image.Image | None, str]:
    """Return (RGB image, '') or (None, reason)."""
    try:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        img = img.convert("RGB")
    except Exception as exc:  # corrupted pixel data
        return None, f"decode_error:{exc.__class__.__name__}"
    w, h = img.size
    if min(w, h) < config.MIN_IMAGE_SIDE:
        return None, "image_too_small"
    if float(np.asarray(img, dtype=np.float32).std()) < config.MIN_IMAGE_STD:
        return None, "image_blank"
    return img, ""


def load_local_image(path: Path) -> tuple[Image.Image | None, str]:
    try:
        with Image.open(path) as im:
            im.load()
            return validate_image(im)
    except (UnidentifiedImageError, OSError) as exc:
        return None, f"corrupt_file:{exc.__class__.__name__}"


def download_image(session, urls: list[str], delay: float, timeout: float = 20):
    """Try URLs in order. Returns (PIL image | None, url_used, reason)."""
    reasons = []
    for url in urls:
        try:
            r = session.get(url, timeout=timeout)
            time.sleep(delay)  # be polite: one request at a time with a pause
        except requests.RequestException as exc:
            reasons.append(f"network_error:{exc.__class__.__name__}")
            continue
        if r.status_code != 200:
            reasons.append(f"http_{r.status_code}")
            continue
        if "image" not in r.headers.get("Content-Type", "image"):
            reasons.append("not_an_image")
            continue
        try:
            with Image.open(BytesIO(r.content)) as im:
                im.load()
                img, reason = validate_image(im)
        except (UnidentifiedImageError, OSError) as exc:
            img, reason = None, f"corrupt_download:{exc.__class__.__name__}"
        if img is not None:
            return img, url, ""
        reasons.append(reason)
    return None, "", " | ".join(reasons) or "no_url"


def make_thumbnail(img: Image.Image, size: int = config.THUMB_SIZE) -> Image.Image:
    """Fit inside size x size preserving aspect ratio, centred on white."""
    im = img.copy()
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


# --------------------------------------------------------------------------- #
# 3. Sampling
# --------------------------------------------------------------------------- #
def allocate(n: int, available: dict[str, int]) -> dict[str, int]:
    """Split n across categories as evenly as possible, capped by availability."""
    alloc = {c: 0 for c in available}
    remaining = n
    open_cats = [c for c in available if available[c] > 0]
    while remaining > 0 and open_cats:
        share = max(1, remaining // len(open_cats))
        for c in list(open_cats):
            take = min(share, available[c] - alloc[c], remaining)
            alloc[c] += take
            remaining -= take
            if alloc[c] >= available[c]:
                open_cats.remove(c)
            if remaining == 0:
                break
    return alloc


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="target number of products")
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    ap.add_argument("--categories", nargs="*", default=list(config.CATEGORY_RULES),
                    help="category groups to include (default: all five)")
    ap.add_argument("--oversample", type=float, default=1.4,
                    help="queue this many x the target per category, to absorb failed downloads")
    ap.add_argument("--delay", type=float, default=0.25, help="seconds to pause after each request")
    ap.add_argument("--image-source", choices=["selected", "aws"], default="selected",
                    help="selected = OFF cropped front image (default); aws = raw photo from AWS bucket")
    ap.add_argument("--image-base-url", default=config.OFF_IMAGES_BASE_URL, help=argparse.SUPPRESS)
    ap.add_argument("--aws-base-url", default=config.AWS_IMAGES_BASE_URL, help=argparse.SUPPRESS)
    ap.add_argument("--contact", default="", help="your email, added to the User-Agent (recommended by OFF)")
    ap.add_argument("--no-download", action="store_true", help="use only images already on disk")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel downloads (default 1). 4 is a safe speed-up for 10k+ products")
    ap.add_argument("--candidates", default=str(config.CANDIDATES_FILE))
    args = ap.parse_args()

    cand_path = Path(args.candidates)
    if not cand_path.exists():
        print(f"ERROR: {cand_path} not found. Run: python fetch_off_subset.py")
        return 1
    unknown = [c for c in args.categories if c not in config.CATEGORY_RULES]
    if unknown:
        print(f"ERROR: unknown categories {unknown}. Choose from {list(config.CATEGORY_RULES)}")
        return 1

    for d in (config.PRODUCT_IMAGES_DIR, config.THUMBNAILS_DIR, config.OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ---- load + flatten -------------------------------------------------- #
    print(f"Loading {cand_path} ...")
    records = pq.read_table(cand_path).to_pylist()
    n_retrieved = len(records)
    rows = [flatten_record(r) for r in records]
    print(f"  {n_retrieved:,} candidate records")

    # ---- deduplicate barcodes (keep most recently modified) -------------- #
    df = pd.DataFrame(rows)
    df["_lm"] = pd.to_numeric(df["last_modified_t"], errors="coerce").fillna(0)
    df = df.sort_values(["code", "_lm"], ascending=[True, False])
    dup_mask = df.duplicated("code", keep="first") & (df["code"] != "")
    n_duplicates = int(dup_mask.sum())
    df = df[~dup_mask].drop(columns="_lm")

    # ---- inclusion rules ------------------------------------------------- #
    df["exclusion_reason"] = [exclusion_reason(r) for r in df.to_dict("records")]
    df.loc[(df["exclusion_reason"] == "") & (~df["category"].isin(args.categories)),
           "exclusion_reason"] = "category_not_selected"
    # Corpus-based check: ingredient text that is mostly one-off non-words = failed OCR
    ok = df["exclusion_reason"] == ""
    garbled = off_utils.garbled_ingredients(df.loc[ok, "ingredients_text"].tolist())
    df.loc[df.index[ok][garbled], "exclusion_reason"] = "ingredients_text_garbled"
    eligible = df[df["exclusion_reason"] == ""].copy()
    excluded = df[df["exclusion_reason"] != ""]
    excluded[["code", "product_name", "category", "exclusion_reason"]].to_csv(
        config.EXCLUSION_LOG_FILE, index=False, encoding="utf-8")
    print(f"  duplicates removed: {n_duplicates:,}")
    print(f"  eligible after rules: {len(eligible):,}  (excluded {len(excluded):,})")
    if eligible.empty:
        print("ERROR: no eligible products. Inspect outputs/exclusion_log.csv")
        return 1

    # ---- stable, category-balanced sample -------------------------------- #
    eligible["_rank"] = [stable_rank(c, args.seed) for c in eligible["code"]]
    eligible = eligible.sort_values(["category", "_rank"])
    available = eligible["category"].value_counts().reindex(args.categories, fill_value=0).to_dict()
    target = allocate(args.n, available)
    print("  target per category:", target)

    # Remember where previously cached images came from (reruns keep provenance)
    prev = {}
    if config.DOWNLOAD_LOG_FILE.exists():
        old = pd.read_csv(config.DOWNLOAD_LOG_FILE, dtype=str).fillna("")
        old = old[old["ok"].str.lower() == "true"]
        prev = {r["code"]: (r["url"], r["source"]) for r in old.to_dict("records")}

    user_agent = config.USER_AGENT + (f" ({args.contact})" if args.contact else "")
    session = make_session(user_agent)

    # ---- optional parallel pre-download ----------------------------------- #
    # Downloads every image the loop below may need, several at a time. The loop then finds
    # them on disk, so the selection, order and output are exactly the same as with 1 worker.
    fetched: dict[str, tuple[str, str, str]] = {}     # code -> (url, source, reason)
    if args.workers > 1 and not args.no_download:
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        local = threading.local()
        todo = []
        for cat in args.categories:
            pool = eligible[eligible["category"] == cat]
            queue = pool.head(int(np.ceil(target.get(cat, 0) * args.oversample)) + 2)
            todo += [r for r in queue.to_dict("records")
                     if not (config.PRODUCT_IMAGES_DIR / f"{r['code']}.jpg").exists()]

        def fetch(row):
            if not hasattr(local, "session"):
                local.session = make_session(user_agent)
            urls = off_utils.front_image_urls(row["code"], row["_front"], args.image_source,
                                              args.image_base_url, args.aws_base_url)
            img, url, reason = download_image(local.session, urls, args.delay)
            source = "aws_raw" if url.startswith(args.aws_base_url) else "off_selected"
            if img is not None:
                img.save(config.PRODUCT_IMAGES_DIR / f"{row['code']}.jpg", "JPEG", quality=92)
            return row["code"], (url, source if img is not None else "", reason)

        print(f"  downloading {len(todo):,} images with {args.workers} workers (images already on disk are reused)")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(fetch, r) for r in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="parallel download", unit="img"):
                code, info = fut.result()
                fetched[code] = info

    log_rows, kept = [], []
    for cat in args.categories:
        pool = eligible[eligible["category"] == cat]
        need = target.get(cat, 0)
        queue = pool.head(int(np.ceil(need * args.oversample)) + 2)
        got = 0
        bar = tqdm(queue.to_dict("records"), desc=f"{cat:18s}", unit="img")
        for row in bar:
            if got >= need:
                break
            code = row["code"]
            img_path = config.PRODUCT_IMAGES_DIR / f"{code}.jpg"
            thumb_path = config.THUMBNAILS_DIR / f"{code}.jpg"
            img, url, reason, source = None, "", "", "cache"
            if img_path.exists():
                img, reason = load_local_image(img_path)
                url, source = fetched[code][:2] if code in fetched else prev.get(code, ("", "cache"))
            elif code in fetched:                        # parallel download already tried and failed
                reason = fetched[code][2]
            if img is None and not args.no_download and code not in fetched:
                urls = off_utils.front_image_urls(code, row["_front"], args.image_source,
                                                  args.image_base_url, args.aws_base_url)
                img, url, reason = download_image(session, urls, args.delay)
                source = "aws_raw" if url.startswith(args.aws_base_url) else "off_selected"
                if img is not None:
                    img.save(img_path, "JPEG", quality=92)
            elif img is None:
                reason = reason or "not_on_disk"
            log_rows.append({"code": code, "category": cat, "ok": img is not None,
                             "source": source if img is not None else "", "url": url, "reason": reason})
            if img is None:
                continue
            if not thumb_path.exists():
                make_thumbnail(img).save(thumb_path, "JPEG", quality=90)
            row.update({
                "image_path": img_path.relative_to(config.ROOT).as_posix(),
                "thumb_path": thumb_path.relative_to(config.ROOT).as_posix(),
                "image_url": url,
                "image_source": source,
                "img_width": img.width,
                "img_height": img.height,
            })
            kept.append(row)
            got += 1
        bar.close()
        if got < need:
            print(f"  WARNING: {cat}: only {got}/{need} images obtained")

    pd.DataFrame(log_rows).to_csv(config.DOWNLOAD_LOG_FILE, index=False, encoding="utf-8")
    if not kept:
        print("ERROR: no images obtained. Check outputs/download_log.csv")
        return 1

    # ---- final table ----------------------------------------------------- #
    out = pd.DataFrame(kept)
    cat_order = {c: i for i, c in enumerate(args.categories)}
    # Original/raster order: category (fixed order), then barcode. Deterministic.
    out = out.sort_values(by=["category", "code"],
                          key=lambda s: s.map(cat_order) if s.name == "category" else s)
    out = out.reset_index(drop=True)
    out.insert(0, "raster_index", range(len(out)))
    out.insert(0, "product_id", "OFF-" + out["code"])
    out["source_url"] = out["code"].map(lambda c: config.OFF_PRODUCT_URL.format(code=c))
    meta_file = cand_path.with_suffix(".json")
    cand_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    out["data_version"] = cand_meta.get("extracted_at_utc", "unknown")

    columns = (["product_id", "raster_index", "code", "product_name", "brand", "category", "market",
                "category_tags_matched", "n_category_groups_matched", "ingredients_text",
                "ingredients_lang", "ingredients_n"]
               + list(config.NUTRIENTS.values())
               + ["energy_source", "nutriscore_grade", "nova_group", "completeness",
                  "image_path", "thumb_path", "image_url", "image_source", "img_width",
                  "img_height", "front_image_key", "source_url", "last_modified_t", "data_version"])
    out = out[columns]
    assert out["product_id"].is_unique, "product_id must be unique"
    out.to_csv(config.PRODUCTS_CSV, index=False, encoding="utf-8")
    out.to_parquet(config.PRODUCTS_PARQUET, index=False)

    # ---- quality report -------------------------------------------------- #
    nutr_cols = list(config.NUTRIENTS.values())
    reason_counts = Counter(excluded["exclusion_reason"])
    dl = pd.DataFrame(log_rows)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": {"n_target": args.n, "seed": args.seed, "categories": args.categories,
                       "image_source": args.image_source, "oversample": args.oversample},
        "counts": {
            "candidates_retrieved": n_retrieved,
            "duplicate_barcodes_removed": n_duplicates,
            "excluded_by_rules": int(len(excluded)),
            "eligible": int(len(eligible)),
            "image_attempts": int(len(dl)),
            "image_failures": int((~dl["ok"]).sum()),
            "final_products": int(len(out)),
        },
        "eligible_per_category": {k: int(v) for k, v in available.items()},
        "final_per_category": {k: int(v) for k, v in out["category"].value_counts().items()},
        "final_per_market": {k: int(v) for k, v in out["market"].value_counts().items()},
        "exclusion_reasons": dict(reason_counts.most_common()),
        "image_failure_reasons": {k: int(v) for k, v in dl.loc[~dl["ok"], "reason"].value_counts().items()},
        "products_matching_multiple_groups": int((out["n_category_groups_matched"] > 1).sum()),
        "nutrient_completeness_pct": {c: round(100 * out[c].notna().mean(), 1) for c in nutr_cols},
        "energy_converted_from_kj": int((out["energy_source"] == "converted_from_kj").sum()),
        "nutrient_summary_per_100g": out[nutr_cols].describe().round(2).to_dict(),
        "nutriscore_distribution": {str(k): int(v) for k, v in
                                    out["nutriscore_grade"].fillna("missing").value_counts().items()},
        "ingredients_lang": {k: int(v) for k, v in out["ingredients_lang"].value_counts().items()},
        "n_unique_brands": int(out["brand"].replace("", np.nan).nunique()),
        "top_brands": {k: int(v) for k, v in out["brand"].replace("", "unknown").value_counts().head(10).items()},
        "image_size_px": {"width_median": float(out["img_width"].median()),
                          "height_median": float(out["img_height"].median()),
                          "min_side_min": int(out[["img_width", "img_height"]].min(axis=1).min())},
    }
    config.QUALITY_REPORT_FILE.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    info = {
        "dataset": "Open Food Facts — filtered subset for MarketLens",
        "source_homepage": "https://world.openfoodfacts.org/",
        "source_file": cand_meta.get("source", config.HF_FOOD_PARQUET_URL),
        "source_extracted_at_utc": cand_meta.get("extracted_at_utc"),
        "country_filter": cand_meta.get("country_tag", config.DEFAULT_COUNTRY_TAG),
        "category_rules": config.CATEGORY_RULES,
        "n_products": int(len(out)),
        "seed": args.seed,
        "image_source": args.image_source,
        "licences": {
            "database": "Open Database License (ODbL) v1.0",
            "individual_contents": "Database Contents License (DbCL) v1.0",
            "images": "Creative Commons Attribution-ShareAlike (CC BY-SA); "
                      "packaging may contain third-party trademarks/copyrighted elements",
        },
        "attribution": "Data and images from Open Food Facts (https://world.openfoodfacts.org), "
                       "contributors to the Open Food Facts database.",
        "inclusion_rules": [
            "listed in the country filter and not obsolete",
            "tagged with at least one target category tag (priority order assigns one group)",
            "non-empty barcode and product name; duplicates keep the most recently modified record",
            "has a selected front-of-pack image (front_en preferred, otherwise any front_xx)",
            "ingredient text of 10+ characters in English ('en') or the product's main language",
            "ingredient text is not garbled OCR: at least half its words appear in 3+ other products' lists",
            "energy, fat, carbohydrates, sugars, protein and salt per 100 g all present (missing is never treated as 0)",
            "plausible values: 0-100 g per 100 g, 0-950 kcal, sugars <= carbs, saturates <= fat, "
            "macros sum <= 105 g, declared kcal within 35% of Atwater estimate, "
            "no unusual decimal copied across several nutrients (data-entry error)",
            "image downloads, decodes, is at least 100 px per side and is not blank",
        ],
        "built_at_utc": report["generated_at_utc"],
    }
    config.DATASET_INFO_FILE.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    for k, v in report["counts"].items():
        print(f"  {k:28s} {v:,}")
    print("  final per category:", report["final_per_category"])
    print(f"\nSaved {config.PRODUCTS_CSV.relative_to(config.ROOT)}, "
          f"{config.QUALITY_REPORT_FILE.relative_to(config.ROOT)}, "
          f"{config.DATASET_INFO_FILE.relative_to(config.ROOT)}")
    print("Next: python preview_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())