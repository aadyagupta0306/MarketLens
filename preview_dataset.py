"""Step 3: validate the prepared dataset and render first image grids.

Checks that the cleaned dataset is internally consistent, then draws contact-sheet
grids in original/raster order and in reproducible random order.

Usage (venv active):
    python preview_dataset.py                    # checks + grids of up to 100 items
    python preview_dataset.py --max-items 200 --cols 20 --seed 7

Outputs:
    outputs/grids/grid_raster.png
    outputs/grids/grid_random_seed<seed>.png
    outputs/validation_report.json
Exit code 0 = all checks passed, 1 = at least one check failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src import config


def font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def run_checks(df: pd.DataFrame) -> list[dict]:
    checks = []

    def check(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    check("dataset not empty", len(df) > 0, f"{len(df)} rows")
    check("product_id unique", df["product_id"].is_unique,
          f"{df['product_id'].duplicated().sum()} duplicates")
    check("barcode unique", df["code"].is_unique, f"{df['code'].duplicated().sum()} duplicates")
    check("raster_index is 0..n-1", list(df["raster_index"]) == list(range(len(df))))
    for col in ("product_name", "category", "ingredients_text"):
        empty = int(df[col].fillna("").astype(str).str.strip().eq("").sum())
        check(f"no empty {col}", empty == 0, f"{empty} empty")
    for col in config.REQUIRED_NUTRIENT_COLS:
        miss = int(df[col].isna().sum())
        check(f"no missing {col}", miss == 0, f"{miss} missing")
    unknown = sorted(set(df["category"]) - set(config.CATEGORY_RULES))
    check("categories are known groups", not unknown, f"unknown: {unknown}")

    missing_files, bad_images, sizes = [], [], []
    for row in df.itertuples():
        for rel in (row.image_path, row.thumb_path):
            p = config.ROOT / rel
            if not p.exists():
                missing_files.append(rel)
        tp = config.ROOT / row.thumb_path
        if tp.exists():
            try:
                with Image.open(tp) as im:
                    im.verify()
                with Image.open(tp) as im:
                    sizes.append(im.size)
            except Exception:
                bad_images.append(row.thumb_path)
    check("all image + thumbnail files exist", not missing_files, f"{len(missing_files)} missing")
    check("all thumbnails decode", not bad_images, f"{len(bad_images)} corrupt")
    expected = (config.THUMB_SIZE, config.THUMB_SIZE)
    check(f"all thumbnails are {expected[0]}x{expected[1]}", all(s == expected for s in sizes),
          f"{sum(s != expected for s in sizes)} wrong size")
    counts = df["category"].value_counts()
    check("every category has >= 10 products", (counts >= 10).all(), counts.to_dict().__repr__())
    return checks


# --------------------------------------------------------------------------- #
# Grid rendering
# --------------------------------------------------------------------------- #
def render_grid(df: pd.DataFrame, title: str, subtitle: str, cols: int, cell: int = 150) -> Image.Image:
    rows = int(np.ceil(len(df) / cols))
    pad, label_h, header_h, legend_h = 8, 30, 74, 34
    W = cols * (cell + pad) + pad
    H = header_h + legend_h + rows * (cell + label_h + pad) + pad
    canvas = Image.new("RGB", (W, H), "#F7F6F3")
    d = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = font(26), font(15), font(11)
    d.text((pad + 4, 12), title, fill="#1F1F1F", font=f_title)
    d.text((pad + 4, 46), subtitle, fill="#6B6B6B", font=f_sub)

    x = pad + 4
    for cat, colour in config.CATEGORY_COLOURS.items():
        if cat not in set(df["category"]):
            continue
        d.rectangle([x, header_h + 8, x + 14, header_h + 22], fill=colour)
        d.text((x + 20, header_h + 6), cat, fill="#333333", font=f_sub)
        x += 30 + int(d.textlength(cat, font=f_sub)) + 10

    top = header_h + legend_h
    for i, row in enumerate(df.itertuples()):
        r, c = divmod(i, cols)
        x0 = pad + c * (cell + pad)
        y0 = top + r * (cell + label_h + pad)
        d.rectangle([x0 - 1, y0 - 1, x0 + cell, y0 + cell + label_h], fill="white", outline="#E2E0DA")
        with Image.open(config.ROOT / row.thumb_path) as im:
            canvas.paste(im.convert("RGB").resize((cell, cell)), (x0, y0))
        colour = config.CATEGORY_COLOURS.get(row.category, "#999999")
        d.rectangle([x0, y0 + cell, x0 + cell - 1, y0 + cell + 4], fill=colour)
        name = str(row.product_name)
        while name and d.textlength(name, font=f_lbl) > cell - 6:
            name = name[:-2]
        if name != str(row.product_name):
            name = name.rstrip() + "…"
        d.text((x0 + 3, y0 + cell + 8), name, fill="#2B2B2B", font=f_lbl)
        d.text((x0 + 3, y0 + 3), str(row.raster_index), fill="#FFFFFF", font=f_lbl,
               stroke_width=2, stroke_fill="#000000")
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-items", type=int, default=100)
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = ap.parse_args()

    if not config.PRODUCTS_CSV.exists():
        print("ERROR: data/products.csv not found. Run prepare_dataset.py first.")
        return 1
    df = pd.read_csv(config.PRODUCTS_CSV, dtype={"code": str})

    print(f"Loaded {len(df)} products from {config.PRODUCTS_CSV.relative_to(config.ROOT)}\n")
    checks = run_checks(df)
    for c in checks:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['check']}" + (f"  ({c['detail']})" if c["detail"] else ""))
    n_fail = sum(not c["passed"] for c in checks)

    print("\nProducts per category:")
    for cat, n in df["category"].value_counts().items():
        print(f"  {cat:20s} {n}")
    nutr = list(config.NUTRIENTS.values())
    print("\nMedian nutrition per 100 g by category:")
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(df.groupby("category")[nutr].median().round(1).to_string())

    # ---- grids ---------------------------------------------------------- #
    config.GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    k = min(args.max_items, len(df))
    # For the preview, take an evenly spread subset in raster order so every category shows.
    idx = np.linspace(0, len(df) - 1, k).round().astype(int) if len(df) > k else np.arange(len(df))
    sub = df.iloc[np.unique(idx)]
    raster = render_grid(sub, "MarketLens — original / raster order",
                         f"{len(sub)} of {len(df)} products · ordered by category, then barcode",
                         args.cols)
    raster_path = config.GRIDS_DIR / "grid_raster.png"
    raster.save(raster_path)

    rng = np.random.default_rng(args.seed)
    shuffled = sub.iloc[rng.permutation(len(sub))]
    rnd = render_grid(shuffled, "MarketLens — random order",
                      f"{len(sub)} products · numpy default_rng(seed={args.seed}) permutation",
                      args.cols)
    rnd_path = config.GRIDS_DIR / f"grid_random_seed{args.seed}.png"
    rnd.save(rnd_path)
    print(f"\nSaved {raster_path.relative_to(config.ROOT)}\nSaved {rnd_path.relative_to(config.ROOT)}")

    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "n_products": int(len(df)), "checks": checks, "n_failed": n_fail}
    (config.OUTPUTS_DIR / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nRESULT:", "ALL CHECKS PASSED" if n_fail == 0 else f"{n_fail} CHECK(S) FAILED")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())