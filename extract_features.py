"""Phase 2: extract and cache every feature representation.

Reads data/products.csv and writes, row-aligned with features/product_ids.npy:
    features/avg_rgb.npy                 (n, 3)
    features/color_hist.npy              (n, 512)
    features/clip_embeddings.npy         (n, 512)
    features/ingredient_embeddings.npy   (n, 384)   sentence-transformer
    features/ingredient_tfidf_lsa.npy    (n, <=256) TF-IDF + SVD baseline
    features/nutrition_features.npy      (n, 8)
    features/feature_manifest.json       shapes, models, timings, file sizes

Features that already exist for the same products are skipped, so re-running
is cheap. If the product list changed (e.g. you scaled the dataset), every
feature is recomputed automatically.

Usage (venv active):
    python extract_features.py                 # everything (first CLIP run downloads ~350 MB once)
    python extract_features.py --only clip     # (re)compute just one feature
    python extract_features.py --force         # recompute everything
    python extract_features.py --no-text-model # skip the sentence-transformer (TF-IDF only)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config
from src import features as F


def neighbours(X: np.ndarray, i: int, k: int = 3, metric: str = "cosine") -> list[int]:
    if metric == "cosine":
        scores = X @ X[i]
        scores[i] = -np.inf
        return list(np.argsort(-scores)[:k])
    d = np.linalg.norm(X - X[i], axis=1)
    d[i] = np.inf
    return list(np.argsort(d)[:k])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=[], choices=list(F.FEATURE_FILES),
                    help="(re)compute only these features")
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    ap.add_argument("--batch-size", type=int, default=32, help="CLIP batch size")
    ap.add_argument("--no-text-model", action="store_true",
                    help="skip the sentence-transformer; keep the TF-IDF baseline only")
    ap.add_argument("--clip-pretrained", default=F.CLIP_PRETRAINED, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if not config.PRODUCTS_CSV.exists():
        print("ERROR: data/products.csv not found. Run prepare_dataset.py first.")
        return 1
    df = pd.read_csv(config.PRODUCTS_CSV, dtype={"code": str}).sort_values("raster_index").reset_index(drop=True)
    ids = df["product_id"].to_numpy(dtype=str)
    paths = df["image_path"].tolist()
    texts = [F.clean_ingredients(t) for t in df["ingredients_text"]]
    n = len(df)
    print(f"Products: {n:,}  (from {config.PRODUCTS_CSV.relative_to(config.ROOT)})")

    fdir = config.FEATURES_DIR
    fdir.mkdir(parents=True, exist_ok=True)
    ids_path = fdir / F.IDS_FILE
    ids_changed = not ids_path.exists() or not np.array_equal(np.load(ids_path), ids)
    if ids_changed and ids_path.exists():
        print("Product list changed since the last run -> recomputing all features.")
        for fname in F.FEATURE_FILES.values():          # remove stale, misaligned files
            (fdir / fname).unlink(missing_ok=True)
    np.save(ids_path, ids)

    manifest = {} if ids_changed else F.read_manifest()
    manifest.setdefault("features", {})

    def needed(name: str) -> bool:
        if args.only:                      # --only always (re)computes what it names
            return name in args.only
        return args.force or ids_changed or not (fdir / F.FEATURE_FILES[name]).exists()

    def save(name: str, arr: np.ndarray, seconds: float, **details):
        path = fdir / F.FEATURE_FILES[name]
        np.save(path, arr.astype(np.float32))
        manifest["features"][name] = {
            "file": path.name, "shape": list(arr.shape), "seconds": seconds,
            "ms_per_item": round(1000 * seconds / max(n, 1), 2),
            "file_kb": round(path.stat().st_size / 1024, 1), **details,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(f"  saved {path.name:28s} shape={tuple(arr.shape)}  {seconds:.1f}s")

    # ---- 1. average RGB ------------------------------------------------- #
    if needed("avg_rgb"):
        print("\n[1/5] Average RGB colour ...")
        arr, s = F.timed(F.extract_avg_rgb, paths)
        save("avg_rgb", arr, s, method="mean R,G,B of 224x224 image, scaled 0-1", metric="euclidean")

    # ---- 2. colour histogram ------------------------------------------- #
    if needed("color_hist"):
        print("\n[2/5] Joint RGB colour histogram (512 bins) ...")
        arr, s = F.timed(F.extract_color_hist, paths)
        save("color_hist", arr, s, method="cv2.calcHist 8x8x8 RGB on 128x128, L2-normalised",
             metric="cosine (equivalently Euclidean on unit vectors)")

    # ---- 3. CLIP ------------------------------------------------------- #
    if needed("clip"):
        print(f"\n[3/5] CLIP {F.CLIP_MODEL} ({args.clip_pretrained}) image embeddings ...")
        print("      first run downloads the model weights once (~350 MB)")
        (arr, device), s = F.timed(F.extract_clip, paths, args.batch_size,
                                   None if args.clip_pretrained == "none" else args.clip_pretrained)
        save("clip", arr, s, model=f"open_clip {F.CLIP_MODEL} / {args.clip_pretrained}",
             device=device, batch_size=args.batch_size, metric="cosine")

    # ---- 4. ingredients ------------------------------------------------ #
    if needed("ingredients_tfidf"):
        print("\n[4/5] Ingredient text: TF-IDF + SVD baseline ...")
        (arr, info), s = F.timed(F.extract_ingredients_tfidf, texts)
        save("ingredients_tfidf", arr, s, method="TF-IDF (1-2 word n-grams, min_df=2) -> TruncatedSVD -> L2",
             metric="cosine", **info)
    if needed("ingredients") and not args.no_text_model:
        print(f"\n[4/5] Ingredient text: sentence embeddings ({F.TEXT_MODEL}) ...")
        print("      first run downloads the model once (~90 MB)")
        try:
            arr, s = F.timed(F.extract_ingredients_st, texts)
            save("ingredients", arr, s, model=F.TEXT_MODEL, metric="cosine",
                 note="text longer than the model's 256-token limit is truncated")
        except Exception as exc:  # no internet / model download blocked
            print(f"  ! sentence-transformer failed ({exc.__class__.__name__}: {exc}).")
            print("    The TF-IDF baseline is available; re-run later with: python extract_features.py --only ingredients")

    # ---- 5. nutrition -------------------------------------------------- #
    if needed("nutrition"):
        print("\n[5/5] Nutrition (z-scores) ...")
        (arr, info), s = F.timed(F.extract_nutrition, df)
        save("nutrition", arr, s, **info)

    manifest.update({"n_products": n, "ids_file": F.IDS_FILE,
                     "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    (fdir / F.MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # ---- verification -------------------------------------------------- #
    print("\n=== Verification ===")
    loaded_ids, feats = F.load_features()
    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))

    check("product_ids aligned with products.csv", np.array_equal(loaded_ids, ids))
    for name, arr in feats.items():
        check(f"{name}: {arr.shape[0]} rows, no NaN/inf", arr.shape[0] == n and np.isfinite(arr).all(),
              f"shape {arr.shape}")
        if name in ("color_hist", "clip", "ingredients", "ingredients_tfidf"):
            norms = np.linalg.norm(arr, axis=1)
            check(f"{name}: unit length (for cosine)", np.allclose(norms, 1, atol=1e-3),
                  f"norm range {norms.min():.4f}-{norms.max():.4f}")
    if "nutrition" in feats:
        z = feats["nutrition"]
        check("nutrition: mean ~0, std ~1 per column",
              np.allclose(z.mean(0), 0, atol=1e-4) and np.allclose(z.std(0), 1, atol=1e-3))

    # ---- sanity: who are product 0's nearest neighbours? ---------------- #
    i = 0
    print(f"\n=== Sanity check: nearest neighbours of #{i} '{df.product_name[i]}' ({df.category[i]}) ===")
    for name, metric in [("avg_rgb", "euclidean"), ("color_hist", "cosine"), ("clip", "cosine"),
                         ("ingredients", "cosine"), ("ingredients_tfidf", "cosine"), ("nutrition", "euclidean")]:
        if name in feats:
            nb = neighbours(feats[name], i, 3, metric)
            names = "; ".join(f"{df.product_name[j][:28]} ({df.category[j]})" for j in nb)
            print(f"  {name:18s} -> {names}")

    print("\nRESULT:", "ALL FEATURE CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    print(f"Feature summary saved to features/{F.MANIFEST_FILE}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())