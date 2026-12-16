"""Feature extraction for MarketLens: five representations of every product.

    avg_rgb      3-d   mean R,G,B of the pack photo            (Lecture 7/8 baseline)
    color_hist   512-d joint RGB histogram, 8x8x8 bins, L2-norm (Lecture 3/5, cv2.calcHist)
    clip         512-d CLIP ViT-B/32 image embedding, L2-norm  (Lecture 5/6/8, open_clip)
    ingredients  384-d sentence embedding of ingredient text   (all-MiniLM-L6-v2)
                 + a TF-IDF/LSA baseline that needs no download
    nutrition    8-d   standardised nutrients per 100 g        (z-scores)

All arrays are saved in features/ with rows in the SAME order as
features/product_ids.npy, so every app can load them without recomputing.
"""
from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config

FEATURE_FILES = {
    "avg_rgb": "avg_rgb.npy",
    "color_hist": "color_hist.npy",
    "clip": "clip_embeddings.npy",
    "ingredients": "ingredient_embeddings.npy",
    "ingredients_tfidf": "ingredient_tfidf_lsa.npy",
    "nutrition": "nutrition_features.npy",
}
IDS_FILE = "product_ids.npy"
MANIFEST_FILE = "feature_manifest.json"
NUTRITION_COLS = list(config.NUTRIENTS.values())

HIST_BINS = [8, 8, 8]                 # 8 x 8 x 8 = 512 bins, as in Lecture 3
HIST_RANGES = [0, 256, 0, 256, 0, 256]
HIST_IMAGE_SIZE = (128, 128)
CLIP_MODEL = "ViT-B-32-quickgelu"   # matches OpenAI weights (avoids QuickGELU mismatch)
CLIP_PRETRAINED = "openai"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_rgb(rel_path: str) -> Image.Image:
    with Image.open(config.ROOT / rel_path) as im:
        return im.convert("RGB")


def l2_normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)


# --------------------------------------------------------------------------- #
# 1. Average RGB  (3 numbers per image, scaled to 0-1)
# --------------------------------------------------------------------------- #
def extract_avg_rgb(paths: list[str]) -> np.ndarray:
    out = []
    for p in paths:
        arr = np.asarray(load_rgb(p).resize((224, 224)), dtype=np.float32)
        out.append(arr.mean(axis=(0, 1)) / 255.0)
    return np.stack(out).astype(np.float32)


# --------------------------------------------------------------------------- #
# 2. Joint RGB colour histogram (512 bins, L2-normalised) — Lecture 3 recipe
# --------------------------------------------------------------------------- #
def color_histogram(img: Image.Image) -> np.ndarray:
    import cv2
    rgb = np.asarray(img.convert("RGB").resize(HIST_IMAGE_SIZE))
    hist = cv2.calcHist([rgb], [0, 1, 2], None, HIST_BINS, HIST_RANGES)
    hist = cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L2)
    return hist.flatten().astype(np.float32)


def extract_color_hist(paths: list[str]) -> np.ndarray:
    return np.stack([color_histogram(load_rgb(p)) for p in paths])


# --------------------------------------------------------------------------- #
# 3. CLIP image embeddings (pretrained, no training) — Lecture 8 recipe
# --------------------------------------------------------------------------- #
def extract_clip(paths: list[str], batch_size: int = 32, pretrained: str | None = CLIP_PRETRAINED,
                 progress: bool = True) -> tuple[np.ndarray, str]:
    import open_clip
    import torch
    from tqdm import tqdm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=pretrained)
    model = model.to(device).eval()
    vectors = []
    starts = range(0, len(paths), batch_size)
    with torch.inference_mode():
        for start in tqdm(starts, desc="CLIP batches", disable=not progress):
            batch = torch.stack([preprocess(load_rgb(p)) for p in paths[start:start + batch_size]]).to(device)
            feats = model.encode_image(batch).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            vectors.append(feats.cpu().numpy())
    return np.concatenate(vectors).astype(np.float32), device


# --------------------------------------------------------------------------- #
# 4. Ingredient text
# --------------------------------------------------------------------------- #
def clean_ingredients(text: str) -> str:
    """Lower-case, drop percentages/numbers and bracket clutter; keep the words."""
    text = str(text or "").lower()
    text = re.sub(r"\d+(?:[.,]\d+)?\s*%?", " ", text)      # 12%, 0.5, 3,2 %
    text = re.sub(r"[\[\]\(\)\{\}*:;]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ,.")


def extract_ingredients_tfidf(texts: list[str], n_components: int = 256, seed: int = config.DEFAULT_SEED):
    """TF-IDF (words + word pairs) reduced with truncated SVD (LSA), then L2-normalised."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                          token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(texts)
    k = max(2, min(n_components, X.shape[0] - 1, X.shape[1] - 1))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Z = svd.fit_transform(X)
        ev = float(np.nansum(svd.explained_variance_ratio_))
    info = {"vocabulary_size": int(X.shape[1]), "svd_components": int(k),
            "svd_explained_variance": round(ev, 4) if np.isfinite(ev) else None}
    return l2_normalise(Z), info


def extract_ingredients_st(texts: list[str], batch_size: int = 64, progress: bool = True) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(TEXT_MODEL, device="cpu")
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=progress, convert_to_numpy=True)
    return emb.astype(np.float32)


# --------------------------------------------------------------------------- #
# 5. Nutrition (standardised)
# --------------------------------------------------------------------------- #
def extract_nutrition(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Z-score the 8 nutrients. Required nutrients are never missing (dataset rule).
    Optional ones (fibre, saturated fat) are filled with the CATEGORY median, then the
    overall median, and the number filled is recorded - never silently set to 0."""
    raw = df[NUTRITION_COLS].astype(float).copy()
    # Drop a nutrient that is missing for (almost) everyone or never varies:
    # it cannot help tell products apart and would only add noise.
    dropped = [c for c in NUTRITION_COLS
               if raw[c].notna().mean() < 0.5 or raw[c].nunique(dropna=True) <= 1]
    cols = [c for c in NUTRITION_COLS if c not in dropped]
    raw = raw[cols]
    filled = {}
    for col in cols:
        miss = raw[col].isna()
        filled[col] = int(miss.sum())
        if miss.any():
            raw[col] = raw[col].fillna(df.groupby("category")[col].transform("median"))
            raw[col] = raw[col].fillna(raw[col].median())
    mean, std = raw.mean(), raw.std(ddof=0).replace(0, 1.0)
    Z = ((raw - mean) / std).to_numpy(dtype=np.float32)
    info = {"columns": cols, "dropped_columns": dropped, "filled_missing": filled,
            "mean": mean.round(4).to_dict(), "std": std.round(4).to_dict(),
            "method": "z-score per nutrient; distance = Euclidean on z-scores"}
    return Z, info


# --------------------------------------------------------------------------- #
# Loading (used by every app)
# --------------------------------------------------------------------------- #
def load_features(features_dir: Path = config.FEATURES_DIR) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    ids_path = features_dir / IDS_FILE
    if not ids_path.exists():
        raise FileNotFoundError("features/product_ids.npy not found. Run: python extract_features.py")
    ids = np.load(ids_path, allow_pickle=False)
    feats = {}
    for name, fname in FEATURE_FILES.items():
        p = features_dir / fname
        if p.exists():
            arr = np.load(p, allow_pickle=False)
            if arr.shape[0] != len(ids):
                raise ValueError(f"{fname} has {arr.shape[0]} rows but there are {len(ids)} product ids. "
                                 "Re-run: python extract_features.py --force")
            feats[name] = arr
    return ids, feats


def read_manifest(features_dir: Path = config.FEATURES_DIR) -> dict:
    p = features_dir / MANIFEST_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, round(time.perf_counter() - t0, 2)