"""Similarity engine shared by all three MarketLens apps.

Each similarity MODE pairs one feature with the distance that suits it:

    mode            feature              measure (higher score = more similar)
    colour          512-bin histogram    cosine similarity
    avg_colour      average RGB          negative Euclidean distance
    clip            CLIP image embedding cosine similarity
    ingredients     MiniLM text embedding cosine similarity  (TF-IDF if missing)
    ingredients_tfidf TF-IDF + SVD       cosine similarity
    nutrition       z-scored nutrients   negative Euclidean distance

Raw scores from different modes live on different scales (a cosine of 0.9 is
not comparable with a distance of 1.3), so before COMBINING modes every score
is converted to a percentile rank among the reference product's candidates:
1.0 = the most similar product under that mode, 0.0 = the least similar.
The weighted combination is the weighted mean of those percentiles.
Percentiles are similarity RANKS - not probabilities or confidence values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from . import features as F


@dataclass(frozen=True)
class Mode:
    key: str            # feature key in features.FEATURE_FILES
    metric: str         # "cosine" or "euclidean"
    label: str          # shown in apps
    score_label: str    # what the raw number means


MODES: dict[str, Mode] = {
    "colour": Mode("color_hist", "cosine", "Visual · colour histogram", "cosine similarity"),
    "avg_colour": Mode("avg_rgb", "euclidean", "Visual · average colour", "Euclidean distance"),
    "clip": Mode("clip", "cosine", "Visual · CLIP", "cosine similarity"),
    "ingredients": Mode("ingredients", "cosine", "Ingredients · text embedding", "cosine similarity"),
    "ingredients_tfidf": Mode("ingredients_tfidf", "cosine", "Ingredients · TF-IDF", "cosine similarity"),
    "nutrition": Mode("nutrition", "euclidean", "Nutrition · z-scores", "Euclidean distance"),
}
# The three dimensions MarketLens compares (used for weights and contradictions)
CORE_MODES = {"visual": "clip", "ingredients": "ingredients", "nutrition": "nutrition"}


def percentile_ranks(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Rank-based percentile in [0, 1] (ties share the average rank). NaN where not valid."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    idx = np.flatnonzero(valid) if valid is not None else np.arange(len(values))
    if len(idx) == 0:
        return out
    if len(idx) == 1:
        out[idx] = 1.0
        return out
    from scipy.stats import rankdata
    out[idx] = (rankdata(values[idx], method="average") - 1) / (len(idx) - 1)
    return out


class SimilarityEngine:
    def __init__(self, products: pd.DataFrame, ids: np.ndarray, feats: dict[str, np.ndarray]):
        products = products.set_index("product_id", drop=False)
        missing = [i for i in ids if i not in products.index]
        if missing:
            raise ValueError(f"{len(missing)} feature ids are not in products.csv (e.g. {missing[:3]}). "
                             "Re-run extract_features.py")
        self.df = products.loc[list(ids)].reset_index(drop=True)   # row i <-> feature row i
        self.ids = np.asarray(ids)
        self.feats = feats
        if "ingredients" not in feats and "ingredients_tfidf" in feats:
            self.feats = {**feats, "ingredients": feats["ingredients_tfidf"]}   # fallback
        self.modes = {m: spec for m, spec in MODES.items() if spec.key in self.feats}
        self.index_of = {pid: i for i, pid in enumerate(self.ids)}

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls) -> "SimilarityEngine":
        ids, feats = F.load_features()
        df = pd.read_csv(config.PRODUCTS_CSV, dtype={"code": str})
        return cls(df, ids, feats)

    def __len__(self) -> int:
        return len(self.ids)

    def find(self, query: str | int) -> int:
        """Row index from a row number, product_id, barcode, or a name fragment."""
        if isinstance(query, (int, np.integer)) or str(query).isdigit() and int(query) < len(self):
            return int(query)
        q = str(query).strip()
        if q in self.index_of:
            return self.index_of[q]
        hit = self.df.index[self.df["code"] == q]
        if len(hit):
            return int(hit[0])
        hit = self.df.index[self.df["product_name"].str.contains(q, case=False, na=False, regex=False)]
        if len(hit):
            return int(hit[0])
        raise KeyError(f"No product matches '{query}'")

    # ------------------------------------------------------------------ #
    def raw_scores(self, i: int, mode: str) -> np.ndarray:
        """Raw score of every product vs product i. Higher = more similar."""
        spec = self.modes[mode]
        X = self.feats[spec.key]
        if spec.metric == "cosine":
            return X @ X[i]
        return -np.linalg.norm(X - X[i], axis=1)

    def candidate_mask(self, i: int, same_category: bool = False,
                       categories: list[str] | None = None) -> np.ndarray:
        mask = np.ones(len(self), dtype=bool)
        mask[i] = False                                     # never return the reference itself
        if same_category:
            mask &= (self.df["category"] == self.df.at[i, "category"]).to_numpy()
        if categories:
            mask &= self.df["category"].isin(categories).to_numpy()
        return mask

    def percentiles(self, i: int, mode: str, mask: np.ndarray | None = None) -> np.ndarray:
        mask = self.candidate_mask(i) if mask is None else mask
        return percentile_ranks(self.raw_scores(i, mode), mask)

    def combined(self, i: int, weights: dict[str, float], mask: np.ndarray | None = None) -> np.ndarray:
        """Weighted mean of per-mode percentiles. weights: {mode: weight >= 0}."""
        w = {m: float(v) for m, v in weights.items() if m in self.modes and v and v > 0}
        if not w:
            raise ValueError("All weights are zero - set at least one weight above 0.")
        mask = self.candidate_mask(i) if mask is None else mask
        total = sum(w.values())
        return sum((v / total) * self.percentiles(i, m, mask) for m, v in w.items())

    # ------------------------------------------------------------------ #
    def top_k(self, i: int, mode: str | None = None, k: int = 10, weights: dict | None = None,
              same_category: bool = False, categories: list[str] | None = None) -> pd.DataFrame:
        """Top-k most similar products. Give a mode, or weights for a combined ranking."""
        mask = self.candidate_mask(i, same_category, categories)
        if weights is not None:
            score = self.combined(i, weights, mask)
            raw, label = score, "weighted percentile"
        else:
            raw = self.raw_scores(i, mode)
            score = percentile_ranks(raw, mask)
            spec = self.modes[mode]
            label = spec.score_label
            if spec.metric == "euclidean":
                raw = -raw                                   # show distance as a positive number
        order = [j for j in np.argsort(-np.nan_to_num(score, nan=-1.0)) if mask[j]][:k]
        out = self.df.loc[order, ["product_id", "product_name", "brand", "category", "thumb_path",
                                  "image_path"]].copy()
        out.insert(0, "rank", range(1, len(order) + 1))
        out["score"] = np.round(raw[order], 4)
        out["score_meaning"] = label
        out["percentile"] = np.round(score[order], 4)
        out["row"] = order
        return out.reset_index(drop=True)

    def neighbour_sets(self, i: int, k: int = 10, modes: list[str] | None = None,
                       same_category: bool = False) -> dict[str, list[int]]:
        modes = modes or list(self.modes)
        return {m: self.top_k(i, m, k, same_category=same_category)["row"].tolist() for m in modes}


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0