"""2-D maps of a feature space (PCA, t-SNE, UMAP), as in Lecture 6.

These are exploratory maps, not ground truth: distances and gaps in 2-D are
distorted, so similarity is always computed in the original feature space.
"""
from __future__ import annotations

import numpy as np

from . import config

METHODS = ["PCA", "t-SNE", "UMAP"]
TSNE_MAX_POINTS = 3000          # t-SNE is slow; above this we map a fixed random sample


def umap_available() -> bool:
    """Cheap check (importing umap itself takes ~20 s because of numba)."""
    import importlib.util
    return importlib.util.find_spec("umap") is not None


def project(X: np.ndarray, method: str = "PCA", seed: int = config.DEFAULT_SEED,
            max_points: int | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (rows used, 2-D coordinates, info). Rows are indices into X."""
    n = len(X)
    rows = np.arange(n)
    cap = max_points or (TSNE_MAX_POINTS if method != "PCA" else n)
    if n > cap:
        rows = np.sort(np.random.default_rng(seed).choice(n, size=cap, replace=False))
    Xs = X[rows].astype(np.float64)
    info: dict = {"method": method, "n_points": int(len(rows)), "sampled": bool(len(rows) < n)}
    if method == "PCA":
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=seed)
        xy = pca.fit_transform(Xs)
        info["explained_variance"] = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    elif method == "t-SNE":
        from sklearn.manifold import TSNE
        perplexity = float(min(30, max(5, (len(Xs) - 1) // 3)))
        xy = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
                  random_state=seed).fit_transform(Xs)
        info["perplexity"] = perplexity
    elif method == "UMAP":
        import umap
        xy = umap.UMAP(n_components=2, n_neighbors=min(15, len(Xs) - 1), min_dist=0.1,
                       metric="cosine", random_state=seed, n_jobs=1).fit_transform(Xs)
    else:
        raise ValueError(f"Unknown method {method}")
    return rows, np.asarray(xy, dtype=np.float32), info