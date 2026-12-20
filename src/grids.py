"""Grid arrangements and contact-sheet rendering (used by all apps and experiments).

Arrangements return an ORDER of row indices; rendering is separate, so the same
order can be drawn as a PNG (native app, report) or a gallery (Gradio/Streamlit).

    raster        dataset order: category, then barcode (raster_index)
    random        reproducible shuffle with a seed
    reference     the selected product first, then the rest by similarity to it
    pca_grid      no reference needed: features projected with PCA; rows of the
                  grid follow PC1, items inside each row follow PC2, so
                  neighbouring cells hold similar products
    nn_chain      greedy nearest-neighbour walk: each next item is the most
                  similar unvisited one, so similar items sit side by side
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from . import config
from .similarity import SimilarityEngine

ARRANGEMENTS = {
    "raster": "Original order (category, then barcode)",
    "random": "Random order (seeded)",
    "reference": "Similarity to the selected product",
    "pca_grid": "Similarity layout (PCA grid)",
    "nn_chain": "Similarity chain (nearest-neighbour walk)",
}


def arrange(engine: SimilarityEngine, rows, how: str = "raster", *, seed: int = config.DEFAULT_SEED,
            reference: int | None = None, mode: str = "clip", weights: dict | None = None,
            cols: int = 10) -> list[int]:
    rows = np.asarray(list(rows))
    if len(rows) == 0:
        return []
    if how == "raster":
        return rows[np.argsort(engine.df.loc[rows, "raster_index"].to_numpy())].tolist()
    if how == "random":
        return rows[np.random.default_rng(seed).permutation(len(rows))].tolist()
    if how == "reference":
        if reference is None:
            raise ValueError("Pick a reference product for the similarity arrangement.")
        mask = np.zeros(len(engine), dtype=bool)
        mask[rows] = True
        mask[reference] = False
        score = (engine.combined(reference, weights, mask) if weights
                 else engine.percentiles(reference, mode, mask))
        others = rows[rows != reference]
        return [reference] + others[np.argsort(-score[others], kind="stable")].tolist()
    X = engine.feats[engine.modes[mode].key][rows].astype(np.float64)
    if how == "pca_grid":
        return [int(rows[j]) for j in pca_grid_order(X, cols)]
    if how == "nn_chain":
        return [int(rows[j]) for j in nn_chain_order(X, engine.modes[mode].metric)]
    raise ValueError(f"Unknown arrangement '{how}'. Choose from {list(ARRANGEMENTS)}")


def pca_grid_order(X: np.ndarray, cols: int) -> list[int]:
    from sklearn.decomposition import PCA
    if len(X) < 3:
        return list(range(len(X)))
    P = PCA(n_components=2, random_state=config.DEFAULT_SEED).fit_transform(X - X.mean(0))
    by_pc1 = np.argsort(P[:, 0], kind="stable")
    order = []
    for start in range(0, len(by_pc1), cols):
        band = by_pc1[start:start + cols]
        order.extend(band[np.argsort(P[band, 1], kind="stable")].tolist())
    return order


def nn_chain_order(X: np.ndarray, metric: str = "cosine") -> list[int]:
    """Greedy nearest-neighbour walk. Computes one row of distances per step, so memory stays
    small even for 10k+ products (no full N x N matrix)."""
    n = len(X)
    if n < 3:
        return list(range(n))
    X = np.asarray(X, dtype=np.float32)
    if metric == "cosine":
        current = int(np.argmax(X @ X.sum(0)))           # medoid: highest total similarity
        dist = lambda i: 1.0 - X @ X[i]
    else:
        current = int(np.argmin(((X - X.mean(0)) ** 2).sum(1)))   # closest to the centre
        dist = lambda i: ((X - X[i]) ** 2).sum(1)
    visited = np.zeros(n, dtype=bool)
    order = [current]
    visited[current] = True
    for _ in range(n - 1):
        d = dist(current)
        d[visited] = np.inf
        current = int(np.argmin(d))
        visited[current] = True
        order.append(current)
    return order


def neighbour_coherence(engine: SimilarityEngine, order: list[int], cols: int, mode: str = "clip") -> float:
    """Mean similarity between horizontally/vertically adjacent cells (higher = smoother grid).
    Lets us compare arrangements with a number, not just by eye."""
    X = engine.feats[engine.modes[mode].key]
    metric = engine.modes[mode].metric
    sims = []
    for pos, r in enumerate(order):
        for nb in (pos + 1 if (pos + 1) % cols else None, pos + cols):
            if nb is not None and nb < len(order):
                a, b = X[r], X[order[nb]]
                sims.append(float(a @ b) if metric == "cosine" else -float(np.linalg.norm(a - b)))
    return float(np.mean(sims)) if sims else float("nan")


def category_purity(engine: SimilarityEngine, order: list[int], cols: int) -> float:
    """Share of adjacent cell pairs that belong to the same category."""
    cats = engine.df["category"].to_numpy()
    same = []
    for pos, r in enumerate(order):
        for nb in (pos + 1 if (pos + 1) % cols else None, pos + cols):
            if nb is not None and nb < len(order):
                same.append(cats[r] == cats[order[nb]])
    return float(np.mean(same)) if same else float("nan")


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render(engine: SimilarityEngine, order: list[int], title: str, subtitle: str = "", cols: int = 10,
           cell: int = 130, highlight: int | None = None, captions: dict[int, str] | None = None) -> Image.Image:
    df = engine.df
    n_rows = int(np.ceil(len(order) / cols)) if order else 1
    pad, label_h, header_h, legend_h = 8, 30, 70, 30
    W = cols * (cell + pad) + pad
    H = header_h + legend_h + n_rows * (cell + label_h + pad) + pad
    canvas = Image.new("RGB", (W, H), "#F7F6F3")
    d = ImageDraw.Draw(canvas)
    f_title, f_sub, f_lbl = _font(24), _font(14), _font(10)
    d.text((pad + 4, 10), title, fill="#1F1F1F", font=f_title)
    d.text((pad + 4, 42), subtitle, fill="#6B6B6B", font=f_sub)
    x = pad + 4
    present = set(df.loc[order, "category"]) if order else set()
    for cat, colour in config.CATEGORY_COLOURS.items():
        if cat in present:
            d.rectangle([x, header_h + 6, x + 12, header_h + 18], fill=colour)
            d.text((x + 18, header_h + 4), cat, fill="#333333", font=f_sub)
            x += 30 + int(d.textlength(cat, font=f_sub)) + 8
    top = header_h + legend_h
    for pos, r in enumerate(order):
        rr, c = divmod(pos, cols)
        x0, y0 = pad + c * (cell + pad), top + rr * (cell + label_h + pad)
        outline = "#111111" if r == highlight else "#E2E0DA"
        d.rectangle([x0 - 2, y0 - 2, x0 + cell + 1, y0 + cell + label_h + 1], fill="white",
                    outline=outline, width=3 if r == highlight else 1)
        with Image.open(config.ROOT / df.at[r, "thumb_path"]) as im:
            canvas.paste(im.convert("RGB").resize((cell, cell)), (x0, y0))
        d.rectangle([x0, y0 + cell, x0 + cell - 1, y0 + cell + 4],
                    fill=config.CATEGORY_COLOURS.get(df.at[r, "category"], "#999999"))
        text = (captions or {}).get(r, str(df.at[r, "product_name"]))
        while text and d.textlength(text, font=f_lbl) > cell - 6:
            text = text[:-2]
        d.text((x0 + 3, y0 + cell + 8), text, fill="#2B2B2B", font=f_lbl)
    return canvas