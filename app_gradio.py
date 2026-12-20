"""MarketLens — Gradio app.

Same backend and saved features as the Streamlit app, with a Gradio interface:
    Explorer        image grid in 5 arrangements; click a product to inspect it
    Similarity Lab  weighted multimodal search + agreement between representations
    Discoveries     the Similarity Contradiction Detector
    Landscape       PCA / t-SNE / UMAP maps of each feature space

Run (venv active, from the project folder):
    python app_gradio.py
then open the local URL it prints (usually http://127.0.0.1:7860).
"""
from __future__ import annotations

from functools import lru_cache

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px

from src import config
from src import contradictions as C
from src import grids as G
from src import landscape as L
from src.similarity import SimilarityEngine, jaccard

# Load the heavy libraries once, before Gradio starts. Gradio runs several handlers at the
# same time in separate threads; on Python 3.14 two threads importing scipy at the same
# moment can deadlock ("_DeadlockError"), so we import them here, in the main thread.
import scipy.stats  # noqa: E402,F401
import sklearn.decomposition  # noqa: E402,F401
import sklearn.manifold  # noqa: E402,F401

ENG = SimilarityEngine.load()
ENG.top_k(0, "clip", 3)  # warm-up: runs the full similarity path once at startup
DF = ENG.df
N = len(ENG)
COMPARE = ["clip", "colour", "ingredients", "nutrition"]
MODE_CHOICES = [(ENG.modes[m].label, m) for m in COMPARE]
ARR_CHOICES = [("Original", "raster"), ("Random", "random"), ("Similar to selected", "reference"),
               ("PCA grid", "pca_grid"), ("Similarity chain", "nn_chain")]
CATS = list(config.CATEGORY_RULES)
PRODUCT_CHOICES = [(f"{r.product_name} · {r.brand or '—'} · {r.category}", i) for i, r in DF.iterrows()]
COLS = 6

CSS = """
.ml-title h1 {margin-bottom: 0;}
.ml-small {font-size: 0.85rem; color: #6b6b6b;}
"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def thumb(i: int) -> str:
    return str(config.ROOT / DF.at[i, "thumb_path"])


def short(text: str, n: int = 38) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n - 1] + "…"


def nutrition_df(rows: list[int]) -> pd.DataFrame:
    data = {"nutrient (per 100 g)": [f"{lab} ({unit})" for lab, unit in C.NUTRIENT_LABELS.values()]}
    for n, i in enumerate(rows):
        data[short(DF.at[i, "product_name"], 24) + " " * n] = [
            "—" if pd.isna(DF.at[i, c]) else f"{DF.at[i, c]:g}" for c in C.NUTRIENT_LABELS]
    return pd.DataFrame(data)


def details(i: int, mode: str, k: int = 6):
    """Everything shown for a selected product."""
    i = int(i)
    r = DF.loc[i]
    grade = str(r.nutriscore_grade or "").upper() or "not available"
    md = (f"### {r.product_name}\n**{r.brand or '—'}** · {r.category} · Nutri-Score **{grade}**  \n"
          f"Barcode {r.code} · [Open Food Facts ↗]({r.source_url})\n\n"
          f"<details><summary>Ingredients</summary>{r.ingredients_text}</details>")
    top = ENG.top_k(i, mode, k)
    spec = ENG.modes[mode]
    similar = [(thumb(t.row), f"{short(t.product_name, 26)} · {spec.score_label} {t.score:.3f}")
               for t in top.itertuples()]
    return str(config.ROOT / r.image_path), md, nutrition_df([i]), similar, top["row"].tolist()


# --------------------------------------------------------------------------- #
# Explorer
# --------------------------------------------------------------------------- #
def build_grid(cats, query, how, feat, seed, per_page, page, sel):
    mask = DF["category"].isin(cats or [])
    if query and query.strip():
        q = query.strip()
        mask &= (DF["product_name"].str.contains(q, case=False, na=False, regex=False)
                 | DF["brand"].fillna("").str.contains(q, case=False, regex=False))
    rows = list(np.flatnonzero(mask.to_numpy()))
    if not rows:
        return [], [], "**No products match these filters.** Clear the search or tick more categories.", \
            gr.update(maximum=1, value=1)
    note = ""
    if how == "reference" and sel not in rows:
        rows = [sel] + rows
        note = " · the selected product is outside the filters, shown first as reference"
    if how == "nn_chain" and len(rows) > 1500:
        rows, note = rows[:1500], " · chain limited to the first 1,500 products"
    order = G.arrange(ENG, rows, how, seed=int(seed or 0), reference=int(sel), mode=feat, cols=COLS)
    per_page = int(per_page)
    pages = max(1, int(np.ceil(len(order) / per_page)))
    page = min(max(1, int(page or 1)), pages)
    shown = order[(page - 1) * per_page: page * per_page]
    coh = G.neighbour_coherence(ENG, order, COLS, "clip")
    pur = G.category_purity(ENG, order, COLS)
    stats = (f"**{len(order):,} products** · page {page} of {pages} · neighbour similarity (CLIP) "
             f"**{coh:.3f}** · same-category neighbours **{pur:.0%}**{note}  \n"
             f"<span class='ml-small'>{G.ARRANGEMENTS[how]}</span>")
    items = [(thumb(i), ("● " if i == sel else "") + short(DF.at[i, "product_name"])) for i in shown]
    return items, shown, stats, gr.update(maximum=pages, value=page)


def pick_from_grid(shown, mode, evt: gr.SelectData):
    i = int(shown[evt.index])
    return (i, *details(i, mode))


def pick_from_similar(similar_rows, mode, evt: gr.SelectData):
    i = int(similar_rows[evt.index])
    return (i, *details(i, mode))


# --------------------------------------------------------------------------- #
# Similarity Lab
# --------------------------------------------------------------------------- #
def lab(sel, w_vis, vis_mode, w_ing, w_nut, k, same_cat):
    sel = int(sel)
    weights = {vis_mode: w_vis, "ingredients": w_ing, "nutrition": w_nut}
    if sum(weights.values()) == 0:
        return [], pd.DataFrame(), None, "⚠️ All weights are zero. Raise at least one slider."
    top = ENG.top_k(sel, k=int(k), weights=weights, same_category=same_cat)
    mask = ENG.candidate_mask(sel, same_cat)
    pct = {m: ENG.percentiles(sel, m, mask) for m in (vis_mode, "ingredients", "nutrition")}
    gallery = [(thumb(r), f"{short(n, 24)} · {s:.3f}") for r, n, s in
               zip(top["row"], top["product_name"], top["score"])]
    table = pd.DataFrame({"rank": top["rank"], "product": top["product_name"], "brand": top["brand"],
                          "category": top["category"], "combined": top["score"],
                          "looks pct": [round(pct[vis_mode][r], 3) for r in top["row"]],
                          "ingredients pct": [round(pct["ingredients"][r], 3) for r in top["row"]],
                          "nutrition pct": [round(pct["nutrition"][r], 3) for r in top["row"]]})
    sets = ENG.neighbour_sets(sel, 5, COMPARE, same_category=same_cat)
    J = np.array([[jaccard(sets[a], sets[b]) for b in COMPARE] for a in COMPARE])
    fig = px.imshow(J, x=COMPARE, y=COMPARE, text_auto=".2f", zmin=0, zmax=1, color_continuous_scale="Greys",
                    title="Overlap of top-5 neighbour sets (Jaccard)")
    fig.update_layout(height=360, template="simple_white", margin=dict(l=10, r=10, t=50, b=10))
    total = sum(weights.values())
    note = ("Combined score = weighted mean of percentile ranks: "
            + " + ".join(f"{v / total:.2f}×{m}" for m, v in weights.items() if v > 0)
            + ". Percentiles are ranks (1 = most similar), not probabilities.")
    return gallery, table, fig, note


# --------------------------------------------------------------------------- #
# Discoveries
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=16)
def detect_cached(high: float, low: float, cross: bool) -> pd.DataFrame:
    return C.detect(ENG, {"high": high, "low": low}, top_per_type=200, exclude_same_brand=cross)


def discoveries(kind, high, low, cross):
    found = detect_cached(round(high, 2), round(low, 2), bool(cross))
    counts = " · ".join(f"**{t}** {lab}: {int((found['type'] == t).sum()) if not found.empty else 0}"
                        for t, lab in C.TYPE_LABELS.items())
    if found.empty:
        return pd.DataFrame(), counts, pd.DataFrame()
    part = found[found["type"] == kind].head(40).reset_index(drop=True)
    table = part[["category", "name_a", "brand_a", "name_b", "brand_b", "visual_pct", "ingredient_pct",
                  "nutrition_pct", "disagreement"]].rename(columns={
        "name_a": "product A", "brand_a": "brand A", "name_b": "product B", "brand_b": "brand B",
        "visual_pct": "looks", "ingredient_pct": "ingredients", "nutrition_pct": "nutrition"})
    return table, counts, part


def show_pair(part: pd.DataFrame, evt: gr.SelectData):
    if part is None or len(part) == 0:
        return [], "", pd.DataFrame()
    r = part.iloc[evt.index[0]]
    a, b = int(r.row_a), int(r.row_b)
    imgs = [(thumb(a), f"A · {short(r.name_a, 30)}"), (thumb(b), f"B · {short(r.name_b, 30)}")]
    md = (f"### {r.type_label}\nLooks **{r.visual_pct:.2f}** · ingredients **{r.ingredient_pct:.2f}** · "
          f"nutrition **{r.nutrition_pct:.2f}** (percentiles within {r.category.lower()}; 1 = most similar pair)  \n"
          f"{r.explanation}\n\n**A ingredients:** {DF.at[a, 'ingredients_text']}\n\n"
          f"**B ingredients:** {DF.at[b, 'ingredients_text']}")
    return imgs, md, nutrition_df([a, b])


# --------------------------------------------------------------------------- #
# Landscape
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=24)
def projection(feat: str, method: str):
    return L.project(ENG.feats[ENG.modes[feat].key], method)


def landscape(feat, method, sel):
    rows, xy, info = projection(feat, method)
    plot = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "product": DF.loc[rows, "product_name"].to_numpy(),
                         "brand": DF.loc[rows, "brand"].fillna("").to_numpy(),
                         "category": DF.loc[rows, "category"].to_numpy()})
    fig = px.scatter(plot, x="x", y="y", color="category", color_discrete_map=config.CATEGORY_COLOURS,
                     hover_data={"product": True, "brand": True, "x": False, "y": False},
                     template="simple_white", height=600)
    fig.update_traces(marker=dict(size=7, opacity=0.8))
    if int(sel) in set(rows):
        j = int(np.flatnonzero(rows == int(sel))[0])
        fig.add_scatter(x=[xy[j, 0]], y=[xy[j, 1]], mode="markers", name="selected",
                        marker=dict(symbol="star", size=20, color="black"))
    fig.update_layout(xaxis_title=f"{method} 1", yaxis_title=f"{method} 2", margin=dict(l=10, r=10, t=20, b=10))
    note = f"{info['n_points']:,} products"
    if "explained_variance" in info:
        note += f" · PC1 + PC2 explain {sum(info['explained_variance']):.1%} of the variance"
    note += (". Exploratory map: 2-D distances are distorted, so clusters are hypotheses, "
             "not proven market segments.")
    return fig, note


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
with gr.Blocks(title="MarketLens") as demo:
    sel = gr.State(0)
    shown = gr.State([])
    similar_rows = gr.State([])
    pair_table = gr.State(pd.DataFrame())

    gr.Markdown("# MarketLens\nDo products that **look** alike actually **contain** and **deliver** the same "
                f"thing? · {N:,} UK snack products from Open Food Facts", elem_classes="ml-title")

    with gr.Tab("Explorer"):
        with gr.Row():
            cats = gr.CheckboxGroup(CATS, value=CATS, label="Categories", scale=3)
            query = gr.Textbox(label="Search name or brand", placeholder="e.g. digestive, Walkers", scale=2)
        with gr.Row():
            how = gr.Radio(ARR_CHOICES, value="raster", label="Arrangement", scale=3)
            feat = gr.Dropdown(MODE_CHOICES, value="clip", label="Similarity feature", scale=1)
            seed = gr.Number(value=config.DEFAULT_SEED, precision=0, label="Random seed", scale=1)
            per_page = gr.Dropdown([24, 48, 96], value=48, label="Per page", scale=1)
            page = gr.Slider(1, 2, value=1, step=1, label="Page", scale=1)
        stats = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=3):
                grid = gr.Gallery(label="Products (click one to inspect)", columns=COLS, height=760,
                                  object_fit="contain", allow_preview=False)
            with gr.Column(scale=1, min_width=300):
                sel_img = gr.Image(label="Selected product", height=260, interactive=False)
                sel_md = gr.Markdown()
                sel_nutr = gr.Dataframe(label="Nutrition", interactive=False)
                sim_mode = gr.Dropdown(MODE_CHOICES, value="clip", label="Find similar by")
                sim_gallery = gr.Gallery(label="Most similar (click to select)", columns=3, height=300,
                                         object_fit="contain", allow_preview=False)

    with gr.Tab("Similarity Lab"):
        lab_product = gr.Dropdown(PRODUCT_CHOICES, value=0, label="Reference product")
        with gr.Row():
            w_vis = gr.Slider(0, 1, 1, step=0.05, label="Visual weight")
            vis_mode = gr.Dropdown([("Visual · CLIP", "clip"), ("Visual · colour histogram", "colour")],
                                   value="clip", label="Visual feature")
            w_ing = gr.Slider(0, 1, 1, step=0.05, label="Ingredients weight")
            w_nut = gr.Slider(0, 1, 1, step=0.05, label="Nutrition weight")
            k = gr.Slider(3, 20, 8, step=1, label="Results (k)")
            same_cat = gr.Checkbox(False, label="Same category only")
        lab_note = gr.Markdown()
        lab_gallery = gr.Gallery(columns=8, height=280, object_fit="contain", allow_preview=False)
        lab_table = gr.Dataframe(interactive=False)
        lab_plot = gr.Plot()

    with gr.Tab("Discoveries"):
        gr.Markdown("Pairs in the same category where **looks**, **ingredients** and **nutrition** disagree "
                    "(percentiles among all pairs in the category). Click a row to compare the two products.")
        with gr.Row():
            kind = gr.Radio([(f"{t} · {lab}", t) for t, lab in C.TYPE_LABELS.items()], value="A", label="Type")
            high = gr.Slider(0.80, 0.99, 0.90, step=0.01, label="'High' = top … percentile")
            low = gr.Slider(0.05, 0.50, 0.30, step=0.05, label="'Low' = below …")
            cross = gr.Checkbox(True, label="Different brands only")
        disc_counts = gr.Markdown()
        disc_table = gr.Dataframe(interactive=False, wrap=True)
        with gr.Row():
            pair_imgs = gr.Gallery(columns=2, height=300, object_fit="contain", allow_preview=False, scale=1)
            with gr.Column(scale=2):
                pair_md = gr.Markdown()
                pair_nutr = gr.Dataframe(value=pd.DataFrame({"Click a row above to compare a pair": []}),
                                         interactive=False)

    with gr.Tab("Landscape"):
        with gr.Row():
            map_feat = gr.Dropdown(MODE_CHOICES, value="clip", label="Feature space")
            map_method = gr.Radio(L.METHODS if L.umap_available() else ["PCA", "t-SNE"], value="PCA",
                                  label="Projection")
        map_plot = gr.Plot()
        map_note = gr.Markdown()

    # ---- wiring --------------------------------------------------------- #
    grid_inputs = [cats, query, how, feat, seed, per_page, page, sel]
    grid_outputs = [grid, shown, stats, page]
    detail_outputs = [sel_img, sel_md, sel_nutr, sim_gallery, similar_rows]
    for ctrl in (cats, how, feat, seed, per_page, page):
        ctrl.change(build_grid, grid_inputs, grid_outputs)
    query.submit(build_grid, grid_inputs, grid_outputs)
    grid.select(pick_from_grid, [shown, sim_mode], [sel, *detail_outputs]).then(
        build_grid, grid_inputs, grid_outputs)
    sim_gallery.select(pick_from_similar, [similar_rows, sim_mode], [sel, *detail_outputs]).then(
        build_grid, grid_inputs, grid_outputs)
    sim_mode.change(lambda i, m: details(i, m), [sel, sim_mode], detail_outputs)
    sel.change(lambda i: gr.update(value=int(i)), sel, lab_product)

    lab_inputs = [lab_product, w_vis, vis_mode, w_ing, w_nut, k, same_cat]
    lab_outputs = [lab_gallery, lab_table, lab_plot, lab_note]
    for ctrl in lab_inputs:
        ctrl.change(lab, lab_inputs, lab_outputs)

    disc_inputs = [kind, high, low, cross]
    for ctrl in disc_inputs:
        ctrl.change(discoveries, disc_inputs, [disc_table, disc_counts, pair_table])
    disc_table.select(show_pair, [pair_table], [pair_imgs, pair_md, pair_nutr])

    for ctrl in (map_feat, map_method):
        ctrl.change(landscape, [map_feat, map_method, sel], [map_plot, map_note])

    demo.load(build_grid, grid_inputs, grid_outputs)
    demo.load(lambda m: details(0, m), [sim_mode], detail_outputs)
    demo.load(lab, lab_inputs, lab_outputs)
    demo.load(discoveries, disc_inputs, [disc_table, disc_counts, pair_table])
    demo.load(landscape, [map_feat, map_method, sel], [map_plot, map_note])


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="slate", neutral_hue="stone"), css=CSS,
                allowed_paths=[str(config.ROOT / "images")])