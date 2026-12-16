"""MarketLens — Streamlit app (the main polished demo).

Pages
    Product Explorer   grid of real packs in 5 arrangements, filters, product inspector
    Similarity Lab     weighted multimodal search + side-by-side comparison of representations
    Discovery Engine   the Similarity Contradiction Detector
    Market Landscape   PCA / t-SNE / UMAP maps of each feature space (click a dot to select)
    About & Method     dataset, methods, timings, limitations, AI disclosure

Run (venv active, from the project folder):
    streamlit run app_streamlit.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config
from src import contradictions as C
from src import features as F
from src import grids as G
from src import landscape as L
from src.similarity import MODES, SimilarityEngine, jaccard

st.set_page_config(page_title="MarketLens", page_icon="🔎", layout="wide")

INK, MUTED, LINE = "#1F1F1F", "#6B6B6B", "#E2E0DA"
st.markdown(f"""
<style>
  .block-container {{padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px;}}
  h1, h2, h3 {{letter-spacing: -0.01em; color: {INK};}}
  .ml-eyebrow {{font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: {MUTED};}}
  .ml-name {{font-weight: 600; font-size: .86rem; line-height: 1.2; min-height: 2.1em; color: {INK};}}
  .ml-meta {{font-size: .74rem; color: {MUTED};}}
  .ml-chip {{display:inline-block; padding: 1px 8px; border-radius: 10px; font-size: .72rem;
             color: white; margin-right: 4px;}}
  .ml-score {{font-variant-numeric: tabular-nums; font-size: .78rem; color: {INK};}}
  .ml-note {{font-size: .8rem; color: {MUTED};}}
  div[data-testid="stMetricValue"] {{font-size: 1.5rem;}}
</style>
""", unsafe_allow_html=True)

NUTRI_COLOURS = {"a": "#038141", "b": "#85BB2F", "c": "#FECB02", "d": "#EE8100", "e": "#E63E11"}
COMPARE_MODES = ["clip", "colour", "ingredients", "nutrition"]


# --------------------------------------------------------------------------- #
# Data (loaded once, shared by every page)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading products and saved features…")
def load_engine() -> SimilarityEngine:
    return SimilarityEngine.load()


@st.cache_data(show_spinner="Running the contradiction detector…")
def run_detector(_eng: SimilarityEngine, n: int, high: float, low: float, same_brand: bool,
                 per_product: int) -> pd.DataFrame:
    return C.detect(_eng, {"high": high, "low": low}, top_per_type=200,
                    exclude_same_brand=same_brand, max_per_product=per_product)


@st.cache_data(show_spinner="Projecting to 2-D…")
def run_projection(_eng: SimilarityEngine, n: int, feature: str, method: str):
    return L.project(_eng.feats[_eng.modes[feature].key], method)


try:
    eng = load_engine()
except Exception as exc:  # missing data/features -> friendly empty state
    st.title("MarketLens")
    st.error(f"Could not load the dataset or features: {exc}")
    st.markdown("Run these first, from the project folder:\n\n"
                "```\npython prepare_dataset.py --n 500\npython extract_features.py\n```")
    st.stop()

df = eng.df
N = len(eng)
if "sel" not in st.session_state:
    st.session_state.sel = 0


def select(i: int) -> None:
    st.session_state.sel = int(i)


def label(i: int) -> str:
    r = df.loc[i]
    return f"{r.product_name}  ·  {r.brand or 'unknown brand'}  ·  {r.category}"


def chip(cat: str) -> str:
    return f'<span class="ml-chip" style="background:{config.CATEGORY_COLOURS.get(cat, "#999")}">{cat}</span>'


def thumb(i: int) -> str:
    return str(config.ROOT / df.at[i, "thumb_path"])


def card(i: int, key: str, extra: str = "", button: bool = True) -> None:
    """One product card: image, name, brand, category, optional score line, select button."""
    with st.container(border=True):
        st.image(thumb(i), width="stretch")
        name = str(df.at[i, "product_name"])
        name = name if len(name) <= 46 else name[:44] + "…"
        mark = "● " if i == st.session_state.sel else ""
        st.markdown(f'<div class="ml-name">{mark}{name}</div>'
                    f'<div class="ml-meta">{df.at[i, "brand"] or "—"}</div>{chip(df.at[i, "category"])}'
                    + (f'<div class="ml-score">{extra}</div>' if extra else ""), unsafe_allow_html=True)
        if button:
            st.button("Inspect", key=key, on_click=select, args=(i,), width="stretch")


def card_grid(rows: list[int], cols: int, key: str, extras: dict[int, str] | None = None,
              button: bool = True) -> None:
    for start in range(0, len(rows), cols):
        columns = st.columns(cols)
        for col, i in zip(columns, rows[start:start + cols]):
            with col:
                card(i, f"{key}_{i}", (extras or {}).get(i, ""), button)


def nutrition_table(rows: list[int]) -> pd.DataFrame:
    out = {}
    for n, i in enumerate(rows):
        name = str(df.at[i, "product_name"])[:28] + (" " * n)      # keep columns unique
        out[name] = {f"{lab} ({unit}/100 g)": ("—" if pd.isna(df.at[i, col]) else f"{df.at[i, col]:g}")
                     for col, (lab, unit) in C.NUTRIENT_LABELS.items()}
    return pd.DataFrame(out)


def product_panel(i: int, k: int, mode: str) -> None:
    r = df.loc[i]
    st.markdown('<div class="ml-eyebrow">Selected product</div>', unsafe_allow_html=True)
    st.subheader(r.product_name)
    st.image(str(config.ROOT / r.image_path), width=240)
    grade = str(r.nutriscore_grade or "").lower()
    ns = (f'<span class="ml-chip" style="background:{NUTRI_COLOURS[grade]}">Nutri-Score {grade.upper()}</span>'
          if grade in NUTRI_COLOURS else '<span class="ml-meta">Nutri-Score: not available</span>')
    st.markdown(f'<div class="ml-meta">{r.brand or "—"} · barcode {r.code}</div>{chip(r.category)} {ns}',
                unsafe_allow_html=True)
    st.dataframe(nutrition_table([i]), width="stretch")
    with st.expander("Ingredients"):
        st.write(r.ingredients_text)
    st.markdown(f"[Open on Open Food Facts ↗]({r.source_url})")
    spec = eng.modes[mode]
    st.markdown(f"**Most similar · {spec.label}**")
    top = eng.top_k(i, mode, k)
    for t in top.itertuples():
        c1, c2 = st.columns([1, 3])
        c1.image(thumb(t.row), width="stretch")
        c2.markdown(f'<div class="ml-name">{t.product_name}</div>'
                    f'<div class="ml-meta">{t.brand or "—"} · {t.category}</div>'
                    f'<div class="ml-score">{spec.score_label}: {t.score:.3f} · '
                    f'percentile {t.percentile:.2f}</div>', unsafe_allow_html=True)
        c2.button("Inspect", key=f"panel_{i}_{t.row}", on_click=select, args=(t.row,))
    st.caption("Scores are similarity ranks within this dataset, not probabilities.")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## MarketLens")
    st.caption("Multimodal product intelligence: do products that look alike "
               "actually contain and deliver the same thing?")
    page = st.radio("Page", ["Product Explorer", "Similarity Lab", "Discovery Engine",
                             "Market Landscape", "About & Method"], label_visibility="collapsed")
    st.divider()
    st.selectbox("Selected product", range(N), format_func=label, key="sel")
    st.image(thumb(st.session_state.sel), width=140)
    st.divider()
    counts = df["category"].value_counts()
    st.markdown(f"**{N:,} products** · {df['brand'].replace('', np.nan).nunique():,} brands")
    st.markdown("".join(f"{chip(c)} {counts.get(c, 0)}<br>" for c in config.CATEGORY_RULES),
                unsafe_allow_html=True)
    st.caption("Data: Open Food Facts (ODbL / CC BY-SA)")

sel = st.session_state.sel


# --------------------------------------------------------------------------- #
# Page 1: Product Explorer
# --------------------------------------------------------------------------- #
if page == "Product Explorer":
    st.markdown('<div class="ml-eyebrow">Product Explorer</div>', unsafe_allow_html=True)
    st.title("Browse the shelf, then rearrange it")

    f1, f2, f3 = st.columns([2, 2, 1.2])
    cats = f1.multiselect("Categories", list(config.CATEGORY_RULES), default=list(config.CATEGORY_RULES))
    query = f2.text_input("Search name or brand", placeholder="e.g. digestive, Walkers")
    per_page = f3.selectbox("Products per page", [24, 48, 96], index=1)
    a1, a2, a3 = st.columns([3, 1.6, 1])
    how = a1.segmented_control("Arrangement", list(G.ARRANGEMENTS), default="raster",
                               format_func=lambda h: {"raster": "Original", "random": "Random",
                                                      "reference": "Similar to selected",
                                                      "pca_grid": "PCA grid", "nn_chain": "Similarity chain"}[h])
    how = how or "raster"
    feat = a2.selectbox("Similarity feature", COMPARE_MODES, format_func=lambda m: eng.modes[m].label,
                        disabled=how in ("raster", "random"))
    seed = a3.number_input("Random seed", 0, 9999, config.DEFAULT_SEED, disabled=how != "random")
    st.caption(f"**{G.ARRANGEMENTS[how]}.** " + {
        "raster": "The dataset's fixed order: category, then barcode.",
        "random": "A reproducible shuffle - change the seed for another one.",
        "reference": "The selected product first, then every other product by similarity to it.",
        "pca_grid": "Features squeezed to 2-D with PCA: rows follow the 1st axis, items in a row the 2nd, "
                    "so neighbouring cells hold similar products.",
        "nn_chain": "Start at the most central product, then always step to the most similar unvisited one.",
    }[how])

    mask = df["category"].isin(cats)
    if query.strip():
        q = query.strip()
        mask &= (df["product_name"].str.contains(q, case=False, na=False, regex=False)
                 | df["brand"].fillna("").str.contains(q, case=False, regex=False))
    rows = list(np.flatnonzero(mask.to_numpy()))
    grid_col, panel_col = st.columns([3.1, 1.25], gap="large")

    with grid_col:
        if not rows:
            st.info("No products match these filters. Clear the search or add categories.")
        else:
            note = ""
            if how == "reference" and sel not in rows:
                rows = [sel] + rows
                note = "The selected product is outside your filters; it is shown first as the reference."
            if how == "nn_chain" and len(rows) > 1500:
                rows = rows[:1500]
                note = "Similarity chain is limited to the first 1,500 filtered products to stay fast."
            order = G.arrange(eng, rows, how, seed=int(seed), reference=sel, mode=feat, cols=6)
            pages = max(1, int(np.ceil(len(order) / per_page)))
            p1, p2, p3 = st.columns([1, 1, 2])
            pg = p1.number_input("Page", 1, pages, 1)
            coh = G.neighbour_coherence(eng, order[:per_page * pages], 6, "clip")
            pur = G.category_purity(eng, order, 6)
            p2.metric("Neighbour similarity (CLIP)", f"{coh:.3f}")
            p3.metric("Same-category neighbours", f"{pur:.0%}")
            if note:
                st.caption(note)
            st.caption(f"{len(order):,} products · page {pg} of {pages}")
            card_grid(order[(pg - 1) * per_page: pg * per_page], 6, f"grid_{how}")

    with panel_col:
        mode = st.selectbox("Find similar by", COMPARE_MODES, format_func=lambda m: eng.modes[m].label,
                            key="panel_mode")
        product_panel(sel, 5, mode)


# --------------------------------------------------------------------------- #
# Page 2: Similarity Lab
# --------------------------------------------------------------------------- #
elif page == "Similarity Lab":
    st.markdown('<div class="ml-eyebrow">Similarity Lab</div>', unsafe_allow_html=True)
    st.title("What does “similar” mean?")
    st.markdown(f"Reference: **{label(sel)}** · change it in the sidebar.")

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1])
    w_vis = c1.slider("Visual weight", 0.0, 1.0, 1.0, 0.05)
    vis_mode = c2.selectbox("Visual feature", ["clip", "colour"], format_func=lambda m: eng.modes[m].label)
    w_ing = c3.slider("Ingredients weight", 0.0, 1.0, 1.0, 0.05)
    w_nut = c4.slider("Nutrition weight", 0.0, 1.0, 1.0, 0.05)
    k = c5.slider("Results (k)", 3, 20, 8)
    same_cat = st.toggle("Only search within the same category", value=False)
    weights = {vis_mode: w_vis, "ingredients": w_ing, "nutrition": w_nut}
    total = sum(weights.values())

    if total == 0:
        st.warning("All weights are zero. Raise at least one slider to rank products.")
    else:
        st.caption("Each representation's score is turned into a percentile rank (1.0 = most similar), "
                   "then combined as a weighted mean: "
                   + " + ".join(f"{v / total:.2f}×{m}" for m, v in weights.items() if v > 0) + ".")
        top = eng.top_k(sel, k=k, weights=weights, same_category=same_cat)
        mask = eng.candidate_mask(sel, same_cat)
        pct = {m: eng.percentiles(sel, m, mask) for m in (vis_mode, "ingredients", "nutrition")}
        extras = {r: (f"<b>combined {s:.3f}</b><br>looks {pct[vis_mode][r]:.2f}<br>"
                      f"ingredients {pct['ingredients'][r]:.2f}<br>nutrition {pct['nutrition'][r]:.2f}")
                  for r, s in zip(top["row"], top["score"])}
        st.caption("Under each card: the combined score and each representation's percentile.")
        card_grid(top["row"].tolist(), min(k, 6), "lab", extras)

        st.subheader("How the ranking moves when you change the weights")
        only_vis = eng.top_k(sel, vis_mode, N, same_category=same_cat)
        rank_vis = {r: i + 1 for i, r in enumerate(only_vis["row"])}
        table = pd.DataFrame({
            "product": top["product_name"], "category": top["category"],
            "combined rank": top["rank"], f"rank by {vis_mode} only": [rank_vis.get(r) for r in top["row"]],
            "visual pct": [pct[vis_mode][r] for r in top["row"]],
            "ingredients pct": [pct["ingredients"][r] for r in top["row"]],
            "nutrition pct": [pct["nutrition"][r] for r in top["row"]],
        })
        st.dataframe(table.round(3), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Same product, four definitions of similarity")
    kk = st.slider("Neighbours per representation", 3, 10, 5, key="kk")
    sets = eng.neighbour_sets(sel, kk, COMPARE_MODES, same_category=same_cat)
    cols = st.columns(len(COMPARE_MODES))
    for col, m in zip(cols, COMPARE_MODES):
        with col:
            st.markdown(f"**{eng.modes[m].label}**")
            same = np.mean([df.at[r, "category"] == df.at[sel, "category"] for r in sets[m]])
            st.caption(f"{same:.0%} same category as the reference")
            for r in sets[m]:
                a, b = st.columns([1, 2])
                a.image(thumb(r), width="stretch")
                b.markdown(f'<div class="ml-meta">{df.at[r, "product_name"][:40]}</div>{chip(df.at[r, "category"])}',
                           unsafe_allow_html=True)
    J = np.array([[jaccard(sets[a], sets[b]) for b in COMPARE_MODES] for a in COMPARE_MODES])
    fig = px.imshow(J, x=COMPARE_MODES, y=COMPARE_MODES, text_auto=".2f", zmin=0, zmax=1,
                    color_continuous_scale="Greys", aspect="auto",
                    title=f"Overlap of top-{kk} neighbour sets (Jaccard: 1 = identical, 0 = none shared)")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10), template="simple_white")
    st.plotly_chart(fig)


# --------------------------------------------------------------------------- #
# Page 3: Discovery Engine
# --------------------------------------------------------------------------- #
elif page == "Discovery Engine":
    st.markdown('<div class="ml-eyebrow">Discovery Engine</div>', unsafe_allow_html=True)
    st.title("Where looks, recipes and nutrition disagree")
    st.markdown("For every pair of products **in the same category**, MarketLens ranks how similar they "
                "look (CLIP), how similar their ingredient lists are, and how similar their nutrition is, "
                "as percentiles among all pairs in that category. Pairs where these disagree are flagged.")

    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.2])
    high = c1.slider("'High' means top … percentile", 0.80, 0.99, 0.90, 0.01)
    low = c2.slider("'Low' means below …", 0.05, 0.50, 0.30, 0.05)
    per_product = c3.slider("Max pairs per product", 1, 5, 3)
    cross_only = c4.toggle("Different brands only", value=True)
    found = run_detector(eng, N, high, low, cross_only, per_product)

    if found.empty:
        st.info("No pairs pass these thresholds. Lower 'high' or raise 'low'.")
    else:
        m1, m2, m3 = st.columns(3)
        for col, (t, lab) in zip((m1, m2, m3), C.TYPE_LABELS.items()):
            col.metric(f"{t} · {lab}", int((found["type"] == t).sum()))
        t1, t2, t3 = st.columns([2.8, 1.8, 0.8])
        kind = t1.segmented_control("Show", list(C.TYPE_LABELS), default="A",
                                    format_func=lambda t: f"{t} · {C.TYPE_LABELS[t]}") or "A"
        cats = t2.multiselect("Categories", list(config.CATEGORY_RULES), default=list(config.CATEGORY_RULES),
                              key="disc_cats")
        show_n = t3.number_input("Pairs to show", 1, 50, 8)
        st.caption({
            "A": "Packs look alike (high visual percentile) but the ingredient list or the nutrition is "
                 "unusually different. Score = visual − min(ingredients, nutrition).",
            "B": "Packs look different but ingredients and nutrition are both very close - possible "
                 "alternatives a shopper would not spot by eye. Score = mean(ingredients, nutrition) − visual.",
            "C": "Ingredient lists and nutrition point in opposite directions. Score = |ingredients − nutrition|.",
        }[kind])
        part = found[(found["type"] == kind) & found["category"].isin(cats)].head(int(show_n))
        if part.empty:
            st.info("No pairs of this type in the selected categories.")
        for r in part.itertuples():
            with st.container(border=True):
                a, mid, b = st.columns([1, 1.5, 1])
                for col, row in ((a, r.row_a), (b, r.row_b)):
                    with col:
                        st.image(thumb(row), width=200)
                        st.markdown(f'<div class="ml-name">{df.at[row, "product_name"]}</div>'
                                    f'<div class="ml-meta">{df.at[row, "brand"] or "—"}</div>'
                                    f'{chip(df.at[row, "category"])}', unsafe_allow_html=True)
                        st.button("Inspect", key=f"disc_{r.Index}_{row}", on_click=select, args=(row,))
                with mid:
                    st.markdown(f"**{r.type_label}** · disagreement **{r.disagreement:.2f}**"
                                + (" · same brand" if r.same_brand else ""))
                    bars = go.Figure(go.Bar(
                        x=[r.visual_pct, r.ingredient_pct, r.nutrition_pct],
                        y=["Looks (CLIP)", "Ingredients", "Nutrition"], orientation="h",
                        marker_color=["#3B5B7A", "#5B8E7D", "#C8553D"],
                        text=[f"{v:.2f}" for v in (r.visual_pct, r.ingredient_pct, r.nutrition_pct)],
                        textposition="outside"))
                    bars.update_layout(height=170, margin=dict(l=0, r=30, t=10, b=10), template="simple_white",
                                       xaxis=dict(range=[0, 1.15], title="similarity percentile in category"))
                    st.plotly_chart(bars, key=f"bars_{r.Index}")
                    st.markdown(f'<div class="ml-note">{r.explanation}</div>', unsafe_allow_html=True)
                    with st.expander("Nutrition side by side and ingredients"):
                        st.dataframe(nutrition_table([r.row_a, r.row_b]), width="stretch")
                        st.markdown(f"**A:** {df.at[r.row_a, 'ingredients_text']}")
                        st.markdown(f"**B:** {df.at[r.row_b, 'ingredients_text']}")
        st.download_button("Download all flagged pairs (CSV)", found.to_csv(index=False).encode("utf-8"),
                           "marketlens_contradictions.csv", "text/csv")
        st.caption("These are hypotheses for a person to check, based on the available attributes only. "
                   "They are not verified commercial equivalents or competitors.")


# --------------------------------------------------------------------------- #
# Page 4: Market Landscape
# --------------------------------------------------------------------------- #
elif page == "Market Landscape":
    st.markdown('<div class="ml-eyebrow">Market Landscape</div>', unsafe_allow_html=True)
    st.title("The whole collection on one map")
    methods = L.METHODS if L.umap_available() else ["PCA", "t-SNE"]
    c1, c2, c3 = st.columns(3)
    feat = c1.selectbox("Feature space", COMPARE_MODES, format_func=lambda m: eng.modes[m].label)
    method = c2.segmented_control("Projection", methods, default="PCA") or "PCA"
    colour_by = c3.selectbox("Colour by", ["category", "Nutri-Score", "top brands"])
    rows, xy, info = run_projection(eng, N, feat, method)

    plot = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "row": rows,
                         "product": df.loc[rows, "product_name"].to_numpy(),
                         "brand": df.loc[rows, "brand"].fillna("").to_numpy(),
                         "category": df.loc[rows, "category"].to_numpy(),
                         "Nutri-Score": df.loc[rows, "nutriscore_grade"].fillna("unknown").str.upper().to_numpy()})
    top_brands = plot["brand"].replace("", np.nan).value_counts().head(8).index
    plot["top brands"] = np.where(plot["brand"].isin(top_brands), plot["brand"], "other")
    cmap = {"category": config.CATEGORY_COLOURS,
            "Nutri-Score": {g.upper(): c for g, c in NUTRI_COLOURS.items()} | {"UNKNOWN": "#BBBBBB"},
            "top brands": None}[colour_by]
    fig = px.scatter(plot, x="x", y="y", color=colour_by, color_discrete_map=cmap,
                     hover_data={"product": True, "brand": True, "category": True, "x": False, "y": False,
                                 "row": False}, custom_data=["row"], template="simple_white", height=620)
    fig.update_traces(marker=dict(size=7, opacity=0.8, line=dict(width=0)))
    if sel in set(rows):
        p = plot[plot["row"] == sel].iloc[0]
        fig.add_trace(go.Scatter(x=[p.x], y=[p.y], mode="markers", name="selected",
                                 marker=dict(symbol="star", size=20, color="black", line=dict(color="white", width=1))))
    fig.update_layout(xaxis_title=f"{method} 1", yaxis_title=f"{method} 2", legend_title=colour_by,
                      margin=dict(l=10, r=10, t=30, b=10))
    def on_pick() -> None:
        """Clicking a dot selects that product (runs before the page redraws)."""
        try:
            points = st.session_state["landscape"]["selection"]["points"]
            cd = points[0].get("customdata") if points else None
            if cd:
                select(int(cd[0]))
        except (KeyError, IndexError, TypeError, ValueError):
            pass

    st.plotly_chart(fig, on_select=on_pick, selection_mode="points", key="landscape")
    notes = [f"{info['n_points']:,} products"]
    if info.get("sampled"):
        notes.append(f"a fixed random sample of {info['n_points']:,} (method is slow on more)")
    if "explained_variance" in info:
        ev = info["explained_variance"]
        notes.append(f"PC1 + PC2 explain {sum(ev):.1%} of the variance")
    st.caption(" · ".join(notes) + ". Click a dot to select that product. This is an exploratory map: "
               "2-D distances and gaps are distorted, so clusters here are hypotheses, not proven market "
               "segments, and empty areas are not evidence of market opportunities.")


# --------------------------------------------------------------------------- #
# Page 5: About & Method
# --------------------------------------------------------------------------- #
else:
    st.markdown('<div class="ml-eyebrow">About & Method</div>', unsafe_allow_html=True)
    st.title("How MarketLens works")
    st.markdown("""
**Question.** To what extent does visual similarity between consumer products correspond to similarity
in their ingredients and nutritional composition?

**Representations** (all precomputed once with `extract_features.py`):

| Representation | What it captures | Similarity |
|---|---|---|
| Average colour (3-d) | overall pack colour | Euclidean distance |
| Colour histogram (512-d, 8×8×8 RGB) | colour distribution, no shapes or text | cosine |
| CLIP ViT-B/32 image embedding (512-d) | learned visual + semantic content of the pack | cosine |
| Ingredient text embedding (MiniLM, 384-d) + TF-IDF baseline | wording of the ingredient list | cosine |
| Nutrition (8 nutrients per 100 g, z-scored) | composition | Euclidean distance |

**Combining.** Scores on different scales are converted to percentile ranks before a weighted mean.
**Contradictions.** Pairwise percentiles within a category; rules flag lookalikes with different
contents (A), different-looking products with matching contents (B), and recipe/nutrition mismatches (C).
""")
    info_path = config.DATASET_INFO_FILE
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        with st.expander("Dataset, licences and inclusion rules"):
            st.write(f"**Source:** {info.get('source_file')} (extracted {info.get('source_extracted_at_utc')})")
            st.write(f"**Products:** {info.get('n_products')} · country filter {info.get('country_filter')} · "
                     f"seed {info.get('seed')}")
            st.write("**Licences:**", info.get("licences"))
            st.write("**Attribution:**", info.get("attribution"))
            st.markdown("\n".join(f"- {r}" for r in info.get("inclusion_rules", [])))
    manifest = F.read_manifest()
    if manifest.get("features"):
        st.subheader("Feature extraction cost")
        st.dataframe(pd.DataFrame([{"feature": k, "shape": str(v.get("shape")), "seconds": v.get("seconds"),
                                    "ms per product": v.get("ms_per_item"), "file KB": v.get("file_kb")}
                                   for k, v in manifest["features"].items()]), hide_index=True)
    st.markdown("""
**Limitations.** UK products in five categories from a crowd-sourced database; labels and photos can be
wrong (some are caught by the cleaning rules). CLIP and the text model are general-purpose and were not
trained on food packaging. Similarity is not commercial substitution: price, availability and taste are
not in the data. Category labels are a rough proxy for relevance, not ground truth.

**AI assistance.** Code was developed with help from Claude (Anthropic); every script was run, checked
and tested locally (see `tests/test_core.py` and `AI_USAGE.md`).
""")