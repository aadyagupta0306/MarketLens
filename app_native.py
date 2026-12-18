"""MarketLens — native Python app (a desktop window, no browser).

A matplotlib window on top of the same backend and saved features:
    * image grid of real packs, 30 per page
    * 5 arrangements: original, random (seeded), similar to selected, PCA grid, similarity chain
    * 4 similarity features: CLIP, colour histogram, ingredients, nutrition
    * click any pack to select it: details + its 5 most similar products appear on the right
    * category filters, search box, page buttons, new random seed

Run (venv active, from the project folder):
    python app_native.py
Headless snapshot (for the report, or on a machine without a display):
    python app_native.py --save outputs/native_app.png --arrangement pca_grid --product digestive
"""
from __future__ import annotations

import argparse
import textwrap
from functools import lru_cache

import matplotlib

import numpy as np
from PIL import Image

from src import config
from src import grids as G
from src.similarity import SimilarityEngine

ROWS, COLS = 5, 6
PER_PAGE = ROWS * COLS
ARR = ["raster", "random", "reference", "pca_grid", "nn_chain"]
ARR_LABELS = ["Original", "Random", "Similar to selected", "PCA grid", "Similarity chain"]
FEATS = ["clip", "colour", "ingredients", "nutrition"]
FEAT_LABELS = ["CLIP", "Colour histogram", "Ingredients", "Nutrition"]
SIMILAR_K = 5


class NativeApp:
    def __init__(self, engine: SimilarityEngine, arrangement: str = "raster", feature: str = "clip",
                 selected: int = 0, seed: int = config.DEFAULT_SEED):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

        self.eng, self.df = engine, engine.df
        self.how, self.feat, self.sel, self.seed = arrangement, feature, int(selected), int(seed)
        self.page, self.query = 0, ""
        self.cats = list(config.CATEGORY_RULES)
        self.shown: list[int] = []
        self.similar: list[int] = []

        self.fig = plt.figure(figsize=(17, 9.6), facecolor="#F7F6F3")
        try:
            self.fig.canvas.manager.set_window_title("MarketLens · native Python")
        except Exception:
            pass
        self.fig.text(0.015, 0.965, "MarketLens", fontsize=20, weight="bold", color="#1F1F1F")
        self.fig.text(0.015, 0.94, "Do products that look alike actually contain and deliver the same thing?",
                      fontsize=10, color="#6B6B6B")
        self.status = self.fig.text(0.215, 0.905, "", fontsize=9.5, color="#333333")

        # ---- grid of thumbnails ------------------------------------------- #
        gx0, gy0, gw, gh = 0.215, 0.04, 0.53, 0.85
        cw, ch = gw / COLS, gh / ROWS
        self.cells = []
        for r in range(ROWS):
            for c in range(COLS):
                ax = self.fig.add_axes([gx0 + c * cw + 0.004, gy0 + (ROWS - 1 - r) * ch + 0.022,
                                        cw - 0.008, ch - 0.03])
                ax.set_xticks([]); ax.set_yticks([])
                self.cells.append(ax)

        # ---- right panel: selected product + similar ------------------------ #
        self.sel_ax = self.fig.add_axes([0.765, 0.60, 0.11, 0.28]); self.sel_ax.axis("off")
        self.sel_text = self.fig.text(0.885, 0.875, "", fontsize=9, va="top", color="#1F1F1F")
        self.sim_title = self.fig.text(0.765, 0.555, "", fontsize=10, weight="bold")
        self.sim_axes, self.sim_text = [], []
        for k in range(SIMILAR_K):
            ax = self.fig.add_axes([0.765, 0.455 - k * 0.1, 0.05, 0.09]); ax.axis("off")
            self.sim_axes.append(ax)
            self.sim_text.append(self.fig.text(0.822, 0.50 - k * 0.1, "", fontsize=8, va="center"))

        # ---- controls (left column) -------------------------------------- #
        self.fig.text(0.015, 0.895, "Arrangement", fontsize=10, weight="bold")
        ax = self.fig.add_axes([0.012, 0.715, 0.18, 0.175], facecolor="#F7F6F3")
        self.arr_radio = RadioButtons(ax, ARR_LABELS, active=ARR.index(self.how))
        self.arr_radio.on_clicked(self.on_arrangement)
        self.fig.text(0.015, 0.69, "Similarity feature", fontsize=10, weight="bold")
        ax = self.fig.add_axes([0.012, 0.545, 0.18, 0.14], facecolor="#F7F6F3")
        self.feat_radio = RadioButtons(ax, FEAT_LABELS, active=FEATS.index(self.feat))
        self.feat_radio.on_clicked(self.on_feature)
        self.fig.text(0.015, 0.52, "Categories", fontsize=10, weight="bold")
        ax = self.fig.add_axes([0.012, 0.345, 0.18, 0.17], facecolor="#F7F6F3")
        self.cat_check = CheckButtons(ax, self.cats, [True] * len(self.cats))
        self.cat_check.on_clicked(self.on_category)
        ax = self.fig.add_axes([0.06, 0.29, 0.13, 0.04])
        self.search = TextBox(ax, "Search ", initial="")
        self.search.on_submit(self.on_search)
        self.buttons = []
        for x, label, fn in [(0.012, "◀ Page", self.prev_page), (0.075, "Page ▶", self.next_page),
                             (0.138, "New seed", self.new_seed)]:
            bax = self.fig.add_axes([x, 0.225, 0.055, 0.045])
            b = Button(bax, label, color="#FFFFFF", hovercolor="#E8E6E1")
            b.on_clicked(fn)
            self.buttons.append(b)
        self.fig.text(0.015, 0.19, "Click a pack to select it.\nSearch: type, then press Enter.",
                      fontsize=8.5, color="#6B6B6B", va="top")

        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.redraw()

    # ------------------------------------------------------------------ #
    @staticmethod
    @lru_cache(maxsize=4096)
    def _img(path: str) -> np.ndarray:
        with Image.open(config.ROOT / path) as im:
            return np.asarray(im.convert("RGB"))

    def rows(self) -> list[int]:
        mask = self.df["category"].isin(self.cats)
        if self.query:
            mask &= (self.df["product_name"].str.contains(self.query, case=False, na=False, regex=False)
                     | self.df["brand"].fillna("").str.contains(self.query, case=False, regex=False))
        rows = list(np.flatnonzero(mask.to_numpy()))
        if self.how == "reference" and rows and self.sel not in rows:
            rows = [self.sel] + rows
        if self.how == "nn_chain":
            rows = rows[:1500]
        return rows

    def redraw(self) -> None:
        rows = self.rows()
        order = G.arrange(self.eng, rows, self.how, seed=self.seed, reference=self.sel,
                          mode=self.feat, cols=COLS) if rows else []
        pages = max(1, int(np.ceil(len(order) / PER_PAGE)))
        self.page = min(self.page, pages - 1)
        self.shown = order[self.page * PER_PAGE:(self.page + 1) * PER_PAGE]
        for pos, ax in enumerate(self.cells):
            ax.clear(); ax.set_xticks([]); ax.set_yticks([])
            if pos >= len(self.shown):
                ax.axis("off")
                continue
            i = self.shown[pos]
            ax.axis("on")
            ax.imshow(self._img(self.df.at[i, "thumb_path"]))
            colour = config.CATEGORY_COLOURS.get(self.df.at[i, "category"], "#999999")
            for side in ax.spines.values():
                side.set_edgecolor("#111111" if i == self.sel else colour)
                side.set_linewidth(3.5 if i == self.sel else 1.6)
            ax.set_title(textwrap.shorten(str(self.df.at[i, "product_name"]), 24, placeholder="…"),
                         fontsize=7.5, pad=2)
        if order:
            coh = G.neighbour_coherence(self.eng, order, COLS, "clip")
            pur = G.category_purity(self.eng, order, COLS)
            feat_note = "" if self.how in ("raster", "random") else f" · feature: {FEAT_LABELS[FEATS.index(self.feat)]}"
            seed_note = f" · seed {self.seed}" if self.how == "random" else ""
            self.status.set_text(f"{G.ARRANGEMENTS[self.how]}{feat_note}{seed_note}   |   {len(order):,} products · "
                                 f"page {self.page + 1}/{pages} · neighbour similarity (CLIP) {coh:.3f} · "
                                 f"same-category neighbours {pur:.0%}")
        else:
            self.status.set_text("No products match these filters - tick a category or clear the search.")
        self.draw_selected()
        self.fig.canvas.draw_idle()

    def draw_selected(self) -> None:
        r = self.df.loc[self.sel]
        self.sel_ax.clear(); self.sel_ax.axis("off")
        self.sel_ax.imshow(self._img(r.thumb_path))
        nutr = (f"Energy {r.energy_kcal_100g:g} kcal\nFat {r.fat_100g:g} g · Sugar {r.sugars_100g:g} g\n"
                f"Protein {r.proteins_100g:g} g · Salt {r.salt_100g:g} g")
        grade = str(r.nutriscore_grade or "–").upper()
        self.sel_text.set_text("\n".join(textwrap.wrap(str(r.product_name), 28)[:3]) +
                               f"\n\n{r.brand or '—'}\n{r.category} · Nutri-Score {grade}\n\n{nutr}\n\n"
                               + "\n".join(textwrap.wrap("Ingredients: " + str(r.ingredients_text), 34)[:6]))
        spec = self.eng.modes[self.feat]
        top = self.eng.top_k(self.sel, self.feat, SIMILAR_K)
        self.similar = top["row"].tolist()
        self.sim_title.set_text(f"Most similar · {FEAT_LABELS[FEATS.index(self.feat)]} ({spec.score_label})")
        for k, ax in enumerate(self.sim_axes):
            ax.clear(); ax.axis("off")
            self.sim_text[k].set_text("")
            if k < len(top):
                t = top.iloc[k]
                ax.imshow(self._img(self.df.at[t.row, "thumb_path"]))
                self.sim_text[k].set_text(f"{textwrap.shorten(t.product_name, 30, placeholder='…')}\n"
                                          f"{t.category} · {t.score:.3f}")

    # ---- events -------------------------------------------------------- #
    def select(self, i: int) -> None:
        self.sel = int(i)
        if self.how == "reference":
            self.page = 0
        self.redraw()

    def on_click(self, event) -> None:
        if event.inaxes in self.cells:
            pos = self.cells.index(event.inaxes)
            if pos < len(self.shown):
                self.select(self.shown[pos])
        elif event.inaxes in self.sim_axes:
            k = self.sim_axes.index(event.inaxes)
            if k < len(self.similar):
                self.select(self.similar[k])

    def on_arrangement(self, label: str) -> None:
        self.how, self.page = ARR[ARR_LABELS.index(label)], 0
        self.redraw()

    def on_feature(self, label: str) -> None:
        self.feat = FEATS[FEAT_LABELS.index(label)]
        self.redraw()

    def on_category(self, label: str) -> None:
        self.cats = [c for c, on in zip(config.CATEGORY_RULES, self.cat_check.get_status()) if on]
        self.page = 0
        self.redraw()

    def on_search(self, text: str) -> None:
        self.query, self.page = text.strip(), 0
        self.redraw()

    def prev_page(self, _=None) -> None:
        self.page = max(0, self.page - 1)
        self.redraw()

    def next_page(self, _=None) -> None:
        self.page += 1
        self.redraw()

    def new_seed(self, _=None) -> None:
        self.seed = int(np.random.default_rng().integers(0, 10_000))
        if self.how != "random":
            self.how = "random"
            self.arr_radio.set_active(ARR.index("random"))   # triggers on_arrangement -> redraw
        else:
            self.redraw()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrangement", choices=ARR, default="raster")
    ap.add_argument("--feature", choices=FEATS, default="clip")
    ap.add_argument("--product", default="0", help="row number, barcode or part of a name to select first")
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    ap.add_argument("--save", default="", help="save a PNG snapshot instead of opening a window")
    args = ap.parse_args()

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    engine = SimilarityEngine.load()
    try:
        first = engine.find(args.product)
    except KeyError as exc:
        print(f"{exc} - starting with product 0")
        first = 0
    app = NativeApp(engine, args.arrangement, args.feature, first, args.seed)
    if args.save:
        out = config.ROOT / args.save
        out.parent.mkdir(parents=True, exist_ok=True)
        app.fig.savefig(out, dpi=110, facecolor=app.fig.get_facecolor())
        print(f"Saved {out.relative_to(config.ROOT)}")
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())