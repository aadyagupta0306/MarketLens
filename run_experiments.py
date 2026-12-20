"""MarketLens — experiments for the report (Phase 6).

One command runs every experiment on the CURRENT dataset and saved features, and writes
all tables (CSV), charts (PNG) and numbers (results.json + summary.md) into
outputs/experiments/. Nothing is typed in by hand: every number in the report comes from here.

    E1  Grid arrangements   - does a similarity layout really put similar packs side by side?
    E2  Retrieval quality   - how often are the top-K neighbours from the same category?
                              (Precision@K, a proxy: category is the only label we have)
    E3  Agreement           - do colour, CLIP, ingredients and nutrition agree on "similar"?
                              (Jaccard overlap of top-10 sets; Spearman correlation of scores)
    E4  Contradictions      - how many look-alike / hidden-alternative / recipe-mismatch pairs,
                              and how sensitive are the counts to the thresholds?
    E5  Weights             - what changes when the visual weight goes up or down?
    E6  Cost                - feature extraction time, file sizes, query speed
    +   Retrieval sheets    - one reference product, four definitions of "similar" (PNG)

Run (venv active, from the project folder):
    python run_experiments.py
Options:
    --sample 1000     queries used for the slower per-query experiments (E2 combined, E5, E6)
    --seed 42         makes the sample and the random grids reproducible
    --refs "digestive;cheese toastie"   reference products for the retrieval sheets
                                         (default: the most typical product of each category)
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import config  # noqa: E402
from src import contradictions as C  # noqa: E402
from src import features as F  # noqa: E402
from src import grids as G  # noqa: E402
from src.similarity import SimilarityEngine, percentile_ranks  # noqa: E402

OUT = config.OUTPUTS_DIR / "experiments"
COLS = 10
K_VALUES = (1, 5, 10)
MODE_ORDER = ["colour", "avg_colour", "clip", "ingredients", "ingredients_tfidf", "nutrition"]
SHORT = {"colour": "Colour hist.", "avg_colour": "Avg colour", "clip": "CLIP",
         "ingredients": "Ingredients (MiniLM)", "ingredients_tfidf": "Ingredients (TF-IDF)",
         "nutrition": "Nutrition", "combined": "Combined (equal)"}
INK, MUTED, ACCENT, GRID = "#1F1F1F", "#6B6B6B", "#3B5B7A", "#E6E4DF"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110, "savefig.bbox": "tight"})


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Fast whole-dataset helpers (blocked, so 10k+ products fit in memory)
# --------------------------------------------------------------------------- #
def sims_block(X: np.ndarray, rows: np.ndarray, metric: str) -> np.ndarray:
    """Similarity (higher = more similar) of `rows` against every product."""
    if metric == "cosine":
        return X[rows] @ X.T
    sq = (X ** 2).sum(1)
    d2 = sq[rows][:, None] + sq[None, :] - 2 * X[rows] @ X.T
    return -np.sqrt(np.clip(d2, 0, None))


def topk_all(eng: SimilarityEngine, mode: str, k: int, block: int = 1024) -> np.ndarray:
    """Top-k neighbours (excluding itself) of EVERY product under one mode: array (N, k)."""
    spec = eng.modes[mode]
    X = eng.feats[spec.key].astype(np.float32)
    n = len(X)
    out = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        S = sims_block(X, rows, spec.metric)
        S[np.arange(len(rows)), rows] = -np.inf                  # never return yourself
        part = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, 1), axis=1)
        out[rows] = np.take_along_axis(part, order, 1)
    return out


def bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=8, color=INK)


def heatmap(M: np.ndarray, labels: list[str], title: str, path: Path, vmin=0.0, vmax=1.0, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(1.1 * len(labels) + 2, 0.9 * len(labels) + 1.5))
    ax.imshow(M, cmap="Blues", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                    color="white" if v > vmin + 0.6 * (vmax - vmin) else INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# E1 grid arrangements
# --------------------------------------------------------------------------- #
def e1_grids(eng: SimilarityEngine, seed: int) -> dict:
    log("E1 grid arrangements")
    all_rows = np.arange(len(eng))
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(all_rows, size=min(100, len(eng)), replace=False))
    records = []
    for scope, rows in (("all products", all_rows), ("100-product sample", sample)):
        layouts = {("raster", "-"): G.arrange(eng, rows, "raster")}
        for s in range(5):
            layouts[("random", f"seed {seed + s}")] = G.arrange(eng, rows, "random", seed=seed + s)
        for feat in ("clip", "colour"):
            for how in ("pca_grid", "nn_chain"):
                t0 = time.perf_counter()
                layouts[(how, feat)] = G.arrange(eng, rows, how, mode=feat, cols=COLS)
                if scope == "all products":
                    log(f"   {how} on {feat}: {time.perf_counter() - t0:.1f} s")
        for (how, feat), order in layouts.items():
            records.append({"scope": scope, "arrangement": how, "layout_feature": feat,
                            "neighbour_sim_clip": G.neighbour_coherence(eng, order, COLS, "clip"),
                            "neighbour_sim_colour": G.neighbour_coherence(eng, order, COLS, "colour"),
                            "same_category_neighbours": G.category_purity(eng, order, COLS)})
        if scope == "100-product sample":                     # contact sheets for the report
            for (how, feat), order in layouts.items():
                if how == "random" and feat != f"seed {seed}":
                    continue
                name = f"e1_grid_{how}" + ("" if feat in ("-", f"seed {seed}") else f"_{feat}")
                sub = {"raster": "dataset order", "random": f"random, {feat}"}.get(how, f"layout feature: {feat}")
                G.render(eng, order, G.ARRANGEMENTS[how], f"100-product sample · {sub}",
                         cols=COLS, cell=110).save(OUT / f"{name}.png")
    df = pd.DataFrame(records)
    df.round(4).to_csv(OUT / "e1_grid_arrangements.csv", index=False)

    # summary: random = mean ± sd over 5 seeds
    summ = (df.assign(arr=np.where(df.arrangement == "random", "random",
                                   df.arrangement + np.where(df.layout_feature == "-", "", " (" + df.layout_feature + ")")))
              .groupby(["scope", "arr"], sort=False)
              [["neighbour_sim_clip", "neighbour_sim_colour", "same_category_neighbours"]]
              .agg(["mean", "std"]))
    full = summ.loc["all products"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = list(full.index)
    for ax, col, title in ((axes[0], "same_category_neighbours", "Same-category neighbours (share)"),
                           (axes[1], "neighbour_sim_clip", "Neighbour similarity (CLIP cosine)")):
        means, sds = full[(col, "mean")].to_numpy(), np.nan_to_num(full[(col, "std")].to_numpy())
        colours = [MUTED if l in ("raster", "random") else ACCENT for l in labels]
        bars = ax.bar(range(len(labels)), means, yerr=sds, color=colours, capsize=3)
        bar_labels(ax, bars)
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        if col == "neighbour_sim_clip":
            lo = float(np.nanmin(means)) - 0.05
            ax.set_ylim(max(0, lo), min(1, float(np.nanmax(means)) + 0.05))
    fig.suptitle(f"E1 · Grid arrangements, all {len(eng):,} products, {COLS} columns "
                 "(random = mean ± sd of 5 seeds)", x=0.01, y=1.04, ha="left", fontsize=12)
    fig.savefig(OUT / "fig_e1_arrangements.png")
    plt.close(fig)

    res = {}
    for arr in full.index:
        res[arr] = {"same_category_neighbours": round(float(full.loc[arr, ("same_category_neighbours", "mean")]), 4),
                    "neighbour_sim_clip": round(float(full.loc[arr, ("neighbour_sim_clip", "mean")]), 4),
                    "neighbour_sim_colour": round(float(full.loc[arr, ("neighbour_sim_colour", "mean")]), 4)}
    res["random_sd_same_category"] = round(float(full.loc["random", ("same_category_neighbours", "std")]), 4)
    return res


# --------------------------------------------------------------------------- #
# E2 retrieval quality (category agreement) + E3 agreement between modes
# --------------------------------------------------------------------------- #
def e2_e3(eng: SimilarityEngine, sample_rows: np.ndarray, kmax: int = 10) -> tuple[dict, dict, dict]:
    log("E2 retrieval quality (Precision@K by category)")
    cats = eng.df["category"].to_numpy()
    modes = [m for m in MODE_ORDER if m in eng.modes]
    tops = {}
    for m in modes:
        t0 = time.perf_counter()
        tops[m] = topk_all(eng, m, kmax)
        log(f"   top-{kmax} for all products · {m}: {time.perf_counter() - t0:.1f} s")

    # combined (equal weights, percentile ranks) on the query sample
    combo_rows = []
    for i in sample_rows:
        sc = eng.combined(int(i), {"clip": 1, "ingredients": 1, "nutrition": 1})
        sc[int(i)] = -1
        combo_rows.append(np.argsort(-np.nan_to_num(sc, nan=-1))[:kmax])
    combo = np.array(combo_rows)

    counts = pd.Series(cats).value_counts()
    baseline_each = (counts[cats].to_numpy() - 1) / (len(cats) - 1)  # chance of a same-category pick
    rows = []
    for m in modes + ["combined"]:
        T, q = (tops[m], np.arange(len(eng))) if m != "combined" else (combo, sample_rows)
        same = cats[T] == cats[q][:, None]
        rec = {"mode": m, "label": SHORT[m], "queries": len(q)}
        for k in K_VALUES:
            rec[f"P@{k}"] = float(same[:, :k].mean())
        for c in config.CATEGORY_RULES:
            sel = cats[q] == c
            if sel.any():
                rec[f"P@10 {c}"] = float(same[sel, :10].mean())
        rows.append(rec)
    rows.append({"mode": "random", "label": "Random baseline", "queries": len(eng),
                 **{f"P@{k}": float(baseline_each.mean()) for k in K_VALUES},
                 **{f"P@10 {c}": float(baseline_each[cats == c].mean()) for c in config.CATEGORY_RULES
                    if (cats == c).any()}})
    e2 = pd.DataFrame(rows)
    e2.round(4).to_csv(OUT / "e2_retrieval_precision.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    plot = e2[e2["mode"] != "random"]
    colours = [ACCENT if m in ("clip", "colour", "avg_colour") else "#5B8E7D" if "ingredients" in m
               else "#C8553D" if m == "nutrition" else INK for m in plot["mode"]]
    bars = ax.bar(plot["label"], plot["P@10"], color=colours)
    bar_labels(ax, bars)
    base = float(e2.loc[e2["mode"] == "random", "P@10"].iloc[0])
    ax.axhline(base, ls="--", color=MUTED, lw=1)
    ax.text(len(plot) - 0.5, base + 0.01, f"random baseline {base:.2f}", ha="right", va="bottom",
            fontsize=8, color=MUTED)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of top-10 in same category")
    ax.set_title("E2 · Precision@10 (same category as the query)", loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    plt.xticks(rotation=20, ha="right")
    fig.savefig(OUT / "fig_e2_precision.png")
    plt.close(fig)

    cat_cols = [c for c in e2.columns if c.startswith("P@10 ")]
    M = e2.set_index("label")[cat_cols].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.4 * len(cat_cols) + 3, 0.5 * len(e2) + 1.5))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cat_cols)), [c[5:] for c in cat_cols], rotation=20, ha="right")
    ax.set_yticks(range(len(e2)), e2["label"])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.6 else INK)
    ax.set_title("E2 · Precision@10 by category", loc="left", fontsize=11)
    fig.savefig(OUT / "fig_e2_by_category.png")
    plt.close(fig)

    log("E3 agreement between modes")
    labels = [SHORT[m] for m in modes]
    J = np.eye(len(modes))
    for a in range(len(modes)):
        for b in range(a + 1, len(modes)):
            A, B = tops[modes[a]], tops[modes[b]]
            inter = np.array([len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(A, B)])
            J[a, b] = J[b, a] = float(np.mean(inter / (2 * kmax - inter)))
    pd.DataFrame(J, index=labels, columns=labels).round(4).to_csv(OUT / "e3_jaccard_top10.csv")
    heatmap(J, labels, "E3 · Overlap of top-10 neighbour sets (mean Jaccard)", OUT / "fig_e3_jaccard.png")

    rng = np.random.default_rng(config.DEFAULT_SEED)
    n_pairs = min(50_000, len(eng) * (len(eng) - 1) // 2)
    a = rng.integers(0, len(eng), n_pairs)
    b = rng.integers(0, len(eng), n_pairs)
    keep = a != b
    a, b = a[keep], b[keep]
    vals = []
    for m in modes:
        spec = eng.modes[m]
        X = eng.feats[spec.key].astype(np.float32)
        vals.append((X[a] * X[b]).sum(1) if spec.metric == "cosine" else -np.linalg.norm(X[a] - X[b], axis=1))
    with np.errstate(all="ignore"):
        import warnings
        warnings.filterwarnings("ignore", message="An input array is constant")
        R = spearmanr(np.column_stack(vals)).statistic
    R = np.atleast_2d(R)
    pd.DataFrame(R, index=labels, columns=labels).round(4).to_csv(OUT / "e3_spearman_pairs.csv")
    heatmap(R, labels, f"E3 · Spearman correlation of pair similarities ({len(a):,} random pairs)",
            OUT / "fig_e3_spearman.png", vmin=-0.2, vmax=1.0)

    e2_res = {r["mode"]: {k: round(v, 4) for k, v in r.items() if k.startswith("P@")} for r in rows}
    e2_res["combined_queries"] = int(len(sample_rows))
    e3_res = {"jaccard_top10": {f"{SHORT[modes[x]]} vs {SHORT[modes[y]]}": round(float(J[x, y]), 4)
                                for x in range(len(modes)) for y in range(x + 1, len(modes))},
              "spearman": {f"{SHORT[modes[x]]} vs {SHORT[modes[y]]}": round(float(R[x, y]), 4)
                           for x in range(len(modes)) for y in range(x + 1, len(modes))},
              "pairs_for_spearman": int(len(a))}
    return e2_res, e3_res, tops


# --------------------------------------------------------------------------- #
# E4 contradictions
# --------------------------------------------------------------------------- #
def e4_contradictions(eng: SimilarityEngine) -> dict:
    log("E4 contradictions (counts + threshold sensitivity)")
    df = eng.df
    brand = df["brand"].fillna("").str.lower().to_numpy()
    groups = df.groupby("category").indices
    pct_cache = {}
    for cat, rows in groups.items():
        rows = np.asarray(rows)
        if len(rows) < 3:
            continue
        S = C.pair_scores(eng, rows)
        iu, ju = np.triu_indices(len(rows), k=1)
        p = {k: percentile_ranks(v[iu, ju]).astype(np.float32) for k, v in S.items()}
        sb = (brand[rows[iu]] == brand[rows[ju]]) & (brand[rows[iu]] != "")
        pct_cache[cat] = (p["visual"], p["ingredients"], p["nutrition"], sb)
        del S

    def count(high: float, low: float) -> list[dict]:
        out = []
        for cat, (V, I, N) in ((c, v[:3]) for c, v in pct_cache.items()):
            sb = pct_cache[cat][3]
            masks = {"A": (V >= high) & (np.minimum(I, N) <= low),
                     "B": (V <= low) & (I >= high) & (N >= high),
                     "C": ((I >= high) & (N <= low)) | ((N >= high) & (I <= low))}
            for t, m in masks.items():
                out.append({"high": high, "low": low, "category": cat, "type": t, "pairs": int(m.sum()),
                            "cross_brand": int((m & ~sb).sum()), "pairs_in_category": int(len(V))})
        return out

    sens = pd.DataFrame([r for h in (0.85, 0.90, 0.95) for lo in (0.20, 0.30, 0.40) for r in count(h, lo)])
    sens.to_csv(OUT / "e4_contradiction_counts.csv", index=False)
    default = sens[(sens.high == 0.90) & (sens.low == 0.30)]
    pivot = default.pivot_table(index="category", columns="type", values="pairs", aggfunc="sum")
    pivot.to_csv(OUT / "e4_counts_default.csv")
    grid = sens.groupby(["high", "low", "type"])["pairs"].sum().unstack("type")
    grid.to_csv(OUT / "e4_threshold_sensitivity.csv")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(pivot))
    for n, t in enumerate(["A", "B", "C"]):
        if t in pivot:
            bars = ax.bar(x + (n - 1) * 0.26, pivot[t].to_numpy(), width=0.26,
                          color=[ACCENT, "#5B8E7D", "#C8553D"][n], label=f"{t} · {C.TYPE_LABELS[t]}")
            bar_labels(ax, bars, "{:.0f}")
    ax.set_xticks(x, pivot.index)
    ax.set_ylabel("flagged pairs")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("E4 · Contradiction pairs per category (high ≥ 0.90, low ≤ 0.30)", loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig_e4_counts.png")
    plt.close(fig)

    examples = C.detect(eng, exclude_same_brand=True, top_per_type=10)
    if not examples.empty:
        examples.to_csv(OUT / "e4_top_examples_cross_brand.csv", index=False)
    tot = default.groupby("type")[["pairs", "cross_brand"]].sum()
    return {"pairs_compared_within_categories": int(sum(len(v[0]) for v in pct_cache.values())),
            "default_counts": {t: int(tot.loc[t, "pairs"]) for t in tot.index},
            "default_cross_brand": {t: int(tot.loc[t, "cross_brand"]) for t in tot.index},
            "sensitivity": {f"high {h:.2f}, low {lo:.2f}": {t: int(v) for t, v in r.items()}
                            for (h, lo), r in grid.iterrows()}}


# --------------------------------------------------------------------------- #
# E5 weights
# --------------------------------------------------------------------------- #
def e5_weights(eng: SimilarityEngine, sample_rows: np.ndarray, tops: dict, k: int = 10) -> dict:
    log("E5 weights experiment")
    cats = eng.df["category"].to_numpy()
    Xc = eng.feats[eng.modes["clip"].key].astype(np.float32)
    Xi = eng.feats[eng.modes["ingredients"].key].astype(np.float32)
    Xn = eng.feats[eng.modes["nutrition"].key].astype(np.float32)
    configs = [("visual only", (1, 0, 0)), ("ingredients only", (0, 1, 0)), ("nutrition only", (0, 0, 1))]
    configs += [(f"visual ×{w:g}", (w, 1, 1)) for w in (0, 0.25, 0.5, 1, 2, 4)]
    acc = {name: {"p10": [], "clip": [], "ingr": [], "nutr": [], "jac": []} for name, _ in configs}
    for i in sample_rows:
        i = int(i)
        mask = eng.candidate_mask(i)
        P = [eng.percentiles(i, m, mask) for m in ("clip", "ingredients", "nutrition")]
        clip_top = set(tops["clip"][i].tolist())
        for name, w in configs:
            score = sum(wt * p for wt, p in zip(w, P)) / sum(w)
            top = np.argsort(-np.nan_to_num(score, nan=-1))[:k]
            a = acc[name]
            a["p10"].append(float((cats[top] == cats[i]).mean()))
            a["clip"].append(float((Xc[top] @ Xc[i]).mean()))
            a["ingr"].append(float((Xi[top] @ Xi[i]).mean()))
            a["nutr"].append(float(np.linalg.norm(Xn[top] - Xn[i], axis=1).mean()))
            a["jac"].append(len(clip_top & set(top.tolist())) / len(clip_top | set(top.tolist())))
    df = pd.DataFrame([{"setting": n, "w_visual": w[0], "w_ingredients": w[1], "w_nutrition": w[2],
                        "P@10": np.mean(a["p10"]), "mean_clip_cosine": np.mean(a["clip"]),
                        "mean_ingredient_cosine": np.mean(a["ingr"]),
                        "mean_nutrition_distance": np.mean(a["nutr"]),
                        "jaccard_with_clip_only": np.mean(a["jac"])}
                       for (n, w), a in zip(configs, acc.values())])
    df.round(4).to_csv(OUT / "e5_weights.csv", index=False)

    sweep = df[df.setting.str.startswith("visual ×")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    xs = np.arange(len(sweep))
    for ax, cols, title in ((axes[0], [("P@10", "same category (P@10)", ACCENT),
                                       ("jaccard_with_clip_only", "overlap with CLIP-only top-10", "#C8553D")],
                             "What the results look like"),
                            (axes[1], [("mean_clip_cosine", "visual: CLIP cosine ↑", ACCENT),
                                       ("mean_ingredient_cosine", "ingredients: cosine ↑", "#5B8E7D")],
                             "How similar the top-10 are")):
        for col, lab, colour in cols:
            ax.plot(xs, sweep[col], marker="o", color=colour, label=lab)
        ax.set_xticks(xs, [f"{w:g}" for w in sweep.w_visual])
        ax.set_xlabel("visual weight (ingredients = nutrition = 1)")
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(color=GRID)
    fig.suptitle(f"E5 · Changing the visual weight ({len(sample_rows):,} query products)",
                 x=0.01, y=1.04, ha="left", fontsize=12)
    fig.savefig(OUT / "fig_e5_weights.png")
    plt.close(fig)
    return {r["setting"]: {k: round(float(r[k]), 4) for k in ("P@10", "mean_clip_cosine", "mean_ingredient_cosine",
                                                              "mean_nutrition_distance", "jaccard_with_clip_only")}
            for _, r in df.iterrows()} | {"queries": int(len(sample_rows))}


# --------------------------------------------------------------------------- #
# E6 cost
# --------------------------------------------------------------------------- #
def folder_size(path: Path) -> tuple[int, float]:
    files = [p for p in path.rglob("*") if p.is_file()] if path.exists() else []
    return len(files), sum(p.stat().st_size for p in files) / 1e6


def e6_cost(eng: SimilarityEngine, sample_rows: np.ndarray) -> dict:
    log("E6 cost: extraction time, sizes, query speed")
    man = F.read_manifest()
    rows = []
    for name, f in man.get("features", {}).items():
        rows.append({"feature": name, "dimensions": f["shape"][1], "extract_seconds": f.get("seconds"),
                     "ms_per_product": f.get("ms_per_item"), "file_kb": f.get("file_kb"),
                     "device": f.get("device", "cpu")})
    qs = sample_rows[:200]
    timing = {}
    for m in [m for m in MODE_ORDER if m in eng.modes]:
        t = []
        for i in qs:
            t0 = time.perf_counter()
            eng.top_k(int(i), m, 10)
            t.append((time.perf_counter() - t0) * 1000)
        timing[m] = float(np.median(t))
    t = []
    for i in qs:
        t0 = time.perf_counter()
        eng.top_k(int(i), k=10, weights={"clip": 1, "ingredients": 1, "nutrition": 1})
        t.append((time.perf_counter() - t0) * 1000)
    timing["combined"] = float(np.median(t))
    feat_df = pd.DataFrame(rows)
    feat_df["median_query_ms"] = feat_df["feature"].map(
        {eng.modes[m].key: v for m, v in timing.items() if m in eng.modes})
    feat_df.to_csv(OUT / "e6_cost.csv", index=False)
    n_img, mb_img = folder_size(config.PRODUCT_IMAGES_DIR)
    n_th, mb_th = folder_size(config.THUMBNAILS_DIR)
    n_ft, mb_ft = folder_size(config.FEATURES_DIR)
    return {"features": rows, "median_top10_query_ms": {SHORT.get(m, m): round(v, 2) for m, v in timing.items()},
            "query_timing_runs": int(len(qs)),
            "storage_mb": {"product_images": round(mb_img, 1), "product_image_files": n_img,
                           "thumbnails": round(mb_th, 1), "thumbnail_files": n_th,
                           "features": round(mb_ft, 2), "feature_files": n_ft}}


# --------------------------------------------------------------------------- #
# Retrieval sheets: one product, four definitions of "similar"
# --------------------------------------------------------------------------- #
def retrieval_sheets(eng: SimilarityEngine, refs: list[str], tops: dict) -> list[str]:
    log("Retrieval sheets")
    if refs:
        picks = []
        for q in refs:
            try:
                picks.append(eng.find(q))
            except KeyError:
                log(f"   no product matches '{q}' - skipped")
    else:                                   # the most typical (medoid) product of each category, by CLIP
        X = eng.feats[eng.modes["clip"].key]
        picks = []
        for cat, rows in eng.df.groupby("category").indices.items():
            rows = np.asarray(rows)
            centre = X[rows].mean(0)
            picks.append(int(rows[np.argmax(X[rows] @ centre)]))
    made = []
    modes = [m for m in ("colour", "clip", "ingredients", "nutrition") if m in tops]
    for i in picks:
        order, captions = [], {}
        for m in modes:
            order += [i] + tops[m][i][:COLS - 1].tolist()
        # one row per definition of "similar"; the first cell of each row is the reference
        img_rows = []
        for r, m in enumerate(modes):
            row = order[r * COLS:(r + 1) * COLS]
            im = G.render(eng, row, f"Similar to: {eng.df.at[i, 'product_name']}" if r == 0 else "",
                          (f"{eng.df.at[i, 'brand'] or '—'} · {eng.df.at[i, 'category']} · each row starts with "
                           "the reference, then its 9 nearest products") if r == 0 else "",
                          cols=COLS, cell=110, highlight=i, captions={i: f"▶ {SHORT[m]}"})
            img_rows.append(im if r == 0 else im.crop((0, 100, im.width, im.height)))
        from PIL import Image
        W = max(im.width for im in img_rows)
        H = sum(im.height for im in img_rows)
        sheet = Image.new("RGB", (W, H), "#F7F6F3")
        y = 0
        for im in img_rows:
            sheet.paste(im, (0, y))
            y += im.height
        slug = "".join(ch if ch.isalnum() else "_" for ch in str(eng.df.at[i, "product_name"]).lower())[:40].strip("_")
        path = OUT / f"retrieval_{eng.df.at[i, 'category'].lower().replace(' ', '_')}_{slug}.png"
        sheet.save(path)
        made.append(path.name)
    return made


# --------------------------------------------------------------------------- #
def write_summary(res: dict) -> None:
    L = [f"# MarketLens experiment results", "",
         f"Generated {res['generated_at_utc']} on {res['n_products']:,} products "
         f"({', '.join(f'{c}: {n}' for c, n in res['per_category'].items())}).",
         "All numbers below are copied automatically from results.json.", ""]
    e1 = res["E1_grids"]
    L += ["## E1 · Grid arrangements (all products, 10 columns)", "",
          "| arrangement | same-category neighbours | neighbour sim. (CLIP) | neighbour sim. (colour) |",
          "|---|---|---|---|"]
    L += [f"| {k} | {v['same_category_neighbours']:.3f} | {v['neighbour_sim_clip']:.3f} | {v['neighbour_sim_colour']:.3f} |"
          for k, v in e1.items() if isinstance(v, dict)]
    L += ["", f"Random = mean of 5 seeds (sd of same-category share: {e1['random_sd_same_category']:.3f}).", ""]
    e2 = res["E2_retrieval"]
    L += ["## E2 · Precision@K (share of neighbours in the query's category)", "",
          "| mode | P@1 | P@5 | P@10 |", "|---|---|---|---|"]
    L += [f"| {SHORT.get(m, 'Random baseline')} | {v['P@1']:.3f} | {v['P@5']:.3f} | {v['P@10']:.3f} |"
          for m, v in e2.items() if isinstance(v, dict)]
    L += ["", f"Combined uses {e2['combined_queries']:,} query products; the others use every product. "
          "Category is a proxy label: a 'wrong-category' neighbour can still be a sensible match.", ""]
    e3 = res["E3_agreement"]
    L += ["## E3 · Agreement between definitions of similarity", "",
          "| pair | mean Jaccard of top-10 | Spearman of pair scores |", "|---|---|---|"]
    L += [f"| {p} | {e3['jaccard_top10'][p]:.3f} | {e3['spearman'][p]:.3f} |" for p in e3["jaccard_top10"]]
    L += ["", f"Spearman over {e3['pairs_for_spearman']:,} random product pairs.", ""]
    e4 = res["E4_contradictions"]
    L += ["## E4 · Contradictions (within-category pairs)", "",
          f"Pairs compared: {e4['pairs_compared_within_categories']:,}. Default thresholds high ≥ 0.90, low ≤ 0.30.", ""]
    for t, n in e4["default_counts"].items():
        L.append(f"- Type {t} ({C.TYPE_LABELS[t]}): {n:,} pairs, of which {e4['default_cross_brand'][t]:,} cross-brand")
    L += ["", "Threshold sensitivity (pairs flagged, all categories):", "", "| thresholds | A | B | C |", "|---|---|---|---|"]
    L += [f"| {k} | {v.get('A', 0):,} | {v.get('B', 0):,} | {v.get('C', 0):,} |" for k, v in e4["sensitivity"].items()]
    e5 = res["E5_weights"]
    L += ["", f"## E5 · Weights ({e5['queries']:,} query products, top-10)", "",
          "| setting | P@10 | CLIP cos. | ingredient cos. | nutrition dist. | overlap with CLIP-only |",
          "|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['P@10']:.3f} | {v['mean_clip_cosine']:.3f} | {v['mean_ingredient_cosine']:.3f} | "
          f"{v['mean_nutrition_distance']:.3f} | {v['jaccard_with_clip_only']:.3f} |"
          for k, v in e5.items() if isinstance(v, dict)]
    e6 = res["E6_cost"]
    L += ["", "## E6 · Cost", "", "| feature | dims | extraction (s) | ms / product | file (KB) | device |",
          "|---|---|---|---|---|---|"]
    L += [f"| {f['feature']} | {f['dimensions']} | {f['extract_seconds']} | {f['ms_per_product']} | {f['file_kb']} | {f['device']} |"
          for f in e6["features"]]
    L += ["", "Median time for one top-10 query (ms, " f"{e6['query_timing_runs']} runs): "
          + ", ".join(f"{k} {v}" for k, v in e6["median_top10_query_ms"].items()),
          "", f"Storage (MB): {e6['storage_mb']}", "",
          "## Retrieval sheets", ""] + [f"- {s}" for s in res["retrieval_sheets"]]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    ap.add_argument("--refs", default="", help='e.g. "digestive;cheese toastie" (semicolon-separated)')
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    eng = SimilarityEngine.load()
    log(f"Loaded {len(eng):,} products with features: {', '.join(eng.modes)}")
    for need in ("clip", "colour", "ingredients", "nutrition"):
        if need not in eng.modes:
            raise SystemExit(f"Feature for '{need}' is missing - run extract_features.py first.")
    rng = np.random.default_rng(args.seed)
    sample_rows = np.sort(rng.choice(len(eng), size=min(args.sample, len(eng)), replace=False))

    res = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "n_products": len(eng), "seed": args.seed, "query_sample": int(len(sample_rows)),
           "per_category": {k: int(v) for k, v in eng.df["category"].value_counts().items()}}
    res["E1_grids"] = e1_grids(eng, args.seed)
    res["E2_retrieval"], res["E3_agreement"], tops = e2_e3(eng, sample_rows)
    res["E4_contradictions"] = e4_contradictions(eng)
    res["E5_weights"] = e5_weights(eng, sample_rows, tops)
    res["E6_cost"] = e6_cost(eng, sample_rows)
    res["retrieval_sheets"] = retrieval_sheets(eng, [r for r in args.refs.split(";") if r.strip()], tops)
    res["runtime_seconds"] = round(time.perf_counter() - t_all, 1)

    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    write_summary(res)
    log(f"Done in {res['runtime_seconds']} s. Everything is in {OUT.relative_to(config.ROOT)}")
    print("\nKey numbers")
    print(f"  same-category neighbours: raster {res['E1_grids']['raster']['same_category_neighbours']:.3f} · "
          f"random {res['E1_grids']['random']['same_category_neighbours']:.3f} · "
          f"PCA grid (CLIP) {res['E1_grids']['pca_grid (clip)']['same_category_neighbours']:.3f} · "
          f"chain (CLIP) {res['E1_grids']['nn_chain (clip)']['same_category_neighbours']:.3f}")
    print("  P@10: " + " · ".join(f"{SHORT.get(m, 'random')} {v['P@10']:.3f}"
                                  for m, v in res["E2_retrieval"].items() if isinstance(v, dict)))
    print(f"  contradiction pairs (default): {res['E4_contradictions']['default_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())