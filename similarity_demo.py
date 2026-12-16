"""Phase 3 check: run the shared backend end to end from the terminal.

    1. top-k similar products for one reference product, under every mode
    2. how much the modes agree (Jaccard overlap of their top-k sets)
    3. the grid arrangements, saved as PNGs, with two smoothness scores
    4. the Similarity Contradiction Detector, saved as CSV

Usage (venv active):
    python similarity_demo.py                         # reference = product #0
    python similarity_demo.py --product "digestive"   # name search, barcode or row number
    python similarity_demo.py --k 10 --grid-items 100 --cols 10
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from src import config
from src import contradictions as C
from src import grids as G
from src.similarity import SimilarityEngine, jaccard


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", default="0", help="row number, product_id, barcode or part of a name")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--grid-items", type=int, default=100)
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = ap.parse_args()

    t0 = time.perf_counter()
    eng = SimilarityEngine.load()
    print(f"Loaded {len(eng):,} products, modes: {', '.join(eng.modes)}  "
          f"({time.perf_counter() - t0:.2f}s)")
    try:
        i = eng.find(args.product)
    except KeyError as exc:
        print(f"ERROR: {exc}")
        return 1
    ref = eng.df.loc[i]
    print(f"\nReference #{i}: {ref.product_name}  |  {ref.brand}  |  {ref.category}")

    # ---- 1. top-k per mode -------------------------------------------- #
    sets = {}
    for mode, spec in eng.modes.items():
        t = time.perf_counter()
        top = eng.top_k(i, mode, args.k)
        ms = 1000 * (time.perf_counter() - t)
        sets[mode] = top["row"].tolist()
        same = (top["category"] == ref.category).mean()
        print(f"\n  {spec.label}  [{spec.score_label}]  · {ms:.1f} ms · same category: {same:.0%}")
        for r in top.itertuples():
            print(f"    {r.rank}. {r.product_name[:40]:40s} {r.category:18s} {r.score:>8.4f}")

    w = {"clip": 1, "ingredients": 1, "nutrition": 1}
    top = eng.top_k(i, k=args.k, weights=w)
    print(f"\n  Combined (equal weights visual/ingredients/nutrition)  [mean percentile]")
    for r in top.itertuples():
        print(f"    {r.rank}. {r.product_name[:40]:40s} {r.category:18s} {r.score:>8.4f}")

    # ---- 2. agreement between modes ----------------------------------- #
    names = list(sets)
    print(f"\n=== Agreement between modes: Jaccard overlap of top-{args.k} sets ===")
    print(" " * 18 + "".join(f"{m[:10]:>11s}" for m in names))
    for a in names:
        print(f"  {a:16s}" + "".join(f"{jaccard(sets[a], sets[b]):>11.2f}" for b in names))

    # ---- 3. grids ------------------------------------------------------ #
    n = min(args.grid_items, len(eng))
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(len(eng), size=n, replace=False))
    if i not in rows:
        rows[0] = i
    out_dir = config.GRIDS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Grid arrangements ({n} products, {args.cols} columns) ===")
    print(f"  {'arrangement':12s} {'CLIP neighbour sim':>19s} {'same-category neighbours':>25s}")
    stats = []
    for how in G.ARRANGEMENTS:
        order = G.arrange(eng, rows, how, seed=args.seed, reference=i, mode="clip", cols=args.cols)
        coh = G.neighbour_coherence(eng, order, args.cols, "clip")
        pur = G.category_purity(eng, order, args.cols)
        stats.append({"arrangement": how, "clip_neighbour_similarity": round(coh, 4),
                      "same_category_neighbours": round(pur, 4), "n_items": n})
        print(f"  {how:12s} {coh:>19.3f} {pur:>25.1%}")
        img = G.render(eng, order, f"MarketLens — {G.ARRANGEMENTS[how]}",
                       f"{n} products · CLIP features · seed {args.seed}", args.cols,
                       highlight=i if how == "reference" else None)
        img.save(out_dir / f"grid_{how}.png")
    pd.DataFrame(stats).to_csv(config.OUTPUTS_DIR / "grid_arrangement_stats.csv", index=False)
    print(f"  saved outputs/grids/grid_<arrangement>.png and outputs/grid_arrangement_stats.csv")

    # ---- 4. contradictions -------------------------------------------- #
    t = time.perf_counter()
    found = C.detect(eng)
    print(f"\n=== Similarity Contradiction Detector ({time.perf_counter() - t:.2f}s) ===")
    if found.empty:
        print("  No pairs passed the thresholds.")
    else:
        path = C.save(found)
        print(f"  {len(found)} pairs saved to {path}")
        for t_, label in C.TYPE_LABELS.items():
            part = found[found["type"] == t_]
            cross = part[~part["same_brand"]]
            print(f"\n  [{t_}] {label}: {len(part)} pairs, {len(cross)} between DIFFERENT brands "
                  f"(top 3 cross-brand shown)")
            for r in cross.head(3).itertuples():
                print(f"    • {r.name_a[:32]} ({r.brand_a})  vs  {r.name_b[:32]} ({r.brand_b})")
                print(f"      V={r.visual_pct:.2f} I={r.ingredient_pct:.2f} N={r.nutrition_pct:.2f} "
                      f"disagreement={r.disagreement:.2f}")
                print(f"      {r.explanation}")
    print(f"\nTotal time {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())