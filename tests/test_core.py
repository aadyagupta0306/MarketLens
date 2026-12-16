"""Core tests for the MarketLens backend. They use small synthetic products with
known answers, so they run in seconds and need no downloads or data files.

Run (venv active, from the project folder):
    python tests/test_core.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import contradictions as C          # noqa: E402
from src import features as F                # noqa: E402
from src import grids as G                   # noqa: E402
from src import off_utils                    # noqa: E402
from src.similarity import SimilarityEngine, jaccard, percentile_ranks   # noqa: E402


# --------------------------------------------------------------------------- #
# Synthetic engine with planted contradictions
# --------------------------------------------------------------------------- #
def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def make_engine(n: int = 40, seed: int = 0) -> SimilarityEngine:
    rng = np.random.default_rng(seed)
    dim = 16
    clip = np.stack([unit(rng.normal(size=dim)) for _ in range(n)])
    ingr = np.stack([unit(rng.normal(size=dim)) for _ in range(n)])
    nutr = rng.normal(size=(n, 6))
    # Pair (0,1): look the same, contents very different           -> type A
    clip[1] = clip[0]; ingr[1] = -ingr[0]; nutr[1] = nutr[0] + 6
    # Pair (2,3): look opposite, identical contents                  -> type B
    clip[3] = -clip[2]; ingr[3] = ingr[2]; nutr[3] = nutr[2]
    # Pair (4,5): same ingredient text, very different nutrition    -> type C
    ingr[5] = ingr[4]; nutr[5] = nutr[4] - 6
    df = pd.DataFrame({
        "product_id": [f"P{i}" for i in range(n)], "raster_index": range(n),
        "code": [str(1000 + i) for i in range(n)], "product_name": [f"Product {i}" for i in range(n)],
        "brand": [f"Brand{i % 7}" for i in range(n)], "category": ["Biscuits"] * n,
        "ingredients_text": ["wheat flour, sugar, palm oil"] * n,
        "thumb_path": [""] * n, "image_path": [""] * n,
        **{c: rng.uniform(1, 50, n) for c in C.NUTRIENT_LABELS},
    })
    feats = {"clip": clip.astype(np.float32), "ingredients": ingr.astype(np.float32),
             "nutrition": nutr.astype(np.float32), "color_hist": clip.astype(np.float32)}
    return SimilarityEngine(df, df["product_id"].to_numpy(), feats)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_percentile_ranks():
    p = percentile_ranks(np.array([1.0, 3.0, 2.0, 2.0]))
    assert p.min() == 0 and p.max() == 1
    assert p[2] == p[3], "ties share a rank"
    mask = np.array([True, False, True, True])
    q = percentile_ranks(np.array([5.0, 9.0, 1.0, 3.0]), mask)
    assert math.isnan(q[1]) and q[0] == 1.0 and q[2] == 0.0


def test_self_similarity_and_exclusion():
    eng = make_engine()
    assert abs(eng.raw_scores(7, "clip")[7] - 1.0) < 1e-5, "cosine with itself = 1"
    assert eng.raw_scores(7, "nutrition")[7] == 0.0, "distance to itself = 0"
    top = eng.top_k(7, "clip", k=5)
    assert len(top) == 5 and 7 not in top["row"].tolist(), "reference excluded"
    assert top["percentile"].is_monotonic_decreasing
    assert eng.top_k(0, "clip", k=1)["row"][0] == 1, "identical pack ranks first"


def test_weights():
    eng = make_engine()
    a = eng.combined(3, {"clip": 2})
    b = eng.combined(3, {"clip": 1})
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(b)), "weights are normalised"
    try:
        eng.combined(3, {"clip": 0, "nutrition": 0})
        raise AssertionError("all-zero weights must raise")
    except ValueError:
        pass
    top = eng.top_k(2, k=1, weights={"ingredients": 1, "nutrition": 1})
    assert top["row"][0] == 3, "identical contents rank first when visuals have no weight"


def test_arrangements():
    eng = make_engine()
    rows = list(range(len(eng)))
    assert G.arrange(eng, rows, "raster") == rows
    r1 = G.arrange(eng, rows, "random", seed=5)
    assert r1 == G.arrange(eng, rows, "random", seed=5), "random order reproducible"
    assert r1 != G.arrange(eng, rows, "random", seed=6)
    ref = G.arrange(eng, rows, "reference", reference=0, mode="clip")
    assert ref[0] == 0 and ref[1] == 1, "reference first, its twin second"
    for how in ("pca_grid", "nn_chain"):
        order = G.arrange(eng, rows, how, mode="clip", cols=8)
        assert sorted(order) == rows, f"{how} is a permutation"
    assert G.arrange(eng, [], "random") == []


def test_contradictions():
    eng = make_engine()
    found = C.detect(eng, top_per_type=100)
    pairs = {t: set(zip(g.row_a, g.row_b)) for t, g in found.groupby("type")}
    assert (0, 1) in pairs.get("A", set()), "lookalike pair found"
    assert (2, 3) in pairs.get("B", set()), "hidden alternative found"
    assert (4, 5) in pairs.get("C", set()), "recipe/nutrition mismatch found"
    assert found["explanation"].str.len().gt(20).all()
    for t, g in found.groupby("type"):
        assert g["disagreement"].is_monotonic_decreasing, f"type {t} ranked by disagreement"
        capped = C.detect(eng, top_per_type=100, max_per_product=1)
    for t, g in capped.groupby("type"):
        rows = list(g.row_a) + list(g.row_b)
        assert len(rows) == len(set(rows)), "each product appears at most once per type"


def test_helpers():
    assert jaccard([1, 2, 3], [2, 3, 4]) == 0.5
    assert off_utils.barcode_folder("3435660768163") == "343/566/076/8163"
    row = {c: 10.0 for c in off_utils.config.REQUIRED_NUTRIENT_COLS}
    row.update(energy_kcal_100g=float("nan"))
    assert "missing_energy_kcal_100g" in off_utils.nutrition_problems(row), "NaN counts as missing"
    kj = off_utils.extract_nutrients([{"name": "energy", "100g": 1960.0}])
    assert kj["energy_source"] == "converted_from_kj" and abs(kj["energy_kcal_100g"] - 468.5) < 0.1
    h = F.color_histogram(Image.new("RGB", (60, 40), (200, 30, 30)))
    assert h.shape == (512,) and abs(np.linalg.norm(h) - 1) < 1e-5
    assert F.clean_ingredients("Wheat Flour (45%), Sugar, [Milk]") == "wheat flour , sugar, milk"
    assert C.ingredient_items("Wheat flour (45%), sugar and salt") == {"wheat flour", "sugar", "salt"}
    assert C.shared_ingredients({"rolled oats"}, {"wholegrain rolled oats", "salt"}) == 1
    assert C.shared_ingredients({"sugar", "cocoa butter"}, {"milk", "salt"}) == 0
    assert C.shared_ingredients({"wholegrain oats"}, {"rolled oats"}) == 1
    assert C.shared_ingredients({"porridge oat"}, {"rolled oats"}) == 1, "singular = plural"
    assert C.shared_ingredients({"glass"}, {"grass"}) == 0


def test_data_quality_rules():
    real = ["potatoes, sunflower oil, salt", "potatoes, rapeseed oil, salt, sugar",
            "potatoes, sunflower oil, salt, vinegar", "wheat flour, sugar, salt, oil"]
    garbled = "2x Reathy Suthed Prtate Sierg Pto Crpe ract tve Atmosphers"
    flags = off_utils.garbled_ingredients(real + [garbled], min_products=2)
    assert flags == [False, False, False, False, True], flags
    assert off_utils.clean_text("Cheese &amp;quot;Toastie&amp;quot;") == 'Cheese "Toastie"'
    row = dict(energy_kcal_100g=300.0, fat_100g=10.2222, saturated_fat_100g=10.2222,
               carbohydrates_100g=33.1111, sugars_100g=5.0, fiber_100g=3.0,
               proteins_100g=33.1111, salt_100g=0.5)
    assert "repeated_values_across_nutrients" in off_utils.nutrition_problems(row)
    row.update(saturated_fat_100g=4.0, proteins_100g=20.0)
    assert "repeated_values_across_nutrients" not in off_utils.nutrition_problems(row)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
        except Exception as exc:
            failed += 1
            print(f"  [FAIL] {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)