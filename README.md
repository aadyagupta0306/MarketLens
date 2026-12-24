# MarketLens

**Do products that *look* alike actually *contain* and *deliver* the same thing?**

MarketLens is a visual-intelligence studio for **11,975 packaged snack products** from
[Open Food Facts](https://world.openfoodfacts.org). Every product has a pack photo, an
ingredient list and a nutrition table. MarketLens turns each of these into a feature
vector, so the same products can be arranged, searched and compared in four ways:
by colour, by CLIP image embedding, by ingredients and by nutrition. A
**Similarity Contradiction Detector** then finds pairs where those views disagree, for
example packs that look alike but have very different nutrition.

The project was built for the *Visual Intelligence Studio* mini-project at Krea University. It
has three interfaces over one shared backend: a native Python desktop window, a Gradio app
and a Streamlit app.

🎥 **Video walkthrough (≈3 min):** [Watch on YouTube](https://youtu.be/3li5ZuxHRQk)

![Streamlit explorer](docs/screenshots/streamlit_explorer.png)

---

## Contents
1. [Dataset](#1-dataset)
2. [Features and similarity](#2-features-and-similarity)
3. [Grid arrangements](#3-grid-arrangements)
4. [The three apps](#4-the-three-apps)
5. [Experiments and key findings](#5-experiments-and-key-findings)
6. [Setup and how to reproduce](#6-setup-and-how-to-reproduce)
7. [Project structure](#7-project-structure)
8. [Limitations](#8-limitations)
9. [Licences and attribution](#9-licences-and-attribution)
10. [AI and collaboration disclosure](#10-ai-and-collaboration-disclosure)

---

## 1. Dataset

| | |
|---|---|
| Source | Open Food Facts search API v2 (`world.openfoodfacts.org/api/v2/search`) |
| Candidates fetched | 23,798 products (UK, US, Ireland, Canada, Australia; several sort orders) |
| Passed quality rules | 13,222 |
| **Final dataset** | **11,975 products**, each with an image, ingredients and nutrition |
| Categories | Crisps 2,642 · Breakfast cereals 2,642 · Biscuits 2,641 · Chocolate 2,208 · Snack bars 1,842 |
| Stable ID | `product_id = "OFF-" + barcode` (never changes between runs) |
| Images | Front-of-pack photo (~400 px) plus a 256×256 padded thumbnail |
| Metadata | name, brand, category, market, ingredients, 8 nutrients per 100 g, Nutri-Score, source URL, image URL |

**How products were chosen.** `prepare_dataset.py` applies documented rules and logs every
exclusion, with its reason, in `outputs/exclusion_log.csv`:

- The product carries a target category tag. A fixed priority order gives each product exactly one category.
- It has a barcode, a name, a selected front image and at least 10 characters of ingredient text (English preferred).
- The ingredient text is not garbled OCR: at least half its words must appear in 3+ other products' lists.
- Energy, fat, carbohydrates, sugars, protein and salt are all present. A missing value is never treated as 0.
- The values are plausible: 0–100 g, ≤ 950 kcal, sugars ≤ carbs, saturates ≤ fat, macros ≤ 105 g, and energy within 35% of the Atwater estimate. Any decimal copied across several nutrients is rejected.
- The image downloads, decodes, is at least 100 px per side and is not blank.

Sampling is reproducible: products are ranked by `sha256(seed:barcode)` within each category,
and the build uses `seed = 42`. Full rules and counts are in `data/dataset_information.json` and
`outputs/dataset_quality_report.json`.

> Images and the product table are **not** committed to this repository, because the packs
> show third-party trademarks. Section 6 rebuilds them exactly.

---

## 2. Features and similarity

All features are computed once by `extract_features.py` and cached in `features/` as `.npy`
files, row-aligned with `features/product_ids.npy`. Extraction times and settings are
recorded in `features/feature_manifest.json`.

| Feature | Dims | How it is computed | Similarity measure |
|---|---|---|---|
| Colour histogram | 512 | `cv2.calcHist` 8×8×8 RGB on a 128×128 image, L2-normalised (Lecture 3 recipe) | cosine |
| Average colour | 3 | mean R, G, B | Euclidean distance |
| **CLIP** | 512 | `open_clip` ViT-B-32-quickgelu, OpenAI weights, L2-normalised | cosine |
| **Ingredients** | 384 | `sentence-transformers/all-MiniLM-L6-v2` on cleaned ingredient text | cosine |
| Ingredients (baseline) | ≤256 | TF-IDF (1–2-grams) → TruncatedSVD (LSA) | cosine |
| **Nutrition** | 8 | z-scored nutrients per 100 g | Euclidean distance |

**Combining features.** Raw scores sit on different scales: a cosine of 0.9 and a distance of 1.3
can't be compared directly. So, for each query, every score is first turned into a **percentile
rank** among the candidates (1.0 = most similar). A weighted search uses the weighted mean of
those percentiles. Percentiles are ranks, not probabilities. (`src/similarity.py`)

**Similarity Contradiction Detector** (`src/contradictions.py`). For every pair of products in the
same category, it computes visual (V), ingredient (I) and nutrition (N) similarity as percentiles
among all pairs in that category, then flags three kinds of disagreement:

| Type | Rule (defaults: high ≥ 0.90, low ≤ 0.30) | Meaning |
|---|---|---|
| A · Lookalike, different inside | V high and min(I, N) low | Packs look alike, contents don't |
| B · Hidden alternative | V low, I high and N high | Looks different, nearly the same product inside |
| C · Recipe vs nutrition mismatch | one of I/N high, the other low | Similar recipe, different numbers (or the reverse) |

Each flagged pair gets an explanation built only from the real values: the nutrient gaps and
the shared ingredients. No language model writes any of the explanations.

---

## 3. Grid arrangements

`src/grids.py` returns an **order** of products. The same order is drawn by all three apps and
by the PNG renderer.

| Arrangement | What it does |
|---|---|
| Original (raster) | Dataset order: category, then barcode |
| Random | Reproducible shuffle (seed shown in the UI) |
| Similar to selected | Selected product first, then the rest by similarity (any feature or weighted mix) |
| PCA grid | Features projected to 2-D with PCA. Rows follow PC1 and items within a row follow PC2, so neighbouring cells hold similar products |
| Similarity chain | Greedy nearest-neighbour walk from the most typical product |

Each grid reports two numbers, so arrangements can be compared by measurement and not only by eye:
**neighbour similarity** (mean CLIP cosine between adjacent cells) and **same-category neighbours**
(share of adjacent pairs in the same category).

---

## 4. The three apps

All three use the same backend (`src/`) and the cached features. They differ only in the interface.

| | Native Python | Gradio | Streamlit |
|---|---|---|---|
| Run | `python app_native.py` | `python app_gradio.py` | `streamlit run app_streamlit.py` |
| Interface | matplotlib desktop window with widgets | tabs in the browser | multipage browser app |
| Grid + 5 arrangements | ✓ | ✓ | ✓ |
| Click a product → details + similar items | ✓ | ✓ | ✓ |
| Feature choice / weighted search | feature choice | ✓ (Similarity Lab) | ✓ (Similarity Lab) |
| Contradiction detector | – | ✓ | ✓ |
| 2-D maps (PCA / t-SNE / UMAP) | – | ✓ | ✓ (click a point to select it) |

The native app can also save a snapshot without opening a window:
`python app_native.py --save outputs/native_app.png --arrangement pca_grid --product digestive`

| Native | Gradio | Streamlit |
|---|---|---|
| ![native](docs/screenshots/native.png) | ![gradio](docs/screenshots/gradio.png) | ![streamlit](docs/screenshots/streamlit_discovery.png) |

---

## 5. Experiments and key findings

`run_experiments.py` reruns every experiment on the current dataset. It writes all the tables,
charts and numbers to `outputs/experiments/` (`summary.md`, `results.json`). Every number below
was copied from that output.

| Experiment | Question |
|---|---|
| E1 Grid arrangements | Does a similarity layout really put similar packs side by side? |
| E2 Retrieval (Precision@K) | How often are the top-K neighbours from the query's category? |
| E3 Agreement | Do colour, CLIP, ingredients and nutrition agree on what "similar" means? |
| E4 Contradictions | How many A/B/C pairs exist, and how sensitive are the counts to the thresholds? |
| E5 Weights | What changes as the visual weight goes up or down? |
| E6 Cost | Extraction time, file sizes, query speed |

**Key findings** (11,975 products; all numbers from `outputs/experiments/summary.md`)

1. **Colour barely beats guessing.** Out of each product's 10 most similar products, the share in the same category: colour histogram 25%, average colour 22%, random guess 20%.
2. **CLIP, ingredients and nutrition each work well, and combined they work best.** Same-category share in the top 10: CLIP 79%, ingredients 83–85%, nutrition 84%, all three combined 90%.
3. **The views agree on the category but pick different products.** The top-10 lists of CLIP and ingredients overlap only about 6%, and colour and CLIP almost not at all.
4. **Similarity layouts group the grid.** Neighbouring tiles in the same category: random 20%, PCA grid 45%, similarity chain 64%. A colour-sorted grid looks smooth but stays near random (23%).
5. **Surprise:** the contradiction finder also catches **bad data**. Many of the most extreme pairs turned out to be typing mistakes or ingredient lists in another language.

Full write-up: [report/MarketLens.pdf](report/MarketLens.pdf)
---

## 6. Setup and how to reproduce

Tested on Windows with Python 3.14, CPU only (no GPU).

```cmd
git clone https://github.com/aadyagupta0306/MarketLens.git
cd MarketLens
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Rebuild the dataset and features. Downloading and CLIP extraction are the slow steps.

```cmd
:: 1. candidates from the Open Food Facts API (each run adds to the same file; ~10-17 min per run)
python fetch_off_api.py --contact you@example.com
python fetch_off_api.py --sort created_t --contact you@example.com
python fetch_off_api.py --country united-states --contact you@example.com
python fetch_off_api.py --country ireland --contact you@example.com
python fetch_off_api.py --country canada --contact you@example.com
python fetch_off_api.py --country australia --contact you@example.com
python fetch_off_api.py --sort last_modified_t --contact you@example.com
python fetch_off_api.py --country united-states --sort created_t --contact you@example.com

:: 2. clean, sample, download images, make thumbnails (~40 min with 4 workers)
python prepare_dataset.py --n 12000 --workers 4 --contact you@example.com
python preview_dataset.py

:: 3. features (~1 h on a laptop CPU, mostly CLIP)
python extract_features.py

:: 4. tests, experiments, apps
python tests/test_core.py
python run_experiments.py
streamlit run app_streamlit.py
```

Open Food Facts is a live database, so a rebuild on a later date can return slightly different
products. The products used here are listed by barcode in `data/products.csv`, which is created
locally by step 2.

---

## 7. Project structure

```
MarketLens/
├─ fetch_off_api.py        # candidates from the OFF search API (rate-limited, resumable)
├─ fetch_off_subset.py     # alternative: filter the full OFF Parquet dump with DuckDB (slow remotely)
├─ prepare_dataset.py      # rules, sampling, image download, thumbnails, products.csv
├─ preview_dataset.py      # 18 dataset checks + raster/random preview grids
├─ extract_features.py     # all features, cached, with manifest and checks
├─ similarity_demo.py      # terminal demo of retrieval, grids and the detector
├─ run_experiments.py      # E1–E6 + retrieval sheets for the report
├─ app_native.py           # native Python (matplotlib) app
├─ app_gradio.py           # Gradio app
├─ app_streamlit.py        # Streamlit app
├─ src/
│  ├─ config.py            # paths, categories, nutrients, colours
│  ├─ off_utils.py         # Open Food Facts parsing and quality rules
│  ├─ features.py          # feature extractors
│  ├─ similarity.py        # SimilarityEngine (modes, percentiles, weighted search)
│  ├─ grids.py             # arrangements, grid metrics, contact sheets
│  ├─ contradictions.py    # Similarity Contradiction Detector
│  └─ landscape.py         # PCA / t-SNE / UMAP projections
├─ tests/test_core.py      # 7 tests of the core logic
├─ data/                   # dataset_information.json (products.csv is created locally)
├─ features/               # feature_manifest.json (.npy files are created locally)
├─ outputs/                # reports, grids, experiments (created locally)
├─ docs/screenshots/       # screenshots used in this README
├─ AI_USAGE.md · DATA_LICENSE.md · requirements.txt
```

---

## 8. Limitations

- **Category is a proxy label.** Precision@K measures agreement with Open Food Facts categories.
  It is not human-judged relevance, and a "wrong-category" neighbour can still be a sensible match.
- **Crowd-sourced data.** Open Food Facts is edited by volunteers. Quality rules remove obvious
  errors, but some nutrition values and ingredient lists will still be wrong, and some ingredient
  lists are not in English.
- **Photos vary.** Lighting, angle, background and hands in shot all affect the colour and CLIP features.
- **Contradictions are leads, not claims.** A flagged pair means two features disagree. It is not
  evidence that any product is misleading, and no claim about any brand is made.
- **Snapshot.** The data reflects Open Food Facts on the dates it was fetched (December 2026).
- **2-D maps distort distances.** Clusters in PCA, t-SNE and UMAP views are hypotheses.

---

## 9. Licences and attribution

Data and images: **Open Food Facts contributors**, https://world.openfoodfacts.org.
Database: ODbL 1.0 · individual contents: DbCL 1.0 · product images: CC BY-SA.
Packaging may contain third-party trademarks. See [DATA_LICENSE.md](DATA_LICENSE.md).

Code: MIT

---

## 10. AI and collaboration disclosure

AI tools were used, as the assignment allows, and every use is logged in [AI_USAGE.md](AI_USAGE.md)
with what I checked, changed or rejected. All numbers come from code that was run on my own
machine. None were typed in by hand or generated.

Collaborators: None