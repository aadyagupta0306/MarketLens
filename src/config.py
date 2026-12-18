"""Shared configuration for MarketLens.

Every script and all three apps import paths and constants from here, so the
project uses one set of filenames and one data schema throughout.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (all relative to the project root, so the repo works on any computer)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CANDIDATES_FILE = RAW_DIR / "off_candidates.parquet"      # filtered OFF subset (nested)
PRODUCTS_CSV = DATA_DIR / "products.csv"                   # cleaned, final metadata
PRODUCTS_PARQUET = DATA_DIR / "products.parquet"
DATASET_INFO_FILE = DATA_DIR / "dataset_information.json"

IMAGES_DIR = ROOT / "images"
PRODUCT_IMAGES_DIR = IMAGES_DIR / "product_images"         # downloaded ~400 px images
THUMBNAILS_DIR = IMAGES_DIR / "thumbnails"                 # square padded thumbnails

FEATURES_DIR = ROOT / "features"

OUTPUTS_DIR = ROOT / "outputs"
GRIDS_DIR = OUTPUTS_DIR / "grids"
QUALITY_REPORT_FILE = OUTPUTS_DIR / "dataset_quality_report.json"
EXCLUSION_LOG_FILE = OUTPUTS_DIR / "exclusion_log.csv"
DOWNLOAD_LOG_FILE = OUTPUTS_DIR / "download_log.csv"

# --------------------------------------------------------------------------- #
# Data source
# --------------------------------------------------------------------------- #
HF_FOOD_PARQUET_URL = (
    "https://huggingface.co/datasets/openfoodfacts/product-database/"
    "resolve/main/food.parquet"
)
OFF_IMAGES_BASE_URL = "https://images.openfoodfacts.org/images/products"
AWS_IMAGES_BASE_URL = "https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data"
OFF_PRODUCT_URL = "https://world.openfoodfacts.org/product/{code}"

DEFAULT_COUNTRY_TAG = "en:united-kingdom"
# Markets in priority order: a product sold in several is labelled with the first.
MARKETS = {"en:united-kingdom": "UK", "en:ireland": "Ireland", "en:united-states": "US",
           "en:canada": "Canada", "en:australia": "Australia"}

# --------------------------------------------------------------------------- #
# Categories. Order = priority: a product matching several groups is assigned
# to the FIRST group it matches (e.g. a chocolate-coated cereal bar -> Snack bars,
# a chocolate digestive -> Biscuits). All matched tags are kept for auditing.
# --------------------------------------------------------------------------- #
CATEGORY_RULES: dict[str, list[str]] = {
    "Crisps": ["en:potato-crisps", "en:crisps"],
    "Snack bars": ["en:protein-bars", "en:cereal-bars", "en:snack-bars"],
    "Breakfast cereals": ["en:breakfast-cereals"],
    "Biscuits": ["en:biscuits"],
    "Chocolate": ["en:chocolates"],
}
ALL_CANDIDATE_TAGS = sorted({t for tags in CATEGORY_RULES.values() for t in tags})

# Colours used for category labels in grids and apps (restrained palette).
CATEGORY_COLOURS = {
    "Crisps": "#D4A017",
    "Snack bars": "#5B8E7D",
    "Breakfast cereals": "#C8553D",
    "Biscuits": "#8C6A4F",
    "Chocolate": "#4B4E8C",
}

# --------------------------------------------------------------------------- #
# Nutrition. Keys are OFF nutriment names; values are our column names.
# All values are per 100 g. Energy is kcal.
# --------------------------------------------------------------------------- #
NUTRIENTS = {
    "energy-kcal": "energy_kcal_100g",
    "fat": "fat_100g",
    "saturated-fat": "saturated_fat_100g",
    "carbohydrates": "carbohydrates_100g",
    "sugars": "sugars_100g",
    "fiber": "fiber_100g",
    "proteins": "proteins_100g",
    "salt": "salt_100g",
}
# A product must have ALL of these to be included (fibre and saturated fat are
# recorded but optional because they are often missing).
REQUIRED_NUTRIENT_COLS = [
    "energy_kcal_100g", "fat_100g", "carbohydrates_100g",
    "sugars_100g", "proteins_100g", "salt_100g",
]

# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
THUMB_SIZE = 256            # square thumbnail edge in pixels
MIN_IMAGE_SIDE = 100        # images smaller than this on either side are rejected
MIN_IMAGE_STD = 4.0         # near-blank images (pixel std below this) are rejected

DEFAULT_SEED = 42
USER_AGENT = "MarketLens/0.1 (Krea University Visual AI student project)"