"""Helpers for reading Open Food Facts (OFF) records from the Hugging Face Parquet dump.

The Parquet dump stores several fields as nested lists of structs, e.g.
    product_name     -> [{"lang": "main", "text": "..."}, {"lang": "en", "text": "..."}]
    nutriments       -> [{"name": "sugars", "100g": 12.0, "unit": "g", ...}, ...]
    images           -> [{"key": "front_en", "imgid": 3, "rev": 9, "sizes": {...}}, ...]
These helpers flatten them defensively (fields can be missing or null).
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from typing import Any, Iterable

from . import config


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def _as_list(value: Any) -> list:
    """Return value as a Python list (handles None, numpy arrays, tuples)."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except TypeError:
        return []


def _to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        f = float(value)
        if f != f:  # NaN
            return None
        return round(f, 4)  # source stores float32; trim noise like 3.2000000477
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Text fields
# --------------------------------------------------------------------------- #
def pick_language_text(entries: Any, preferred: Iterable[str] = ("en", "main")) -> tuple[str, str]:
    """Pick text from a [{'lang','text'}] list. Returns (text, lang) or ('', '')."""
    items = [e for e in _as_list(entries) if isinstance(e, dict)]
    by_lang = {}
    for e in items:
        text = (e.get("text") or "").strip()
        if text and e.get("lang") not in by_lang:
            by_lang[e.get("lang")] = text
    for lang in preferred:
        if lang in by_lang:
            return by_lang[lang], lang
    return "", ""


def clean_text(text: str) -> str:
    """Normalise unicode, remove OFF allergen underscores (_milk_), collapse spaces."""
    if not text:
        return ""
    text = html.unescape(html.unescape(text))          # &amp;quot; -> " (some records are double-escaped)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("_", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def ingredient_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]{3,}", str(text or "").lower())


def garbled_ingredients(texts: list[str], min_products: int = 3, min_share: float = 0.5) -> list[bool]:
    """Flag ingredient texts that look like failed OCR ('Reathy Suthed Prtate Sierg').

    A word counts as 'known' if it appears in at least `min_products` products'
    ingredient lists. Real lists are mostly known words (sugar, flour, oil...);
    garbled text is mostly one-off non-words. Flag if under `min_share` are known.
    """
    token_sets = [set(ingredient_tokens(t)) for t in texts]
    df = Counter(tok for ts in token_sets for tok in ts)
    flags = []
    for ts in token_sets:
        if len(ts) < 3:
            flags.append(False)          # too short to judge; the length rule handles empties
            continue
        share = sum(df[t] >= min_products for t in ts) / len(ts)
        flags.append(share < min_share)
    return flags


def first_brand(brands: Any) -> str:
    if not brands or not isinstance(brands, str):
        return ""
    return brands.split(",")[0].strip()


# --------------------------------------------------------------------------- #
# Categories
# --------------------------------------------------------------------------- #
def assign_category(categories_tags: Any) -> tuple[str, list[str]]:
    """Return (assigned_group, matched_tags) using config.CATEGORY_RULES priority."""
    tags = set(_as_list(categories_tags))
    matched = [t for t in config.ALL_CANDIDATE_TAGS if t in tags]
    for group, group_tags in config.CATEGORY_RULES.items():
        if any(t in tags for t in group_tags):
            return group, matched
    return "", matched


# --------------------------------------------------------------------------- #
# Nutrition
# --------------------------------------------------------------------------- #
def extract_nutrients(nutriments: Any) -> dict[str, float | None]:
    """Flatten the nutriments list into {our_column: value_per_100g}.

    Missing values stay None (never assumed to be zero). If energy in kcal is
    missing but energy in kJ ('energy', per 100 g) exists, kcal = kJ / 4.184 and
    the conversion is recorded in 'energy_source'.
    """
    by_name: dict[str, dict] = {}
    for n in _as_list(nutriments):
        if isinstance(n, dict) and n.get("name") is not None:
            by_name.setdefault(str(n["name"]), n)

    out: dict[str, float | None] = {}
    for off_name, col in config.NUTRIENTS.items():
        entry = by_name.get(off_name)
        out[col] = _to_float(entry.get("100g")) if entry else None

    out["energy_source"] = "kcal" if out["energy_kcal_100g"] is not None else ""
    if out["energy_kcal_100g"] is None:
        kj_entry = by_name.get("energy-kj") or by_name.get("energy")
        kj = _to_float(kj_entry.get("100g")) if kj_entry else None
        if kj is not None:
            out["energy_kcal_100g"] = round(kj / 4.184, 1)
            out["energy_source"] = "converted_from_kj"
    return out


def nutrition_problems(row: dict) -> list[str]:
    """Plausibility checks on per-100 g values. Returns a list of problem codes."""
    problems = []
    # Normalise: pandas turns None into NaN, so convert every value back to float|None
    row = {k: (_to_float(row.get(k)) if k in config.NUTRIENTS.values() else row.get(k))
           for k in set(row) | set(config.NUTRIENTS.values())}
    for col in config.REQUIRED_NUTRIENT_COLS:
        if row.get(col) is None:
            problems.append(f"missing_{col}")
    if problems:
        return problems

    grams = ["fat_100g", "carbohydrates_100g", "sugars_100g", "proteins_100g", "salt_100g",
             "fiber_100g", "saturated_fat_100g"]
    for col in grams:
        v = row.get(col)
        if v is not None and (v < 0 or v > 100):
            problems.append(f"out_of_range_{col}")
    kcal = row["energy_kcal_100g"]
    if kcal <= 0 or kcal > 950:
        problems.append("out_of_range_energy_kcal_100g")
    if row["sugars_100g"] > row["carbohydrates_100g"] + 1.0:
        problems.append("sugars_exceed_carbohydrates")
    sat = row.get("saturated_fat_100g")
    if sat is not None and sat > row["fat_100g"] + 1.0:
        problems.append("saturated_fat_exceeds_fat")
    # Data-entry errors: the same unusual decimal copied into several nutrients
    # (e.g. carbs = protein = 33.1111 and fibre = saturates = 10.2222).
    vals = [round(row[c], 4) for c in ("fat_100g", "saturated_fat_100g", "carbohydrates_100g", "sugars_100g",
                                       "fiber_100g", "proteins_100g", "salt_100g") if row.get(c) is not None]
    odd = Counter(v for v in vals if v > 0 and abs(v - round(v, 1)) > 1e-6)
    if sum(n for n in odd.values() if n >= 2) >= 4:
        problems.append("repeated_values_across_nutrients")
    macro_sum = sum(row[c] for c in ["fat_100g", "carbohydrates_100g", "proteins_100g", "salt_100g"])
    macro_sum += row.get("fiber_100g") or 0.0
    if macro_sum > 105:
        problems.append("macros_sum_over_100g")
    # Energy consistency: Atwater estimate vs declared kcal (generous 35 % tolerance)
    est = 9 * row["fat_100g"] + 4 * row["carbohydrates_100g"] + 4 * row["proteins_100g"] \
        + 2 * (row.get("fiber_100g") or 0.0)
    if est > 50 and abs(est - kcal) / est > 0.35:
        problems.append("energy_inconsistent_with_macros")
    return problems


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def barcode_folder(code: str, pad: bool = True) -> str:
    """OFF image folder for a barcode: pad to 13 digits, split as 3/3/3/rest.

    pad=False reproduces the older rule (no padding; codes of <= 8 chars unsplit),
    used as a fallback if the padded path returns 404.
    """
    code = str(code).strip()
    if pad and code.isdigit() and len(code) < 13:
        code = code.zfill(13)
    if len(code) > 8:
        return re.sub(r"^(...)(...)(...)(.*)$", r"\1/\2/\3/\4", code)
    return code


def select_front_image(images: Any) -> dict | None:
    """Return the selected front image entry: front_en, else any front_xx."""
    entries = [e for e in _as_list(images) if isinstance(e, dict) and e.get("key")]
    by_key = {str(e["key"]): e for e in entries}
    if "front_en" in by_key:
        return by_key["front_en"]
    fronts = sorted(k for k in by_key if k.startswith("front_"))
    return by_key[fronts[0]] if fronts else None


def _best_size(sizes: Any) -> str:
    sizes = sizes if isinstance(sizes, dict) else {}
    for s in ("400", "200", "100"):
        if sizes.get(s):
            return s
    return "400"  # OFF generates 400 px for selected images; try it by default


def front_image_urls(code: str, front: dict, image_source: str = "selected",
                     off_base: str = config.OFF_IMAGES_BASE_URL,
                     aws_base: str = config.AWS_IMAGES_BASE_URL) -> list[str]:
    """Candidate URLs for a product's front image, in order of preference.

    selected: OFF server, cropped/rotated front crop  front_en.<rev>.400.jpg
    aws:      AWS open-data bucket, raw uploaded photo  <imgid>.400.jpg (uncropped)
    """
    key = str(front.get("key"))
    rev = front.get("rev")
    imgid = front.get("imgid")
    size = _best_size(front.get("sizes"))
    urls = []
    folders = [barcode_folder(code, pad=True)]
    alt = barcode_folder(code, pad=False)
    if alt not in folders:
        folders.append(alt)

    selected = [f"{off_base}/{f}/{key}.{rev}.{size}.jpg" for f in folders if rev is not None]
    raw = [f"{aws_base}/{f}/{imgid}.400.jpg" for f in folders if imgid not in (None, "")]
    urls = selected + raw if image_source == "selected" else raw + selected
    return urls