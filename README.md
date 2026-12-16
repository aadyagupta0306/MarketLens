# MarketLens

**Multimodal product intelligence and visual discovery.** Do products that *look* alike
actually contain and deliver the same thing? MarketLens compares UK packaged snacks from
Open Food Facts by packaging image (colour histograms, CLIP), ingredient text and nutrition,
and flags products where these disagree.

Visual AI mini project · Krea University · Aadya Gupta

> Work in progress: full documentation, results, report and demo video will be added.

## Quick start (Windows, Python 3.12+)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python fetch_off_api.py --contact you@example.com   # candidate products from the Open Food Facts API
python prepare_dataset.py --n 500                   # clean, sample, download images
python extract_features.py                          # colour, CLIP, ingredients, nutrition features
python tests/test_core.py                           # unit tests
streamlit run app_streamlit.py                      # main app
```

## Data
Data and images from [Open Food Facts](https://world.openfoodfacts.org), contributors to the
Open Food Facts database. Database: ODbL v1.0 · contents: DbCL v1.0 · images: CC BY-SA.
Images and data are not stored in this repository; the scripts above download them.

## AI assistance
Developed with help from Claude (Anthropic). See [AI_USAGE.md](AI_USAGE.md).