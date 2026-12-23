# Data licence and attribution

MarketLens uses data and images from **Open Food Facts**, https://world.openfoodfacts.org,
a free, open, collaborative database of food products from around the world.
Contributors to the Open Food Facts database.

| What | Licence |
|---|---|
| The database (product records as a collection) | [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| Individual contents of the database | [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/) |
| Product images | [Creative Commons Attribution-ShareAlike (CC BY-SA)](https://creativecommons.org/licenses/by-sa/3.0/) |

## How this project uses the data
- Product records were fetched through the Open Food Facts search API v2 in December 2026,
  with a User-Agent that identifies the project and a contact address, and with pauses
  between requests, as Open Food Facts asks.
- Records were filtered and cleaned. The rules are in `data/dataset_information.json`, and
  every excluded record and its reason is in `outputs/exclusion_log.csv`.
- Derived data (thumbnails, feature vectors, similarity results) was produced from these
  records. Under ODbL, a derived database that is shared publicly must be shared under the
  same licence (share-alike) and must credit Open Food Facts.

## What is not in this repository
Product images, thumbnails, `products.csv` and the feature files are **not committed**.
Product packaging can contain **third-party trademarks, logos and copyrighted artwork**
that belong to their owners, even though Open Food Facts publishes the photos under
CC BY-SA. Anyone can rebuild the same files with the scripts (see README, section 6).

## No endorsement and no claims
Brand and product names appear only to identify products. Nothing in this project says or
implies that any product, brand or manufacturer is misleading, unsafe or of lower quality.
Pairs flagged by the Similarity Contradiction Detector show that two numeric similarity
measures disagree. They may come from data-entry errors in the crowd-sourced database.