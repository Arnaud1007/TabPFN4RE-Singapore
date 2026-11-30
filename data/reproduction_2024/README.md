# Exact inputs for the two historical 2024 experiments

These are frozen model-ready datasets, not pretrained weights and not saved predictions. They contain exactly the training/query feature matrices, training targets, evaluation labels, row order, category dictionaries, query areas, and RPI inversion factors consumed by the two original 3.5 configurations. The numerical arrays use NumPy NPZ without pickled objects; categorical schemas use JSON. The portable runner regenerates predictions with the official checkpoint before computing metrics. It never uses archived predictions as answers.

| Folder | Context | Evaluation | Features |
| --- | ---: | ---: | ---: |
| `model_a/` | 1,000 global flat-type rows | 89 selected 3 ROOM / Model A sales, Q1 2024 | 17 |
| `seven_specialists/` | 43,004 rows across seven type-specific contexts | 4,000 matched 2024 sales | 15 |

Each `manifest.json` binds input file hashes, the original completed result hash, historical prediction hash, feature order, seed, estimator setting, batch size and source-module hashes. Each partition also records its positions in the original evaluation order. Inputs were exported before reproduction; the Model A query-token and context hashes and the seven-specialist context-membership hash matched the archived prefit/result evidence. Dataframe serialization was checked by exact round trip, including categorical levels and order.

## Source reconciliation

The archive holds two separate HDB acquisitions. The **16 October** CSV under `data/raw_external/sg_hdb/` was quarantined; it was not inspected, hashed, copied, processed or distributed during this work. The experiments used the separately acquired **20 October** research source under `data/raw_external/singapore_hdb_resale_20261020/`. Its acquisition receipt, approved research source card, projection receipt and source hash agree: `554ef5e19d3df2b27137f7093c41ebc207774a536e1a34abdbd8f79b5bb036ba`. Earlier showcase documentation conflated the two acquisitions. The original archive is preserved. These frozen minimized inputs are supplied for the user's expressly requested private research reproduction; the old raw CSV and protected source layers are not copied into this repository.

The November CSVs in the sibling `official_2026-11-29/` directory are a different data vintage and are not the inputs for these two commands. Regenerating the feature pipeline from a different live data vintage is not equivalent to rerunning the frozen historical model inputs.

## Attribution and handling

Contains information from HDB **Resale flat prices based on registration date from Jan-2017 onwards**, accessed 20 October 2026, and the quarterly HDB Resale Price Index, accessed 20 October 2026, through [data.gov.sg](https://data.gov.sg/), made available under the [Singapore Open Data Licence v1.0](https://developers.data.gov.sg/open-data-licence).

The Model A feature matrices contain building-coordinate features derived from OneMap by the Singapore Land Authority, accessed 22 October 2026, and HDB Property Information through data.gov.sg. Contains information from OneMap, made available under the [OneMap Singapore Open Data Licence](https://www.onemap.gov.sg/legal/opendatalicence.html) and applicable [API terms](https://www.onemap.gov.sg/legal/apitermsofservice.html). Attribute the agencies and follow their reserved-rights conditions. No official endorsement is implied. No map tiles or logos are bundled.

The datasets contain pseudonymous building/row tokens and property-level features and prices; coordinates and combinations of descriptors can remain linkable. They are not claimed to be anonymous. No buyer/seller names, credentials, identity salts, original DPAPI files or model weights are included. Keep this repository private and use these inputs only within applicable data and model licence conditions.

## Owner-side extraction

`scripts/export_historical_inputs.py` documents and implements extraction from the intact owner archive, with source identity and prefit membership checks. It is not needed to run reproduction from a clone: all model inputs are already in these two folders. The original feature-engineering drivers remain in `reference_code/`; numerical replay begins at their exact frozen final model inputs, so it avoids any need to distribute the archive's private registries or Windows-protected intermediates.
