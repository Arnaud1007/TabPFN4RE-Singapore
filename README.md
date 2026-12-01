# TabPFN4RE — Singapore HDB price prediction

I'm working on a real estate valuation model using Singapore's HDB resale market and the official pretrained TabPFN 3.5 from Prior Labs.

My main question is how much the predictions can improve by changing the features and the training context, without retraining the foundation model itself. I'm particularly interested in smaller models specialized by property type.

## Results so far

| Experiment | Transactions | MAPE | MdAPE |
| --- | ---: | ---: | ---: |
| [Model A — Q1 2024](results/model_a_q1_2024.json) | 89 | **2.717%** | **2.401%** |
| [Seven flat-type specialists — 2024](results/seven_specialists_2024.json) | 4,000 | **4.213%** | **3.276%** |

The first result is from a selected cohort of 3-room Model A flats. The second covers a larger matched development sample and includes more conservative timing corrections for the HDB Resale Price Index (RPI).

These are different populations, so the two scores aren't a head-to-head comparison. Both are development results, not independent final tests or estimates of accuracy across the entire Singapore market.

### Earlier experiment

In an earlier TabPFN experiment, I recorded **3.390% MAPE on 2,442 properties**. The original experiment report, code, inputs, exact TabPFN version and configuration are not included in this repository yet. The runnable experiments and verification reports below cover the two documented 2024 results only.

## My approach

I use previous transactions to build features describing the property, its location and the local market. The context supplied to TabPFN is where I've been experimenting with specialization.

- Model A uses 17 features and a global context of 1,000 transactions of the same flat type.
- The seven-specialist approach uses 15 features and up to 10,000 context rows per type (43,004 across all seven contexts).
- Both experiments use eight estimators, seed 20261020 and 32-row query batches. The pretrained weights are unchanged.

I also use prior transaction history and conservative RPI lags to reduce look-ahead bias. There are still limitations: registration dates alone don't establish when every transaction first became publicly available.

[Methodology and limitations](REPRODUCTION.md) · [Experimental protocol](protocols/singapore_hdb_rpi_minimal_q1_global_20261023.md)

## Source code

| Component | Purpose |
| --- | --- |
| [2024 experiment runner](src/tabpfn4re_hdb/reproduce.py) | Actual TabPFN fit and prediction on the fixed 89- and 4,000-sale inputs. |
| [Original research drivers](reference_code/) | Historical feature-engineering and experiment driver scripts; these depend on the original research archive. |
| [Model adapter](src/tabpfn4re_hdb/model.py) | Official TabPFN 3.5 inference for the separate 2026 benchmark. |
| [Feature engineering](src/tabpfn4re_hdb/historical_features.py) | Transaction history features for the portable benchmark. |
| [Context selection](src/tabpfn4re_hdb/context.py) | Selection of training examples for the portable benchmark. |
| [Evaluation metrics](src/tabpfn4re_hdb/metrics.py) | MAPE, MdAPE and other error metrics. |
| [Tests](tests/) | Automated checks for features and experiment inputs. |

The 3.390% result is not covered by the 2024 runner above; its original code, inputs and configuration still need to be added.

## Run the experiments

I've included the exact model-ready inputs and a standalone inference runner, so you don't need access to my original research archive.

Both experiments have been rerun with identical predictions and exactly matching metrics. The 89-sale experiment was also checked from a fresh GitHub clone with access to the original archive blocked. These checks verify the calculations; they aren't third-party scientific validation.

- [Installation and commands for both experiments](REPRODUCE_2024.md)
- [Model-ready inputs](data/reproduction_2024/)
- [Result verification reports](results/reproduction/)
- [Fresh-clone verification](results/reproduction/clean_checkout_verification.json)

For a quick integrity check, no model download is needed:

```bash
python scripts/verify_results.py
```

To run inference, follow the experiment instructions. The official checkpoint is downloaded separately from Prior Labs, subject to its license and any provider access requirements. Rebuilding the entire historical feature pipeline from raw data still requires the original archive.

## What I'm working on next

I've included a separate benchmark for January–October 2026 using official data snapshots, strictly prior-month history and smaller training contexts. It's a different configuration from the 2024 experiments. I haven't published a score for the full benchmark yet.

[2026 benchmark instructions](RUNNING_2026.md) · [Benchmark protocol](protocols/hdb_tabpfn35_2026_benchmark_v2.md)

## Data, evidence and licensing

The data come from the Housing & Development Board via data.gov.sg: [HDB resale registrations](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) and the [quarterly Resale Price Index](https://data.gov.sg/datasets/d_14f63e595975691e7c24a27ae4c07c79/view), under the [Singapore Open Data Licence](https://developers.data.gov.sg/open-data-licence). The historical model inputs also include coordinate features derived from OneMap; see the [input documentation](data/reproduction_2024/README.md) for attribution, source reconciliation and handling restrictions.

The historical input bundles were prepared for private research verification, not unrestricted redistribution. They include property-level features that may remain linkable. The original protected data layers, identity salts and model weights are not included.

The [provenance record](PROVENANCE.json), [file checksums](MANIFEST.sha256.json) and result files document the inputs and original experimental measurements. [Reference scripts](reference_code/) are copies of the current archive drivers; their exact use in the historical executions has not been established.

TabPFN 3.5 is licensed by Prior Labs GmbH under the [TABPFN-3.5 Non-Commercial License](notices/TABPFN35-LICENSE.txt), Copyright © Prior Labs GmbH 2026. Its terms also apply to model outputs. No commercial model or output rights are granted by this repository.

My original project code and associated software documentation are released under the [MIT License](LICENSE). The MIT license does not apply to third-party software, TabPFN weights or outputs, datasets, or other materials governed by separate terms. The applicable third-party licenses and data handling restrictions remain in effect.
