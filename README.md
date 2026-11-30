# TabPFN4RE — Singapore HDB research results

Singapore HDB research using **official pretrained TabPFN 3.5**: two archived experiments, a portable runner, and complete official HDB/RPI snapshots. See **[RUNNING.md](RUNNING.md)** for installation, model download and execution commands.

| Experiment | Evaluation population | MAPE | MdAPE |
| --- | --- | ---: | ---: |
| [Model A / Q1 2024](results/model_a_q1_2024.json) | 89 selected 3 ROOM / Model A sales | **2.717283%** | 2.400860% |
| [Seven flat-type specialists / 2024](results/seven_specialists_2024.json) | Matched 4,000-sale development screen | **4.213161%** | 3.275539% |

The 2.7% score describes a selected exploratory cohort. The 4.2% score describes the larger retrospective development experiment after conservative RPI timing corrections. These populations differ, so the figures should not be ranked as a direct comparison. Both are development evidence; neither is a new independent final test or a claim of accuracy across the whole Singapore market.

## Run TabPFN 3.5

The standalone package in `src/tabpfn4re_hdb/` loads the included official snapshots, builds strict-prior transaction features, selects training contexts, calls the real official 3.5 checkpoint and writes aggregate evaluation metrics. It has no dependency on the private archive. The snapshots are in [`data/official_2026-11-29/`](data/official_2026-11-29/). Model weights are downloaded separately from Prior Labs and verified by hash.

The portable runner evaluates January–October 2026 with a documented, smaller context configuration. It is a new executable benchmark path, **not an exact rerun of the two historical 2024 scores above**. The full portable 3.5 benchmark has not been scored for this repository. [Run instructions](RUNNING.md), [method and limits](REPRODUCTION.md), [locked configuration](protocols/hdb_tabpfn35_2026_benchmark_v2.md).

## Evidence

The result records preserve the original measured metrics, model/checkpoint identity, context settings, feature names, and source artifact hashes. Exact original result files remain in the local research archive. This package was assembled from existing aggregate artifacts, without new model inference or access to property rows. Local prediction paths were omitted.

- [PROVENANCE.json](PROVENANCE.json) records the original artifact paths/hashes and the source checkout observed during packaging.
- [reference_code/](reference_code/) contains byte-identical copies of the two current archive driver scripts. Historical execution against those exact code bytes has not been established.
- [REPRODUCTION.md](REPRODUCTION.md) records what can be verified now and what a model rerun still needs.
- [MANIFEST.sha256.json](MANIFEST.sha256.json) records checksums for the files in this package.

Verify the packaged evidence with standard Python; no model or data download is needed:

```powershell
python scripts/verify_results.py
```

This verifies stored metrics and file integrity. It does not rerun the model or independently prove the original predictions.

## Model and data

The shared official checkpoint SHA-256 is `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`. The 89-sale experiment used a 1,000-row global flat-type context. The seven-specialist result used up to 10,000 context rows per type (43,004 actual rows across the seven specialists), with eight estimators and seed 20261020. No foundation weights were updated.

The exact historical source/projections behind the archived scores, geocodes, individual predictions and checkpoint weights remain outside this package. The previously identified conflict over authorization of that old local HDB source remains unresolved. The included CSVs are fresh official 29 November snapshots acquired separately; their source receipt and attribution are included. They are shared under the source licence's conditions and do not resolve the older source conflict or grant commercial model/output rights.

Source: Housing & Development Board through data.gov.sg, [HDB resale registrations](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) and [quarterly HDB Resale Price Index](https://data.gov.sg/datasets/d_14f63e595975691e7c24a27ae4c07c79/view), under the [Singapore Open Data Licence](https://developers.data.gov.sg/open-data-licence), subject to its attribution and reserved-rights conditions. Dataset links identify the source, not an exact recreation of the historical snapshot.

The model and outputs are subject to the [TabPFN 3.5 license](notices/TABPFN35-LICENSE.txt), which limits commercial use. The TABPFN-3.5 Model is licensed by Prior Labs GmbH under the TABPFN-3.5 Non-Commercial License. Copyright © Prior Labs GmbH 2026. The included upstream license contains the full attribution and disclaimer terms. This private repository presents personal research for review and grants no commercial model or output rights. No project code license has been selected; repository access alone does not grant a license to reuse the project code.
