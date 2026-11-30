# TabPFN4RE — Singapore HDB research results

Two existing Singapore HDB experiments using **official pretrained TabPFN 3.5**, with aggregate result records and original driver scripts.

| Experiment | Evaluation population | MAPE | MdAPE |
| --- | --- | ---: | ---: |
| [Model A / Q1 2024](results/model_a_q1_2024.json) | 89 selected 3 ROOM / Model A sales | **2.717283%** | 2.400860% |
| [Seven flat-type specialists / 2024](results/seven_specialists_2024.json) | Matched 4,000-sale development screen | **4.213161%** | 3.275539% |

The 2.7% score describes a selected exploratory cohort. The 4.2% score describes the larger retrospective development experiment after conservative RPI timing corrections. These populations differ, so the figures should not be ranked as a direct comparison. Both are development evidence; neither is a new independent final test or a claim of accuracy across the whole Singapore market.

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

The exact source data, private projections, geocodes, individual predictions and checkpoint weights are kept outside this package. The previously identified conflict over authorization of the old local HDB source remains unresolved, so no raw dataset redistribution or commercial-use clearance is claimed.

Source: Housing & Development Board through data.gov.sg, [HDB resale registrations](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) and [quarterly HDB Resale Price Index](https://data.gov.sg/datasets/d_14f63e595975691e7c24a27ae4c07c79/view), under the [Singapore Open Data Licence](https://developers.data.gov.sg/open-data-licence), subject to its attribution and reserved-rights conditions. Dataset links identify the source, not an exact recreation of the historical snapshot.

The model and outputs are subject to the [TabPFN 3.5 license](notices/TABPFN35-LICENSE.txt), which limits commercial use. The TABPFN-3.5 Model is licensed by Prior Labs GmbH under the TABPFN-3.5 Non-Commercial License. Copyright © Prior Labs GmbH 2026. The included upstream license contains the full attribution and disclaimer terms. This repository presents personal research for review and grants no commercial model or output rights. No project code license has been selected; publication alone does not grant a license to reuse the project code.
