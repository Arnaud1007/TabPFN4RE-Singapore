# Reproduction status

## Exact historical model replay

Exact frozen context/query inputs are now included under `data/reproduction_2024/`, with a standalone runner that imports no archive code. See [REPRODUCE_2024.md](REPRODUCE_2024.md). Both complete historical experiments were regenerated with identical MAPE, MdAPE and full prediction SHA-256. The 89-sale replay also passed from a fresh GitHub checkout under an archive-access guard. The executed inference code and input manifests are bound by hashes in each report. No saved model predictions are included in replay inputs. The following raw-source dependency notes describe full feature regeneration from source, which is a separate boundary from rerunning inference on exact final model inputs.

## Available now

The two JSON result records are allowlisted projections of the original completed aggregate artifacts. Original source hashes identify the full files retained in the research archive. The 4.213161% source hash also matches the independent local matched-benchmark summary's recorded source hash, and their full metric dictionaries agree. That cross-check is evidence consistency, not third-party scientific validation.

The original Model A prefit receipt identifies the 89-row population, 17 features, context and projection hashes, and recorded protocol hash. The copied protocol contains the original exploratory-development interpretation. The 4.2% result has 15 features and seven deterministic flat-type specialists. Its correction details and historical-feature audit are preserved in the projected result.

Run `python scripts/verify_results.py` to check package file hashes, both exact stored MAPE values, sample counts, model/checkpoint identity and the archived prefit receipt hash. No dataset rows are processed by this command.

## Feature regeneration from raw sources

The original feature-engineering driver scripts depend on other archive modules, exact split/projection receipts, protected Windows files and historical parent artifacts. They remain in `reference_code/` for inspection. `scripts/export_historical_inputs.py` implements the owner-side extraction of their exact final model inputs, checks the original context/query membership, and verifies dataframe serialization. The supplied input bundles let the portable inference runner reproduce the historical model computation without those archive dependencies; the owner-side extraction script itself still needs the intact archive to regenerate bundles from raw/protected sources.

The source identity audit distinguishes two separate acquisitions: the 16 October quarantined CSV remains untouched; the actual 20 October research snapshot has its own approved source card and matches the acquisition/projection hashes. Exact minimized model inputs from that approved research branch are now supplied at the user's request for private reproduction. November CSVs are a different vintage and are not used in historical replay. The full historical raw source, geocode lookup, protected projection, identity salt, individual saved predictions and model weights are not included.

## Portable execution

`src/tabpfn4re_hdb/` is a standalone implementation with a loader, context selector, strict-prior history features, official 3.5 model adapter, metrics, source/model download scripts and benchmark runner. [RUNNING.md](RUNNING.md) gives complete setup and commands. The included 29 November data vintage is locked by hash. Training contexts use 2017–2025; queries cover January–October 2026. Four estimators and 500 context rows per type differ from the original 2024 settings, so this is a distinct executable benchmark rather than an exact reproduction of the displayed scores. The full portable benchmark has not been scored.

## Interpretation

The 89-sale score followed exposure to development outcomes on a selected cohort. It supports reporting that specific observed experiment, not selecting or advertising a general 2.7% model. The 4,000-sale result is a corrected retrospective development benchmark. Strictly prior registration-month features and conservative RPI lags reduce known leakage mechanisms, but registration dates do not prove historical public availability of every record. Neither experiment establishes future-year accuracy or a validated pre-sale valuation service.
