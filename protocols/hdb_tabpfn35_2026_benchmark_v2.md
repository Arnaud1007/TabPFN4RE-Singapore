# TabPFN 3.5 Singapore HDB retrospective benchmark: v2

Status: fixed for this rerun before any 3.5 evaluation in this package. Inference requires a compatible confirmed usage scope and a successful training-period-only hardware pilot. If execution settings need to change, preserve this protocol and register a new version before scoring.

The v1 preflight stopped before loading any data or model because the protocol filename in the runner was incorrect. Version 2 fixes that path only; no evaluation was run and no score was available.

## Aim and prior exposure

Run the requested official TabPFN 3.5 on the complete eligible January–October 2026 population with a portable, hash-locked evaluator. This population is already examined: earlier local 3.5 research used an older 2026 snapshot, and v2 was just scored on this snapshot. The new run is a retrospective benchmark, not an untouched final test, new independent validation, or a model-selection experiment. Retain the v2 configuration except for the model identity, license, source locks, output naming and safeguard improvements. Do not optimize it using 2026 errors.

## Source and split

- Official HDB resale registrations dataset: `d_8b84c4ee58e3cfc0ece0d773c8ca6abc`.
- Official quarterly HDB RPI dataset: `d_14f63e595975691e7c24a27ae4c07c79`.
- Snapshots acquired 29 November 2026; exact SHA-256 values are locked in the companion JSON. Do not read the older conflicted local CSV.
- Model context pool: eligible 2017–2025 registrations; no 2026 context labels.
- Queries: all eligible registrations in each January–October 2026 month; require all ten months, with no performance-based exclusions.
- Historical transaction features for each row use strictly earlier registration months. Earlier 2026 labels may inform later 2026 features. Same-month and future labels are excluded. Model contexts remain fixed.

## Model configuration

- Official repository `Prior-Labs/tabpfn_3_5`, revision `06bf2ba35c80a92a3b9abb436b99cf49e7a0365e`.
- File `tabpfn-v3.5-20260909.safetensors`, SHA-256 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`.
- Use `ModelVersion.V3_5`. This is neither v2 nor 3.5 Fast. No checkpoint weight updates.
- One specialist per flat type; up to 500 context rows each selected target-blind by round-robin town/year groups. Seed 20261129; four estimators.
- Sixteen features, fixed in companion JSON; categorical levels fitted on training context only.
- `fit_with_cache`, CPU cache offload between predictions, automatic cache precision, memory saving enabled. Up to 64 queries per batch; local recovery checkpoint every 16 batches.
- Context target: log1p(price / floor area / historical-quarter RPI). Query price inversion uses q-3/q-2 RPI, clipping the quarterly log change to ±3% and extrapolating two quarters.

## Baseline, metrics, recovery

Retain the prior same-town/flat-type nearest-size nominal unit-price median baseline, with fixed building, town/type and context median fallbacks. It is a simple reference; no claim against tuned XGBoost is supported.

Primary metrics: MAPE and MdAPE. Also record WAPE, MAE, RMSE, R², error percentiles, per-month aggregates and a building-cluster 95% bootstrap interval for MdAPE (2,000 draws, seed 10262567324994782447). Do not filter or revise the model after scores are seen.

Resume files live only under ignored `results/.partial/hdb-tabpfn35-2026-benchmark-v2/`. Their signatures bind code/protocol, snapshot/checkpoint hashes and context/query indices. Final results contain aggregates only. Do not overwrite earlier results or distribute individual predictions.

## License and interpretation

The TabPFN 3.5 non-commercial license also restricts commercial use of outputs. A compatible confirmed purpose is required before running. External portfolio use has not been cleared. No weights are distributed and no hosting or production permission is claimed.

Use the Singapore Open Data Licence with attribution and its reserved-rights conditions. No raw rows are distributed. The benchmark remains retrospective: registration dates cannot establish original public availability, the source is mutable, property condition is absent, and results in one year of HDB public housing do not establish future or private-housing performance. There is no independent third-party reproduction.
