"""Aggregate-only TabPFN 3.5 retrospective benchmark for Singapore HDB resale."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .context import flat_type_contexts
from .download_model import MODEL_REVISION
from .historical_features import HDBStrictPriorFeatureBuilder, PRIOR_TRANSACTION_FEATURES
from .input_data import load_training_and_query, sha256_file
from .metrics import aggregate_metrics, building_cluster_mdape_bootstrap
from .model import (
    DEFAULT_CHECKPOINT_INTERVAL_BATCHES,
    DEFAULT_FIT_MODE,
    DEFAULT_KEEP_CACHE_ON_DEVICE,
    DEFAULT_KV_CACHE_PRECISION,
    DEFAULT_MEMORY_SAVING_MODE,
    DEFAULT_N_ESTIMATORS,
    DEFAULT_RANDOM_STATE,
    EXPECTED_CHECKPOINT_SHA256,
    FEATURES,
    predict_specialist,
)

PROTOCOL_ID = "hdb-tabpfn35-2026-benchmark-v2"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_JSON = PROJECT_ROOT / "protocols/hdb_tabpfn35_2026_benchmark_v2.json"
PROTOCOL_MARKDOWN = PROJECT_ROOT / "protocols/hdb_tabpfn35_2026_benchmark_v2.md"
HDB_DATASET_ID = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
RPI_DATASET_ID = "d_14f63e595975691e7c24a27ae4c07c79"
ROWS_PER_TYPE = 500
BOOTSTRAP_REPETITIONS = 2_000
BOOTSTRAP_SEED = 10262567324994782447
MAX_PREDICTION_BATCH_ROWS = 64


def _load_locked_protocol() -> dict[str, Any]:
    """Verify the candidate and source code lock before opening any data."""
    lock = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    if lock.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("protocol id differs from the runner")
    if lock.get("protocol_markdown_sha256") != sha256_file(PROTOCOL_MARKDOWN):
        raise RuntimeError("human-readable protocol changed after freeze")
    locked_code = lock.get("code_sha256")
    if not isinstance(locked_code, dict) or not locked_code:
        raise RuntimeError("protocol has no source-code hash lock")
    for relative_path, expected in locked_code.items():
        path = PROJECT_ROOT / relative_path
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"frozen source-code hash differs: {relative_path}")
    if (
        lock.get("evaluation_period") != "2026-01:2026-10"
        or lock.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
        or lock.get("checkpoint_revision") != MODEL_REVISION
        or lock.get("context_rows_per_type") != ROWS_PER_TYPE
        or lock.get("seed") != DEFAULT_RANDOM_STATE
        or lock.get("prediction_batch_rows") != MAX_PREDICTION_BATCH_ROWS
        or lock.get("checkpoint_interval_batches")
        != DEFAULT_CHECKPOINT_INTERVAL_BATCHES
        or lock.get("fit_mode") != DEFAULT_FIT_MODE
        or lock.get("keep_cache_on_device") != DEFAULT_KEEP_CACHE_ON_DEVICE
        or lock.get("kv_cache_precision") != DEFAULT_KV_CACHE_PRECISION
        or lock.get("memory_saving_mode") != DEFAULT_MEMORY_SAVING_MODE
        or lock.get("n_estimators") != DEFAULT_N_ESTIMATORS
        or lock.get("bootstrap", {}).get("repetitions") != BOOTSTRAP_REPETITIONS
        or lock.get("bootstrap", {}).get("seed") != BOOTSTRAP_SEED
        or lock.get("dataset_ids")
        != {"hdb_resale": HDB_DATASET_ID, "hdb_rpi": RPI_DATASET_ID}
        or lock.get("features") != list(FEATURES)
    ):
        raise RuntimeError("runner configuration differs from the frozen protocol")
    return lock


def _quarter_code(year: int, month: int) -> int:
    return year * 4 + (month - 1) // 3


def _index_sha256(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def _resume_signature(
    *,
    protocol_lock: dict[str, Any],
    source_sha256: str,
    rpi_sha256: str,
    flat_type: int,
    context_indices: np.ndarray,
    query_indices: np.ndarray,
) -> str:
    payload = {
        "protocol_id": PROTOCOL_ID,
        "code_sha256": protocol_lock["code_sha256"],
        "source_sha256": source_sha256,
        "rpi_sha256": rpi_sha256,
        "checkpoint_sha256": protocol_lock["checkpoint_sha256"],
        "fit_mode": DEFAULT_FIT_MODE,
        "keep_cache_on_device": DEFAULT_KEEP_CACHE_ON_DEVICE,
        "kv_cache_precision": DEFAULT_KV_CACHE_PRECISION,
        "memory_saving_mode": DEFAULT_MEMORY_SAVING_MODE,
        "n_estimators": DEFAULT_N_ESTIMATORS,
        "seed": DEFAULT_RANDOM_STATE,
        "flat_type": int(flat_type),
        "context_indices_sha256": _index_sha256(context_indices),
        "query_indices_sha256": _index_sha256(query_indices),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_rpi(path: str | Path) -> tuple[dict[int, float], str]:
    """Read the official HDB quarterly RPI file without emitting its rows."""
    values: dict[int, float] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != ("quarter", "index"):
            raise ValueError("RPI CSV must contain exactly: quarter,index")
        for row in reader:
            period = str(row["quarter"] or "").strip()
            try:
                year_text, quarter_text = period.split("-Q", maxsplit=1)
                year, quarter = int(year_text), int(quarter_text)
                value = float(row["index"])
            except (ValueError, TypeError) as exc:
                raise ValueError("invalid quarter or index in RPI CSV") from exc
            if quarter not in (1, 2, 3, 4) or not np.isfinite(value) or value <= 0:
                raise ValueError("invalid quarter or non-positive RPI index")
            code = year * 4 + quarter - 1
            if code in values:
                raise ValueError("duplicate quarter in RPI CSV")
            values[code] = value
    if not values:
        raise ValueError("RPI CSV has no records")
    return values, sha256_file(path)


def _rpi_value(series: dict[int, float], year: int, month: int, *, forecast: bool) -> float:
    quarter = _quarter_code(year, month)
    if not forecast:
        return float(series[quarter])
    older = float(series[quarter - 3])
    latest_permitted = float(series[quarter - 2])
    quarterly_change = float(np.clip(np.log(latest_permitted / older), -0.03, 0.03))
    return latest_permitted * float(np.exp(2.0 * quarterly_change))


def _feature_frame(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    history: HDBStrictPriorFeatureBuilder,
) -> pd.DataFrame:
    requested = np.asarray(indices, dtype=np.int64)
    frame = pd.DataFrame(
        {
            "town": arrays["town"][requested],
            "building_token": arrays["building_token"][requested],
            "storey_midpoint": arrays["storey_midpoint"][requested],
            "floor_area_sqm": arrays["floor_area_sqm"][requested],
            "flat_model": arrays["flat_model"][requested],
            "lease_commence_year": arrays["lease_commence_year"][requested],
            "building_age_months": arrays["building_age_months"][requested],
            "registration_year": arrays["registration_year"][requested],
            "registration_month": arrays["registration_month"][requested],
        },
        index=requested,
    )
    historical, _ = history.transform(requested)
    for column in PRIOR_TRANSACTION_FEATURES:
        frame[column] = historical[column]
    if tuple(frame.columns) != FEATURES:
        raise RuntimeError("constructed feature order differs from frozen schema")
    return frame


def _prior_comparable_baseline(
    frame: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    contexts: dict[int, np.ndarray],
) -> np.ndarray:
    """Prior-only comparable price with a predeclared flat-type median fallback."""
    result = frame["prior_size_adjusted_comparable_price_sgd"].to_numpy(
        dtype=float, copy=True
    )
    missing = ~np.isfinite(result) | (result <= 0)
    building = (
        frame["prior_building_unit_price_median_sgd_sqm"].to_numpy(dtype=float)
        * frame["floor_area_sqm"].to_numpy(dtype=float)
    )
    use_building = missing & np.isfinite(building) & (building > 0)
    result[use_building] = building[use_building]
    missing = ~np.isfinite(result) | (result <= 0)
    town = (
        frame["prior_town_type_unit_price_median_sgd_sqm"].to_numpy(dtype=float)
        * frame["floor_area_sqm"].to_numpy(dtype=float)
    )
    use_town = missing & np.isfinite(town) & (town > 0)
    result[use_town] = town[use_town]
    missing = ~np.isfinite(result) | (result <= 0)
    for flat_type in np.unique(arrays["flat_type"][np.asarray(indices, dtype=np.int64)]):
        positions = np.flatnonzero(
            missing
            & (arrays["flat_type"][np.asarray(indices, dtype=np.int64)] == flat_type)
        )
        context = contexts.get(int(flat_type), np.empty(0, dtype=np.int64))
        if len(positions) and len(context):
            result[positions] = float(np.median(arrays["resale_price_sgd"][context]))
    if not np.isfinite(result).all() or (result <= 0).any():
        raise RuntimeError("prior-comparable baseline could not cover every query")
    return result


def run_evaluation(
    *,
    source_csv: str | Path,
    rpi_csv: str | Path,
    evaluation_period: str,
    checkpoint_path: str | Path,
    output_json: str | Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Fit once, score the full locked month, and write aggregate-only evidence."""
    run_started = time.perf_counter()
    if Path(output_json).exists():
        raise FileExistsError("refusing to replace an existing evaluation result")
    protocol_lock = _load_locked_protocol()
    if evaluation_period != protocol_lock["evaluation_period"]:
        raise ValueError("this frozen protocol evaluates January through October 2026 only")
    if sha256_file(checkpoint_path) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("TabPFN 3.5 checkpoint hash differs from the frozen model")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    acquisition_manifest_path = Path(source_csv).resolve().parent / "download_manifest.json"
    acquisition_manifest = json.loads(acquisition_manifest_path.read_text(encoding="utf-8"))
    acquired_files = acquisition_manifest.get("files", {})
    for path, key in (
        (Path(source_csv), "hdb_resale_snapshot.csv"),
        (Path(rpi_csv), "hdb_rpi_snapshot.csv"),
    ):
        receipt = acquired_files.get(key, {})
        if (
            path.name != key
            or receipt.get("dataset_id")
            != {"hdb_resale_snapshot.csv": HDB_DATASET_ID, "hdb_rpi_snapshot.csv": RPI_DATASET_ID}[key]
            or receipt.get("sha256") != sha256_file(path)
        ):
            raise RuntimeError("input files do not match the official download manifest")
    for path, lock_key in (
        (Path(source_csv), "hdb_snapshot_sha256"),
        (Path(rpi_csv), "rpi_snapshot_sha256"),
    ):
        if sha256_file(path) != protocol_lock.get(lock_key):
            raise RuntimeError("source snapshot differs from the locked benchmark vintage")
    arrays, metadata, source_hashes = load_training_and_query(
        source_csv,
        source_csv,
        evaluation_period=evaluation_period,
    )
    rpi_series, rpi_hash = load_rpi(rpi_csv)
    contexts = flat_type_contexts(arrays, rows_per_type=ROWS_PER_TYPE)
    query = np.flatnonzero(arrays["role"] == 2)
    if len(query) != int(metadata["query_rows"]):
        raise RuntimeError("query population differs from the loader receipt")
    if not len(query):
        raise ValueError("the requested month has no eligible HDB rows")

    history = HDBStrictPriorFeatureBuilder(arrays, rpi_series=rpi_series)
    context_indices = np.concatenate([contexts[key] for key in sorted(contexts)])
    features = _feature_frame(
        arrays, np.concatenate((context_indices, query)), history
    )
    training_features = features.loc[context_indices]
    query_features = features.loc[query]
    y_true = arrays["resale_price_sgd"][query].astype(np.float64)
    predicted = np.empty(len(query), dtype=np.float64)
    support: dict[str, int] = {}
    resume_dir = Path(output_json).resolve().parent / ".partial" / PROTOCOL_ID
    for flat_type in sorted(set(arrays["flat_type"][query].astype(int).tolist())):
        context = contexts.get(flat_type)
        if context is None or not len(context):
            raise RuntimeError(f"no frozen context for flat type code {flat_type}")
        query_positions = np.flatnonzero(arrays["flat_type"][query] == flat_type)
        query_indices = query[query_positions]
        train_frame = training_features.loc[context]
        query_frame = query_features.loc[query_indices]
        train_rpi = np.asarray(
            [
                _rpi_value(
                    rpi_series,
                    int(arrays["registration_year"][index]),
                    int(arrays["registration_month"][index]),
                    forecast=False,
                )
                for index in context
            ],
            dtype=np.float64,
        )
        target = (
            arrays["resale_price_sgd"][context].astype(np.float64)
            / arrays["floor_area_sqm"][context].astype(np.float64)
            / train_rpi
        )
        log_target = np.log1p(target)
        resume_path = resume_dir / f"flat_type_{flat_type}.npz"
        resume_signature = _resume_signature(
            protocol_lock=protocol_lock,
            source_sha256=source_hashes["source_snapshot_sha256"],
            rpi_sha256=rpi_hash,
            flat_type=flat_type,
            context_indices=context,
            query_indices=query_indices,
        )
        log_prediction = predict_specialist(
            train_frame,
            log_target,
            query_frame,
            checkpoint_path=checkpoint_path,
            device=device,
            random_state=DEFAULT_RANDOM_STATE,
            batch_rows=MAX_PREDICTION_BATCH_ROWS,
            resume_path=resume_path,
            resume_signature=resume_signature,
            checkpoint_interval_batches=DEFAULT_CHECKPOINT_INTERVAL_BATCHES,
            progress_label=f"flat_type={flat_type}",
            fit_mode=DEFAULT_FIT_MODE,
            memory_saving_mode=DEFAULT_MEMORY_SAVING_MODE,
        )
        query_rpi = np.asarray(
            [
                _rpi_value(
                    rpi_series,
                    int(arrays["registration_year"][index]),
                    int(arrays["registration_month"][index]),
                    forecast=True,
                )
                for index in query_indices
            ],
            dtype=np.float64,
        )
        predicted[query_positions] = (
            np.expm1(log_prediction)
            * arrays["floor_area_sqm"][query_indices].astype(np.float64)
            * query_rpi
        )
        support[str(flat_type)] = len(context)

    baseline = _prior_comparable_baseline(
        query_features, arrays, query, contexts
    )
    model_metrics = aggregate_metrics(y_true, predicted)
    baseline_metrics = aggregate_metrics(y_true, baseline)
    query_years = arrays["registration_year"][query]
    query_months = arrays["registration_month"][query]
    monthly_metrics: dict[str, Any] = {}
    for month_code in sorted(set(zip(query_years.tolist(), query_months.tolist()))):
        year, month = int(month_code[0]), int(month_code[1])
        month_mask = (query_years == year) & (query_months == month)
        month_key = f"{year:04d}-{month:02d}"
        monthly_metrics[month_key] = {
            "rows": int(month_mask.sum()),
            "tabpfn35": aggregate_metrics(y_true[month_mask], predicted[month_mask]),
            "prior_comparable_baseline": aggregate_metrics(y_true[month_mask], baseline[month_mask]),
        }
    bootstrap = building_cluster_mdape_bootstrap(
        y_true,
        predicted,
        arrays["building_token"][query],
        seed=BOOTSTRAP_SEED,
        repetitions=BOOTSTRAP_REPETITIONS,
    )
    result = {
        "status": "local_evaluation_result_not_cleared_for_external_release",
        "evaluation_designation": "retrospective_benchmark_on_previously_examined_2026_cohort",
        "independent_unseen_test_claim": False,
        "model_license": "TABPFN-3.5 License v1.0; commercial use requires separate permission",
        "protocol_id": PROTOCOL_ID,
        "protocol_json_sha256": sha256_file(PROTOCOL_JSON),
        "protocol_markdown_sha256": sha256_file(PROTOCOL_MARKDOWN),
        "code_sha256": protocol_lock["code_sha256"],
        "task": "retrospective_prediction_of_registered_hdb_resale_price",
        "evaluation_period": evaluation_period,
        "evaluation_rows_by_month": metadata["query_rows_by_month"],
        "snapshot_sha256": source_hashes["source_snapshot_sha256"],
        "rpi_snapshot_sha256": rpi_hash,
        "download_manifest_sha256": sha256_file(acquisition_manifest_path),
        "download_retrieved_at_utc": acquisition_manifest.get("retrieved_at_utc"),
        "dataset_ids": {"hdb_resale": HDB_DATASET_ID, "hdb_rpi": RPI_DATASET_ID},
        "training_rows_2017_2025": int(metadata["training_rows"]),
        "evaluation_rows": int(metadata["query_rows"]),
        "model": {
            "family": "official_pretrained_tabpfn_3_5_regressor",
            "repository_revision": MODEL_REVISION,
            "package_version": importlib.metadata.version("tabpfn"),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "expected_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "seed": DEFAULT_RANDOM_STATE,
            "one_specialist_per_flat_type": True,
            "context_rows_per_type_max": ROWS_PER_TYPE,
            "context_rows_by_flat_type_code": support,
            "prediction_batch_rows": MAX_PREDICTION_BATCH_ROWS,
            "resume_checkpoint_interval_batches": DEFAULT_CHECKPOINT_INTERVAL_BATCHES,
            "fit_mode": DEFAULT_FIT_MODE,
            "keep_cache_on_device": DEFAULT_KEEP_CACHE_ON_DEVICE,
            "kv_cache_precision": DEFAULT_KV_CACHE_PRECISION,
            "memory_saving_mode": DEFAULT_MEMORY_SAVING_MODE,
            "n_estimators": DEFAULT_N_ESTIMATORS,
            "features": list(FEATURES),
            "strictly_prior_transaction_features": list(PRIOR_TRANSACTION_FEATURES),
        },
        "metrics": {
            "tabpfn35": model_metrics,
            "prior_comparable_baseline": baseline_metrics,
            "tabpfn35_mdape_building_cluster_bootstrap_95pct_ci": bootstrap["ci95"],
            "by_month": monthly_metrics,
        },
        "prediction_sha256": hashlib.sha256(predicted.astype("<f8").tobytes()).hexdigest(),
        "baseline_prediction_sha256": hashlib.sha256(baseline.astype("<f8").tobytes()).hexdigest(),
        "runtime_environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "tabpfn": importlib.metadata.version("tabpfn"),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "requested_device": device,
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if device == "cuda" and torch.cuda.is_available()
                else None
            ),
        },
        "data_handling": {
            "raw_rows_emitted": False,
            "aggregate_result_contains_row_predictions": False,
            "local_resume_checkpoints_contain_partial_row_predictions": True,
            "local_resume_checkpoints_gitignored": True,
            "row_tokens_emitted": False,
            "source_rows_filtered_in_memory": True,
            "resume_directory_relative_to_result": f".partial/{PROTOCOL_ID}/",
        },
        "limitations": [
            "Retrospective registered resale prices; this is not a pre-sale appraisal.",
            "Ten months in one calendar year do not establish generalization across years or market regimes.",
            "The HDB snapshots are mutable and do not establish historical first-publication dates.",
            "Public HDB fields omit condition, renovation, view, and party circumstances.",
            "No third-party reproduction has yet been performed.",
            "The 2026 cohort was examined in earlier v2 and v3.5 research; this is not a new untouched holdout.",
            "The simple prior-sales baseline does not establish superiority over tuned XGBoost or other modern models.",
        ],
        "created_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": time.perf_counter() - run_started,
        "peak_gpu_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
        ),
    }
    destination = Path(output_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", required=True, help="fresh official HDB CSV snapshot")
    parser.add_argument("--rpi-csv", required=True, help="official HDB quarterly RPI CSV")
    parser.add_argument(
        "--evaluation-period",
        required=True,
        help="locked period in YYYY-MM:YYYY-MM form (2026-01:2026-10)",
    )
    parser.add_argument("--checkpoint", required=True, help="local TabPFN 3.5 regression checkpoint")
    parser.add_argument("--output", required=True, help="aggregate-only JSON output path")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    result = run_evaluation(
        source_csv=args.source_csv,
        rpi_csv=args.rpi_csv,
        evaluation_period=args.evaluation_period,
        checkpoint_path=args.checkpoint,
        output_json=args.output,
        device=args.device,
    )
    print(json.dumps({"status": result["status"], "metrics": result["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
