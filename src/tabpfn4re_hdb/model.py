"""Official TabPFN 3.5 specialist inference for the HDB showcase."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = (
    "town",
    "building_token",
    "storey_midpoint",
    "floor_area_sqm",
    "flat_model",
    "lease_commence_year",
    "building_age_months",
    "registration_year",
    "registration_month",
    "prior_building_unit_price_median_sgd_sqm",
    "prior_building_transactions_log1p",
    "prior_town_type_unit_price_median_sgd_sqm",
    "prior_town_type_transactions_12m_log1p",
    "prior_town_type_unit_price_log_momentum_12m",
    "prior_size_adjusted_comparable_price_sgd",
    "local_market_condition_score",
)
CATEGORICAL_FEATURE_INDICES = (0, 1, 4)
EXPECTED_CHECKPOINT_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
DEFAULT_RANDOM_STATE = 20261129
DEFAULT_PREDICTION_BATCH_ROWS = 64
DEFAULT_CHECKPOINT_INTERVAL_BATCHES = 16
DEFAULT_FIT_MODE = "fit_with_cache"
DEFAULT_KEEP_CACHE_ON_DEVICE = False
DEFAULT_KV_CACHE_PRECISION = "auto"
DEFAULT_MEMORY_SAVING_MODE = True
DEFAULT_N_ESTIMATORS = 4


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_resume_state(
    path: Path, signature: str, predictions: np.ndarray, completed: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            signature=np.asarray(signature),
            completed=np.asarray(completed, dtype=np.int64),
            predictions=predictions[:completed],
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _prepare_frames(
    training: pd.DataFrame, query: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if tuple(training.columns) != FEATURES or tuple(query.columns) != FEATURES:
        raise ValueError("feature columns/order do not match the frozen 16-column schema")
    train = training.copy()
    test = query.copy()
    for name in ("town", "building_token", "flat_model"):
        if isinstance(train[name].dtype, pd.CategoricalDtype):
            categories = train[name].cat.categories
        else:
            categories = pd.Index(train[name].dropna().unique())
        train[name] = pd.Categorical(train[name], categories=categories)
        known = test[name].where(test[name].isin(categories))
        test[name] = pd.Categorical(known, categories=categories)
    for name in FEATURES:
        if name in ("town", "building_token", "flat_model"):
            continue
        train_values = pd.to_numeric(train[name], errors="raise").dropna().to_numpy(dtype=float)
        query_values = pd.to_numeric(test[name], errors="raise").dropna().to_numpy(dtype=float)
        if not np.isfinite(train_values).all() or not np.isfinite(query_values).all():
            raise ValueError(f"non-finite numeric feature: {name}")
        train[name] = pd.to_numeric(train[name], errors="raise")
        test[name] = pd.to_numeric(test[name], errors="raise")
    return train, test


def predict_specialist(
    training: pd.DataFrame,
    log_normalized_target: np.ndarray,
    query: pd.DataFrame,
    *,
    checkpoint_path: str | Path,
    device: str = "cuda",
    random_state: int = DEFAULT_RANDOM_STATE,
    batch_rows: int = DEFAULT_PREDICTION_BATCH_ROWS,
    resume_path: str | Path | None = None,
    resume_signature: str | None = None,
    checkpoint_interval_batches: int = DEFAULT_CHECKPOINT_INTERVAL_BATCHES,
    progress_label: str = "TabPFN",
    fit_mode: str = DEFAULT_FIT_MODE,
    memory_saving_mode: bool = DEFAULT_MEMORY_SAVING_MODE,
) -> np.ndarray:
    """Fit one TabPFN 3.5 specialist with atomic, local-only resume state."""
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"TabPFN 3.5 checkpoint not found: {checkpoint}")
    actual_sha256 = sha256_file(checkpoint)
    if actual_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("checkpoint SHA-256 differs from the pinned TabPFN 3.5 model")
    if batch_rows < 1:
        raise ValueError("batch_rows must be positive")
    if checkpoint_interval_batches < 1:
        raise ValueError("checkpoint interval must be positive")
    if (resume_path is None) != (resume_signature is None):
        raise ValueError("resume path and signature must be supplied together")
    X_train, X_query = _prepare_frames(training, query)
    y_train = np.asarray(log_normalized_target, dtype=np.float64).reshape(-1)
    if len(X_train) != len(y_train) or len(X_train) == 0:
        raise ValueError("training rows and targets must be non-empty and aligned")
    if not np.isfinite(y_train).all():
        raise ValueError("training target contains non-finite values")
    if X_query.empty:
        return np.empty(0, dtype=np.float64)

    output = np.empty(len(X_query), dtype=np.float64)
    completed = 0
    saved_path = Path(resume_path) if resume_path is not None else None
    if saved_path is not None and saved_path.is_file():
        with np.load(saved_path, allow_pickle=False) as saved:
            saved_signature = str(saved["signature"].item())
            saved_completed = int(saved["completed"].item())
            saved_predictions = np.asarray(saved["predictions"], dtype=np.float64)
        if saved_signature != resume_signature:
            raise RuntimeError(f"resume checkpoint does not match this frozen run: {saved_path}")
        if (
            saved_completed < 0
            or saved_completed > len(X_query)
            or saved_predictions.shape != (saved_completed,)
            or not np.isfinite(saved_predictions).all()
        ):
            raise RuntimeError(f"resume checkpoint is malformed: {saved_path}")
        output[:saved_completed] = saved_predictions
        completed = saved_completed
        print(f"{progress_label}: resumed {completed}/{len(X_query)} predictions", flush=True)
        if completed == len(X_query):
            return output

    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    model = TabPFNRegressor.create_default_for_version(
        ModelVersion.V3_5,
        model_path=str(checkpoint),
        categorical_features_indices=list(CATEGORICAL_FEATURE_INDICES),
        device=device,
        fit_mode=fit_mode,
        memory_saving_mode=memory_saving_mode,
        keep_cache_on_device=DEFAULT_KEEP_CACHE_ON_DEVICE,
        kv_cache_precision=DEFAULT_KV_CACHE_PRECISION,
        n_estimators=DEFAULT_N_ESTIMATORS,
        random_state=random_state,
        show_progress_bar=False,
    )
    model.fit(X_train, y_train)
    interval_rows = batch_rows * checkpoint_interval_batches
    for start in range(completed, len(X_query), batch_rows):
        block = X_query.iloc[start : start + batch_rows]
        block_prediction = np.asarray(model.predict(block), dtype=np.float64).reshape(-1)
        if len(block_prediction) != len(block) or not np.isfinite(block_prediction).all():
            raise ValueError("TabPFN produced non-finite or misaligned batch predictions")
        end = start + len(block)
        output[start:end] = block_prediction
        if saved_path is not None and (end % interval_rows == 0 or end == len(X_query)):
            _save_resume_state(saved_path, str(resume_signature), output, end)
            print(f"{progress_label}: {end}/{len(X_query)} predictions saved", flush=True)
    del model
    if len(output) != len(X_query) or not np.isfinite(output).all():
        raise ValueError("TabPFN produced non-finite or misaligned predictions")
    return output
