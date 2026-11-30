"""Aggregate metrics and building-cluster uncertainty for HDB evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np


def aggregate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(actual, dtype=np.float64).reshape(-1)
    forecast = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if len(truth) == 0 or len(truth) != len(forecast):
        raise ValueError("actual and predicted values must be non-empty and aligned")
    if not np.isfinite(truth).all() or not np.isfinite(forecast).all() or (truth <= 0).any():
        raise ValueError("actual and predicted values must be finite; actual prices must be positive")
    forecast = np.maximum(forecast, 1.0)
    error = forecast - truth
    absolute = np.abs(error)
    ape = 100.0 * absolute / truth
    centered = truth - np.mean(truth)
    ss_tot = float(np.sum(centered * centered))
    return {
        "rows": len(truth),
        "mae_sgd": float(np.mean(absolute)),
        "rmse_sgd": float(np.sqrt(np.mean(error * error))),
        "mape_percent": float(np.mean(ape)),
        "mdape_percent": float(np.median(ape)),
        "wape_percent": float(100.0 * np.sum(absolute) / np.sum(truth)),
        "r2": float(1.0 - np.sum(error * error) / ss_tot) if ss_tot > 0 else None,
        "ape_percentiles": {
            str(level): float(np.percentile(ape, level))
            for level in (50, 75, 90, 95, 99, 99.9, 100)
        },
        "within_percent": {
            str(level): float(100.0 * np.mean(ape <= level)) for level in (5, 10, 20)
        },
        "above_counts": {
            str(level): int(np.sum(ape > level)) for level in (5, 10, 20)
        },
        "maximum_absolute_error_sgd": float(np.max(absolute)),
    }


def building_cluster_mdape_bootstrap(
    actual: np.ndarray,
    predicted: np.ndarray,
    building_tokens: np.ndarray,
    *,
    seed: int = 10262567324994782447,
    repetitions: int = 2_000,
) -> dict[str, Any]:
    truth = np.asarray(actual, dtype=np.float64).reshape(-1)
    forecast = np.maximum(np.asarray(predicted, dtype=np.float64).reshape(-1), 1.0)
    buildings = np.asarray(building_tokens).reshape(-1)
    if not (len(truth) == len(forecast) == len(buildings)) or len(truth) == 0:
        raise ValueError("actual, predictions, and building tokens must be aligned")
    ape = 100.0 * np.abs(forecast - truth) / truth
    unique, inverse = np.unique(buildings, return_inverse=True)
    groups = [ape[inverse == index] for index in range(len(unique))]
    if not groups:
        raise ValueError("no building clusters available")
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=np.float64)
    for repetition in range(repetitions):
        selected = rng.integers(0, len(groups), size=len(groups))
        estimates[repetition] = float(np.median(np.concatenate([groups[i] for i in selected])))
    return {
        "method": "nonparametric_building_cluster_bootstrap",
        "clusters": len(unique),
        "repetitions": repetitions,
        "seed": seed,
        "ci95": [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))],
        "standard_error": float(np.std(estimates, ddof=1)),
    }
