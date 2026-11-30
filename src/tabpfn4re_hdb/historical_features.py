"""Strictly prior transaction features for retrospective Singapore HDB research."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

HISTORICAL_MARKET_FEATURES = (
    "lagged_rpi_level_q2",
    "lagged_rpi_log_momentum_q3_q2",
    "prior_building_unit_price_median_sgd_sqm",
    "prior_building_transactions_log1p",
    "prior_town_type_unit_price_median_sgd_sqm",
    "prior_town_type_transactions_12m_log1p",
    "prior_town_type_unit_price_log_momentum_12m",
    "prior_size_adjusted_comparable_price_sgd",
    "local_market_condition_score",
    "lease_age_balance",
    "lease_age_product_million_months2",
)

RPI_FEATURES = HISTORICAL_MARKET_FEATURES[:2]
PRIOR_TRANSACTION_FEATURES = HISTORICAL_MARKET_FEATURES[2:9]
INTERACTION_FEATURES = HISTORICAL_MARKET_FEATURES[9:]


@dataclass(frozen=True)
class _History:
    months: np.ndarray
    unit_price: np.ndarray
    area: np.ndarray


def _month_code(year: np.ndarray, month: np.ndarray) -> np.ndarray:
    return year.astype(np.int32) * 12 + month.astype(np.int32) - 1


def _quarter_code(year: int, month: int) -> int:
    return year * 4 + (month - 1) // 3


class HDBStrictPriorFeatureBuilder:
    """Build target-history features without same-month or validation labels."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        *,
        rpi_series: dict[int, float],
    ) -> None:
        self.arrays = arrays
        self.rpi_series = dict(rpi_series)
        self.months = _month_code(
            arrays["registration_year"], arrays["registration_month"]
        )
        # Include earlier rows from the rolling evaluation year as history.
        # Prefix cutoffs below keep each query isolated from same-month and
        # future query labels; model contexts still select role-0 only.
        eligible = np.flatnonzero(
            np.isin(arrays["role"], (0, 2))
            & np.isfinite(arrays["resale_price_sgd"])
            & (arrays["resale_price_sgd"] > 0)
            & np.isfinite(arrays["floor_area_sqm"])
            & (arrays["floor_area_sqm"] > 0)
        )
        order = np.lexsort((arrays["row_token"][eligible], self.months[eligible]))
        self.training_rows = eligible[order]
        self._building = self._group_histories(
            lambda index: (
                bytes(arrays["building_token"][index]),
                int(arrays["flat_type"][index]),
            )
        )
        self._town_type = self._group_histories(
            lambda index: (
                int(arrays["town"][index]),
                int(arrays["flat_type"][index]),
            )
        )
        self._town_cache: dict[tuple[tuple[int, int], int], dict[str, float]] = {}

    def _group_histories(self, key_function: Any) -> dict[Any, _History]:
        grouped: dict[Any, tuple[list[int], list[float], list[float]]] = {}
        for index in self.training_rows:
            key = key_function(int(index))
            values = grouped.setdefault(key, ([], [], []))
            area = float(self.arrays["floor_area_sqm"][index])
            values[0].append(int(self.months[index]))
            values[1].append(float(self.arrays["resale_price_sgd"][index]) / area)
            values[2].append(area)
        return {
            key: _History(
                months=np.asarray(values[0], dtype=np.int32),
                unit_price=np.asarray(values[1], dtype=np.float64),
                area=np.asarray(values[2], dtype=np.float64),
            )
            for key, values in grouped.items()
        }

    @staticmethod
    def _prefix_stop(history: _History | None, cutoff: int) -> int:
        if history is None:
            return 0
        return int(np.searchsorted(history.months, cutoff, side="left"))

    def _town_statistics(self, key: tuple[int, int], cutoff: int) -> dict[str, float]:
        cache_key = (key, cutoff)
        if cache_key in self._town_cache:
            return self._town_cache[cache_key]
        history = self._town_type.get(key)
        stop = self._prefix_stop(history, cutoff)
        if history is None or stop == 0:
            result = {
                "median": float("nan"),
                "volume_log1p": 0.0,
                "momentum": float("nan"),
                "condition": float("nan"),
            }
            self._town_cache[cache_key] = result
            return result
        months = history.months[:stop]
        values = history.unit_price[:stop]
        recent_start = int(np.searchsorted(months, cutoff - 12, side="left"))
        prior_start = int(np.searchsorted(months, cutoff - 24, side="left"))
        recent = values[recent_start:stop]
        previous = values[prior_start:recent_start]
        momentum = float("nan")
        if len(recent) >= 5 and len(previous) >= 5:
            momentum = float(np.log(np.median(recent) / np.median(previous)))
        monthly_medians: list[float] = []
        for value in np.unique(months):
            monthly_medians.append(float(np.median(values[months == value])))
        condition = float("nan")
        if len(monthly_medians) >= 6 and len(recent) >= 5:
            center = float(np.median(recent))
            comparison = np.asarray(monthly_medians, dtype=float)
            condition = float(
                (np.sum(comparison < center) + 0.5 * np.sum(comparison == center))
                / len(comparison)
            )
        result = {
            "median": float(np.median(values)),
            "volume_log1p": float(np.log1p(len(recent))),
            "momentum": momentum,
            "condition": condition,
        }
        self._town_cache[cache_key] = result
        return result

    def _rpi_features(self, index: int) -> tuple[float, float]:
        quarter = _quarter_code(
            int(self.arrays["registration_year"][index]),
            int(self.arrays["registration_month"][index]),
        )
        older = float(self.rpi_series[quarter - 3])
        latest_permitted = float(self.rpi_series[quarter - 2])
        return latest_permitted, float(np.log(latest_permitted / older))

    def transform(self, indices: np.ndarray) -> tuple[pd.DataFrame, dict[str, Any]]:
        requested = np.asarray(indices, dtype=np.int64)
        values = {name: np.empty(len(requested), dtype=float) for name in HISTORICAL_MARKET_FEATURES}
        maximum_history_month_delta = -1
        for output, index_value in enumerate(requested):
            index = int(index_value)
            cutoff = int(self.months[index])
            building_key = (
                bytes(self.arrays["building_token"][index]),
                int(self.arrays["flat_type"][index]),
            )
            town_key = (
                int(self.arrays["town"][index]),
                int(self.arrays["flat_type"][index]),
            )
            building = self._building.get(building_key)
            building_stop = self._prefix_stop(building, cutoff)
            values["prior_building_unit_price_median_sgd_sqm"][output] = (
                float(np.median(building.unit_price[:building_stop]))
                if building is not None and building_stop
                else float("nan")
            )
            values["prior_building_transactions_log1p"][output] = float(
                np.log1p(building_stop)
            )
            town = self._town_type.get(town_key)
            town_stop = self._prefix_stop(town, cutoff)
            town_stats = self._town_statistics(town_key, cutoff)
            values["prior_town_type_unit_price_median_sgd_sqm"][output] = town_stats[
                "median"
            ]
            values["prior_town_type_transactions_12m_log1p"][output] = town_stats[
                "volume_log1p"
            ]
            values["prior_town_type_unit_price_log_momentum_12m"][output] = (
                town_stats["momentum"]
            )
            values["local_market_condition_score"][output] = town_stats["condition"]
            comparable = float("nan")
            if town is not None and town_stop:
                log_distance = np.abs(
                    np.log(town.area[:town_stop])
                    - np.log(float(self.arrays["floor_area_sqm"][index]))
                )
                take = min(10, town_stop)
                nearest = np.argpartition(log_distance, take - 1)[:take]
                comparable = float(
                    np.median(town.unit_price[:town_stop][nearest])
                    * float(self.arrays["floor_area_sqm"][index])
                )
            values["prior_size_adjusted_comparable_price_sgd"][output] = comparable
            rpi_level, rpi_momentum = self._rpi_features(index)
            values["lagged_rpi_level_q2"][output] = rpi_level
            values["lagged_rpi_log_momentum_q3_q2"][output] = rpi_momentum
            age = float(self.arrays["building_age_months"][index])
            remaining = float(self.arrays["remaining_lease_months"][index])
            total = age + remaining
            values["lease_age_balance"][output] = (
                (remaining - age) / total if total > 0 else float("nan")
            )
            values["lease_age_product_million_months2"][output] = (
                age * remaining / 1_000_000.0
            )
            if building is not None and building_stop:
                maximum_history_month_delta = max(
                    maximum_history_month_delta,
                    int(np.max(building.months[:building_stop]) - cutoff),
                )
            if town is not None and town_stop:
                maximum_history_month_delta = max(
                    maximum_history_month_delta,
                    int(np.max(town.months[:town_stop]) - cutoff),
                )
        frame = pd.DataFrame(values, index=requested)
        audit = {
            "history_source_rows": len(self.training_rows),
            "history_source_roles": [0, 2],
            "requested_rows": len(requested),
            "same_month_labels_excluded": True,
            "validation_labels_used": False,
            "maximum_history_month_minus_query_month": maximum_history_month_delta,
            "missing_counts": {
                column: int(frame[column].isna().sum()) for column in frame.columns
            },
            "local_market_condition_observed_range": [
                float(frame["local_market_condition_score"].min()),
                float(frame["local_market_condition_score"].max()),
            ],
        }
        if maximum_history_month_delta > -1:
            raise RuntimeError("historical feature builder admitted same-month or future labels")
        return frame, audit
