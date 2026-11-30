"""Run the official TabPFN 3.5 c10000 with conservative as-of RPI inputs.

Original files and protected predictions are immutable. This run has a distinct
output directory and prediction identifier. The 2026 test is never loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import run_singapore_hdb_screen as base  # noqa: E402
from scripts import run_singapore_hdb_tabpfn_ablation as ablation  # noqa: E402
from scripts import run_singapore_hdb_tabpfn_historical_features as historical  # noqa: E402
from scripts import run_singapore_hdb_tabpfn_rpi_normalized_price_features as frozen  # noqa: E402
from scripts import run_singapore_hdb_rpi_context_scaling_20261024 as scaling  # noqa: E402
from tabular_fm_housing_poc.model import CHECKPOINT_SHA256  # noqa: E402
from tabular_fm_housing_poc.research_registry import file_sha256  # noqa: E402

OUT = ROOT / "artifacts/singapore_hdb_pit_c10000_20261027"
RESULT = OUT / "corrected_c10000.json"
ORIGINAL = ROOT / "artifacts/singapore_hdb_rpi_context_scaling_20261024/c10000-full-experimental-aotriton.json"
ATTEMPT = "hdb-sg-pit-conservative-rpi-c10000-s20261020-20261027-r1"


class ConservativeAsOfBuilder(frozen.RPINormalizedPriceFeatureBuilder):
    """Use a quarter's actual RPI only from the second subsequent quarter.

    The source has only month precision. A q-1 index is not assumed to have
    appeared at the first day of the query quarter. For q-1 reference sales,
    extrapolate one quarter from q-2/q-3, both already published. This also
    applies when constructing historical training features at their own origin.
    """

    def _asof_normalized(self, history, stop: int, cutoff: int, selected=None):
        if history is None or stop == 0:
            return np.asarray([], dtype=np.float64)
        positions = np.arange(stop, dtype=np.int64) if selected is None else selected
        sale_quarters = frozen._quarter_from_month_code(history.months[:stop][positions])
        origin_quarter = int(frozen._quarter_from_month_code(np.asarray([cutoff]))[0])
        rpi = np.empty(len(sale_quarters), dtype=float)
        for n, sale_q in enumerate(sale_quarters):
            sale_q = int(sale_q)
            if sale_q <= origin_quarter - 2:
                rpi[n] = self.rpi_series[sale_q]
            elif sale_q in (origin_quarter - 1, origin_quarter):
                latest = self.rpi_series[origin_quarter - 2]
                older = self.rpi_series[origin_quarter - 3]
                steps = sale_q - (origin_quarter - 2)
                rpi[n] = latest * np.exp(steps * np.clip(np.log(latest / older), -0.03, 0.03))
            else:
                raise RuntimeError("future quarter historical sale")
        return history.unit_price[:stop][positions] / rpi

    def transform(self, indices: np.ndarray):
        requested = np.asarray(indices, dtype=np.int64)
        base_frame, audit = self.base_builder.transform(requested)
        values = {name: base_frame[name].to_numpy(dtype=float).copy() for name in (
            "prior_building_transactions_log1p", "prior_town_type_transactions_12m_log1p",
            "local_market_condition_score",
        )}
        for name in frozen.NORMALIZED_PRICE_FEATURES:
            values[name] = np.full(len(requested), np.nan)
        correction_refs = 0
        correction_rows = 0
        for output, raw_index in enumerate(requested):
            index = int(raw_index)
            cutoff = int(self.months[index])
            q = int(frozen._quarter_from_month_code(np.asarray([cutoff]))[0])
            building = self.base_builder._building.get((
                bytes(self.arrays["building_token"][index]), int(self.arrays["flat_type"][index])
            ))
            bstop = self.base_builder._prefix_stop(building, cutoff)
            if bstop:
                normalized = self._asof_normalized(building, bstop, cutoff)
                values[frozen.NORMALIZED_PRICE_FEATURES[0]][output] = float(np.median(normalized))
            town = self.base_builder._town_type.get((
                int(self.arrays["town"][index]), int(self.arrays["flat_type"][index])
            ))
            tstop = self.base_builder._prefix_stop(town, cutoff)
            if tstop:
                normalized = self._asof_normalized(town, tstop, cutoff)
                values[frozen.NORMALIZED_PRICE_FEATURES[1]][output] = float(np.median(normalized))
                distance = np.abs(np.log(town.area[:tstop]) - np.log(float(self.arrays["floor_area_sqm"][index])))
                take = min(10, tstop)
                nearest = np.argpartition(distance, take - 1)[:take]
                values[frozen.NORMALIZED_PRICE_FEATURES[2]][output] = float(
                    np.median(self._asof_normalized(town, tstop, cutoff, nearest))
                )
                prior_q = frozen._quarter_from_month_code(town.months[:tstop])
                n = int(np.count_nonzero(prior_q == q - 1))
                correction_refs += n
                correction_rows += int(n > 0)
        frame = pd.DataFrame(values, index=requested).loc[:, list(frozen.ADDED_FEATURES)]
        return frame, {**audit, "rpi_policy": "q-2 actual at query origin; q-1 sale index extrapolated from q-3 and q-2",
                       "prior_quarter_town_reference_count": correction_refs,
                       "rows_with_prior_quarter_town_reference": correction_rows}


def main() -> int:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL") != "1":
        raise RuntimeError("frozen c10000 used experimental AOTriton")
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    arrays, metadata, receipt, validation, contexts, manifest = scaling.prepare(10000)
    if manifest["context_membership_sha256"] != original["context_membership_sha256"]:
        raise RuntimeError("original context membership differs")
    if file_sha256(ROOT / "data/cache/tabpfn/tabpfn-v3.5-20260909.safetensors") != CHECKPOINT_SHA256:
        raise RuntimeError("official checkpoint differs")
    actual = arrays["resale_price_sgd"][validation].astype(float)
    tokens = arrays["row_token"][validation]
    reference = historical._load_result_predictions(ORIGINAL, actual, tokens)
    builder = ConservativeAsOfBuilder(arrays, rpi_series=base._rpi_series())
    historical.PRIVATE_RESULTS = base.RAW / "private_results/singapore_hdb_pit_c10000_20261027"
    old_frame_rpi = base._frame_rpi
    def asof_training_rpi(frame, *, forecast):
        values = old_frame_rpi(frame, forecast=forecast)
        if not forecast:
            quarter = frame["registration_year"].to_numpy(dtype=int) * 4 + (frame["registration_month"].to_numpy(dtype=int) - 1) // 3
            q4_2023 = quarter == 2023 * 4 + 3
            # Earliest query origin is 2024-01-01: 2023 Q4 final RPI was
            # published on 2024-01-25, so normalize Q4 labels using the
            # frozen q-3/q-2 forecast for all four 2024 evaluation quarters.
            if np.any(q4_2023):
                values[q4_2023] = base._forecast_rpi(base._rpi_series(), 2023 * 4 + 3)
        return values
    base._frame_rpi = asof_training_rpi
    started = time.perf_counter()
    try:
        with scaling.exclusive_gpu():
            device = scaling.device_preflight()
            predicted, peak, support, context_hash, audit, inference = historical._predict(
                arrays, metadata, receipt, validation, builder, frozen.ADDED_FEATURES, 10000
            )
    finally:
        base._frame_rpi = old_frame_rpi
    metrics = base._metrics(actual, predicted)
    paired_mape = ablation._paired_effect(actual, predicted, reference, arrays["building_token"][validation], attempt_id=ATTEMPT)
    protected_path, protected_sha = historical._protect_predictions(ATTEMPT, actual, predicted, tokens)
    report = {
        "schema": "tabpfn4re.hdb-pit-c10000-result.v1", "status": "completed", "attempt_id": ATTEMPT,
        "original_result_sha256": file_sha256(ORIGINAL), "original_prediction_sha256": original["prediction_sha256"],
        "projection_sha256": receipt["development_projection"]["protected_sha256"],
        "checkpoint_sha256": CHECKPOINT_SHA256, "features": list(frozen.FEATURES),
        "context_membership_sha256": context_hash, "context_rows_by_type": support,
        "seed": frozen.SEED, "estimators": 8, "backend": "ROCm experimental AOTriton",
        "corrections": ["q and q-1 historical-sale RPI extrapolated from q-2/q-3 at each feature row origin",
                        "2023 Q4 training target normalized by as-of forecast because 2024-01-01 precedes final release"],
        "conservative_assumptions": ["first day of registration month is the prediction origin",
                                     "q-1 final RPI never assumed published, even when a later month may have it"],
        "historical_feature_audit": audit, "inference": inference, "metrics": metrics,
        "paired_mape_vs_original": paired_mape, "runtime_seconds": time.perf_counter() - started,
        "peak_gpu_allocated_bytes": peak, "device": device,
        "prediction_sha256": hashlib.sha256(np.asarray(predicted, dtype=np.float64).tobytes()).hexdigest(),
        "protected_prediction_path": str(protected_path), "protected_prediction_sha256": protected_sha,
        "protected_2026_test_used": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "metrics": metrics, "paired": paired_mape}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
