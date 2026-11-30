"""Minimal Q1 RPI repair for the same-feature global c1000 comparator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import run_singapore_hdb_model_a_rpi_asof_repair_20261023 as runner
from scripts import run_singapore_hdb_model_a_geocoordinate_global_20261022 as global_model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, choices=(2022, 2023, 2024), required=True)
    arguments, remainder = parser.parse_known_args()
    year = arguments.year
    forbidden_q4 = year * 4 - 1
    runner.OUT = ROOT / "artifacts/singapore_hdb_model_a_rpi_minimal_q1_global_20261023_v1"
    runner.PRIVATE = runner.base.RAW / "private_results/pure_tabpfn_model_a_rpi_minimal_q1_global_20261023_v1"
    runner.PROTOCOL = ROOT / "experiments/singapore_hdb_rpi_minimal_q1_global_20261023.md"
    runner.ATTEMPT_FAMILY = "geocoordinate-rpi-minimal-q1-global"
    runner.RPI_POLICY = "actual RPI through q-2; forecast previous Q4 q-1 for Q1; global flat-type c1000 context"
    runner.PREDICTION_LABEL = "rpi_minimal_q1"
    runner.SCHEMA_FAMILY = "rpi-minimal-asof-q1-global-c1000"
    runner.QUERY_MODE = "q1"
    runner.CONTEXT_ROWS = 1000
    runner.INHERITED_PREDICTION_KEY = "geo_general_sgd"
    runner.inherited_result_path = (
        lambda evaluation_year: global_model.OUT
        / f"hdb-sg-model-a-geocoordinate-global-{evaluation_year}-c1000-s20261020-r1.json"
    )

    def global_contexts(arrays, eligible_training, context_rows):
        del eligible_training
        return runner.base._flat_type_contexts(arrays, rows_per_type=context_rows)

    runner.specialist._contexts = global_contexts
    original_frame_rpi = runner.base._frame_rpi

    def enable_minimal_repair() -> None:
        def sale_rpi(series, month_codes):
            quarters = runner.normalized._quarter_from_month_code(month_codes)
            return np.asarray([
                runner.base._forecast_rpi(series, int(quarter))
                if int(quarter) == forbidden_q4 else series[int(quarter)]
                for quarter in quarters
            ], dtype=float)

        runner.normalized._rpi_values_for_month_codes = sale_rpi

        def frame_rpi(frame, *, forecast: bool):
            if forecast:
                return original_frame_rpi(frame, forecast=True)
            actual = original_frame_rpi(frame, forecast=False)
            quarters = np.asarray([
                runner.base._quarter_code(int(row.registration_year), int(row.registration_month))
                for row in frame.itertuples(index=False)
            ])
            actual[quarters == forbidden_q4] = runner.base._forecast_rpi(
                runner.base._rpi_series(), forbidden_q4
            )
            return actual

        runner.base._frame_rpi = frame_rpi

    runner._enable_lag_safe_rpi = enable_minimal_repair
    sys.argv = [sys.argv[0], "--year", str(year), *remainder]
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
