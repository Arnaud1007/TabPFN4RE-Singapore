"""Check exact frozen 2024 replay inputs without loading the model weights."""

from pathlib import Path
import hashlib
import json

import numpy as np

from tabpfn4re_hdb.reproduce import load_partition

ROOT = Path(__file__).resolve().parents[1]


def main():
    for experiment, expected_rows, expected_context, features in (
        ("model_a", 89, 1000, 17), ("seven_specialists", 4000, 43004, 15),
    ):
        directory = ROOT / "data/reproduction_2024" / experiment
        manifest = json.loads((directory / "manifest.json").read_text())
        for name, digest in manifest["files_sha256"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"input checksum differs: {experiment}/{name}")
        positions = []
        contexts = 0
        for partition in manifest["partitions"]:
            training, query, arrays = load_partition(directory, partition)
            if training.shape != (partition["context_rows"], features) or query.shape != (partition["query_rows"], features):
                raise ValueError("frozen feature shape differs")
            if set(training.index).intersection(query.index):
                raise ValueError("context/query identities overlap")
            if set(arrays) != {"training", "training_index", "query", "query_index", "log_normalized_training_target", "query_actual_sgd", "query_floor_area_sqm", "query_forecast_rpi", "output_positions"}:
                raise ValueError("unexpected array: no saved model predictions are allowed in replay inputs")
            if not np.isfinite(arrays["log_normalized_training_target"]).all():
                raise ValueError("non-finite training targets")
            for name in manifest["features"]:
                if name in json.loads((directory / partition["schema"]).read_text())["training"]["categories"]:
                    if not training[name].cat.categories.equals(query[name].cat.categories):
                        raise ValueError("query categories differ from training categories")
            contexts += len(training)
            positions.extend(arrays["output_positions"].tolist())
        if sorted(positions) != list(range(expected_rows)) or contexts != expected_context:
            raise ValueError("historical context or query membership differs")
        print(f"{experiment}: verified {contexts:,} context rows, {expected_rows:,} queries, {features} features; no saved predictions in inputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
