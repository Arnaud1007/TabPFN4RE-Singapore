"""Regenerate the two historical 2024 scores from exact frozen model inputs.

No archive imports, DPAPI, source API calls or saved model predictions are used.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd

from .input_data import sha256_file
from .metrics import aggregate_metrics

ROOT = Path(__file__).resolve().parents[2]
INPUT_ROOT = ROOT / "data/reproduction_2024"


def load_partition(directory, partition):
    schema = json.loads((directory / partition["schema"]).read_text(encoding="utf-8"))
    with np.load(directory / partition["file"], allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    frames = []
    for label in ("training", "query"):
        spec = schema[label]
        frame = pd.DataFrame(arrays[label], columns=spec["columns"], index=arrays[label + "_index"])
        for name, levels in spec["categories"].items():
            frame[name] = pd.Categorical.from_codes(frame[name].to_numpy(dtype=np.int64), categories=levels)
        frames.append(frame)
    return frames[0], frames[1], arrays


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def run(experiment, checkpoint, output, device):
    directory = INPUT_ROOT / experiment
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = Path(output)
    if output.exists():
        raise FileExistsError("refusing to overwrite an existing reproduction result")
    for name, expected in manifest["files_sha256"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256_file(path) != expected:
            raise ValueError(f"frozen model input hash differs: {name}")
    checkpoint_hash = sha256_file(checkpoint)
    if checkpoint_hash != manifest["checkpoint_sha256"]:
        raise ValueError("official TabPFN 3.5 checkpoint hash differs")
    if importlib.metadata.version("tabpfn") != "9.2.0":
        raise ValueError("this reproduction requires tabpfn==9.2.0")
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a supported CUDA/ROCm GPU is required for --device cuda")
    if manifest["experimental_aotriton_required"] and torch.version.hip and os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL") != "1":
        raise RuntimeError("The historical AMD run used TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1; set it before starting this command.")
    started = time.perf_counter()
    signature = hashlib.sha256(json.dumps({
        "manifest": sha256_file(manifest_path), "checkpoint": checkpoint_hash,
        "runner": sha256_file(__file__), "device": device,
        "torch": torch.__version__, "tabpfn": importlib.metadata.version("tabpfn"),
        "experimental_attention": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
    }, sort_keys=True).encode()).hexdigest()
    partial_dir = output.parent / ".partial" / (experiment + "-" + signature[:16])
    actual = np.empty(manifest["evaluation_rows"], dtype=np.float64)
    prediction = np.empty_like(actual)
    seen = np.zeros(len(actual), dtype=bool)
    for part in manifest["partitions"]:
        train, query, arrays = load_partition(directory, part)
        positions = arrays["output_positions"].astype(int)
        if seen[positions].any():
            raise ValueError("overlapping specialist query positions")
        seen[positions] = True
        actual[positions] = arrays["query_actual_sgd"]
        saved_path = partial_dir / ("flat_type_" + str(part["flat_type"]) + ".npz")
        saved = np.empty(len(query), dtype=np.float64)
        complete = 0
        if saved_path.exists():
            with np.load(saved_path, allow_pickle=False) as state:
                if str(state["signature"].item()) != signature:
                    raise ValueError("resume signature differs")
                complete = int(state["completed"].item())
                prefix = state["predictions"].astype(np.float64)
                if complete < 0 or complete > len(query) or prefix.shape != (complete,) or not np.isfinite(prefix).all():
                    raise ValueError("invalid partial prediction checkpoint")
                saved[:complete] = prefix
        print(f"{experiment} type {part['flat_type']}: {len(train)} context, {complete}/{len(query)} queries saved", flush=True)
        if complete < len(query):
            if device == "cuda":
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info()
                reserve = 2250000000
                if free <= reserve + 500000000:
                    raise RuntimeError("insufficient free GPU memory for historical inference")
                torch.cuda.set_per_process_memory_fraction(min(0.85, (free - reserve) / total))
            model = TabPFNRegressor.create_default_for_version(
                ModelVersion.V3_5, model_path=str(checkpoint),
                categorical_features_indices=part["categorical_feature_indices"],
                device=device, fit_mode=manifest["fit_mode"], n_estimators=manifest["n_estimators"],
                random_state=manifest["seed"], show_progress_bar=False,
            )
            model.fit(train, arrays["log_normalized_training_target"])
            batch = manifest["prediction_batch_rows"]
            for start in range(complete, len(query), batch):
                end = min(start + batch, len(query))
                log_prediction = np.asarray(model.predict(query.iloc[start:end]), dtype=float)
                values = np.expm1(log_prediction) * arrays["query_floor_area_sqm"][start:end] * arrays["query_forecast_rpi"][start:end]
                if values.shape != (end - start,) or not np.isfinite(values).all():
                    raise ValueError("invalid official model predictions")
                saved[start:end] = values
                atomic_npz(saved_path, signature=np.asarray(signature), completed=np.asarray(end), predictions=saved[:end])
                print(f"{experiment} type {part['flat_type']}: {end}/{len(query)} predictions regenerated", flush=True)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        prediction[positions] = saved
    if not seen.all():
        raise ValueError("incomplete historical evaluation cohort")
    metrics = aggregate_metrics(actual, prediction)
    expected = manifest["expected_metrics"]
    differences = {name: metrics[name] - expected[name] for name in ("mape_percent", "mdape_percent")}
    tolerance = 0.0001  # percentage points, fixed before running either experiment
    passed = all(abs(value) <= tolerance for value in differences.values())
    prediction_hash = hashlib.sha256(prediction.astype(np.float64).tobytes()).hexdigest()
    result = {
        "schema": "tabpfn4re.historical-regenerated-result.v1", "experiment": experiment,
        "status": "reproduced_within_declared_numerical_tolerance" if passed else "reproduction_mismatch",
        "new_model_inference_performed": True, "archive_required": False,
        "metrics": metrics, "historical_metrics": expected,
        "difference_percentage_points": differences, "tolerance_percentage_points": tolerance,
        "prediction_sha256": prediction_hash,
        "historical_prediction_sha256": manifest["expected_prediction_sha256"],
        "bit_identical_historical_predictions": prediction_hash == manifest["expected_prediction_sha256"],
        "input_manifest_sha256": sha256_file(manifest_path), "checkpoint_sha256": checkpoint_hash,
        "runner_sha256": sha256_file(__file__), "seed": manifest["seed"],
        "fit_mode": manifest["fit_mode"], "prediction_batch_rows": manifest["prediction_batch_rows"],
        "runtime_seconds": time.perf_counter() - started,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__, "tabpfn": importlib.metadata.version("tabpfn"), "hip": torch.version.hip, "experimental_attention": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL")},
        "independent_scientific_validation": False,
        "interpretation": "Reproduction of previously observed exploratory/development experiments, not a new independent test.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(output)
    print(json.dumps({"status": result["status"], "metrics": metrics, "differences": differences, "bit_identical": result["bit_identical_historical_predictions"]}, indent=2), flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("model_a", "seven_specialists"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    return run(args.experiment, args.checkpoint, args.output, args.device)


if __name__ == "__main__":
    raise SystemExit(main())
