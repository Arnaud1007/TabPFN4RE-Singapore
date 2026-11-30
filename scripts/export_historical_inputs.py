"""Owner-side extraction of exact 2024 model inputs; reproduction needs no archive.

This command reads the separately acquired, approved 20 October research source,
not the quarantined 16 October CSV. It never writes to the research archive.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def pack_frame(frame, label, arrays, schema):
    matrix = np.empty(frame.shape, dtype=np.float64)
    categories = {}
    for column, name in enumerate(frame.columns):
        series = frame[name]
        if isinstance(series.dtype, pd.CategoricalDtype):
            categories[name] = series.cat.categories.tolist()
            matrix[:, column] = series.cat.codes.to_numpy(dtype=np.float64)
        else:
            matrix[:, column] = series.to_numpy(dtype=np.float64)
    arrays[label] = matrix
    arrays[label + "_index"] = np.asarray(frame.index.tolist(), dtype=str)
    schema[label] = {"columns": frame.columns.tolist(), "categories": categories}


def unpack_frame(arrays, schema, label):
    spec = schema[label]
    frame = pd.DataFrame(arrays[label], columns=spec["columns"], index=arrays[label + "_index"])
    for name, levels in spec["categories"].items():
        frame[name] = pd.Categorical.from_codes(frame[name].to_numpy(dtype=np.int64), categories=levels)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--experiment", choices=("model_a", "seven_specialists"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    destination = args.output_dir.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    card_path = archive / "data/source_cards/master_directive_singapore_hdb_resale_source_card_20261020.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    if card["acquisition_decision"]["status"] != "approved_for_minimized_local_retrospective_research":
        raise ValueError("20 October source approval differs")
    source = archive / "data/raw_external/singapore_hdb_resale_20261020/ResaleflatpricesbasedonregistrationdatefromJan2017onwards.csv"
    salt = archive / "data/raw_external/singapore_hdb_resale_20261020/private/identity_salt_20261020.dpapi"
    if not salt.is_file():
        raise FileNotFoundError("the intact archive's identity salt is required; creating a replacement is forbidden")
    source_sha = sha(source)
    if source_sha != "554ef5e19d3df2b27137f7093c41ebc207774a536e1a34abdbd8f79b5bb036ba":
        raise ValueError("20 October source identity differs")
    sys.path[:0] = [str(archive), str(archive / "src")]
    from scripts import run_singapore_hdb_screen as base
    from scripts import run_singapore_hdb_tabpfn_ablation as ablation
    from scripts import run_singapore_hdb_tabpfn_historical_features as historical
    from scripts import run_singapore_hdb_tabpfn_rpi_normalized_price_features as normalized
    from tabular_fm_housing_poc.model import TabPFNRealEstateRegressor

    arrays, metadata, receipt = base._load()
    validation = arrays["validation_screen_indices"].astype(np.int64)
    rpi = base._rpi_series()
    old_frame_rpi = base._frame_rpi
    if args.experiment == "model_a":
        from scripts import run_singapore_hdb_tabpfn_rpi_normalized_similarity_comparable as similar
        from scripts import run_singapore_hdb_tabpfn_rpi_similarity_geocoordinates as geo
        arrays, audit = geo.geocode.build_features(arrays, receipt)
        if audit != json.loads(geo.geocode.OUTPUT.read_text(encoding="utf-8")):
            raise ValueError("coordinate linkage audit differs")
        base._matched_frames = geo._matched_frames_with_coordinates
        old_sale_rpi = normalized._rpi_values_for_month_codes

        def q1_rpi(series, month_codes):
            quarters = normalized._quarter_from_month_code(month_codes)
            return np.asarray([base._forecast_rpi(series, int(q)) if int(q) == 2024 * 4 - 1 else series[int(q)] for q in quarters], dtype=float)

        normalized._rpi_values_for_month_codes = q1_rpi

        def target_rpi(frame, *, forecast):
            values = old_frame_rpi(frame, forecast=forecast)
            if not forecast:
                quarters = frame["registration_year"].to_numpy(dtype=int) * 4 + (frame["registration_month"].to_numpy(dtype=int) - 1) // 3
                values[quarters == 2024 * 4 - 1] = base._forecast_rpi(rpi, 2024 * 4 - 1)
            return values

        base._frame_rpi = target_rpi
        builder = similar.RPINormalizedSimilarityComparableBuilder(arrays, rpi_series=rpi)
        ft_code = metadata["flat_type_vocabulary"].index("3 ROOM")
        model_code = metadata["flat_model_vocabulary"].index("Model A")
        gate = (arrays["flat_type"][validation] == ft_code) & (arrays["flat_model"][validation] == model_code) & (arrays["registration_month"][validation] <= 3)
        query = validation[gate]
        features, added, cap = geo.FEATURES, similar.ADDED_FEATURES, 1000
        result_path = archive / "artifacts/singapore_hdb_model_a_rpi_minimal_q1_global_20261023_v1/hdb-sg-model-a-geocoordinate-rpi-minimal-q1-global-2024-c1000-s20261020-r1.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        prefit = json.loads(result_path.with_name(result_path.stem + ".prefit.json").read_text(encoding="utf-8"))
        expected_metrics = result["rpi_minimal_q1_metrics"]
    else:
        from scripts import run_singapore_hdb_pit_c10000_20261027 as corrected
        builder = corrected.ConservativeAsOfBuilder(arrays, rpi_series=rpi)

        def target_rpi(frame, *, forecast):
            values = old_frame_rpi(frame, forecast=forecast)
            if not forecast:
                quarters = frame["registration_year"].to_numpy(dtype=int) * 4 + (frame["registration_month"].to_numpy(dtype=int) - 1) // 3
                values[quarters == 2023 * 4 + 3] = base._forecast_rpi(rpi, 2023 * 4 + 3)
            return values

        base._frame_rpi = target_rpi
        query = validation
        features, added, cap = normalized.FEATURES, normalized.ADDED_FEATURES, 10000
        result_path = archive / "artifacts/singapore_hdb_pit_c10000_20261027/corrected_c10000.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        expected_metrics = result["metrics"]
    contexts = base._flat_type_contexts(arrays, rows_per_type=cap)
    if args.experiment == "model_a":
        if len(query) != 89 or ablation._context_hash(contexts) != prefit["context_sha256"]:
            raise ValueError("Model A cohort/context membership differs")
        tokens_sha = hashlib.sha256(np.asarray(arrays["row_token"][query], dtype="|S16").view(np.uint8).reshape(len(query), 16).tobytes()).hexdigest()
        if tokens_sha != prefit["query_tokens_sha256"]:
            raise ValueError("Model A query order differs")
    elif len(query) != 4000 or ablation._context_hash(contexts) != result["context_membership_sha256"]:
        raise ValueError("seven-specialist cohort/context membership differs")
    destination.mkdir(parents=True)
    files = {}
    partitions = []
    for flat_type in sorted(set(arrays["flat_type"][query].astype(int).tolist())):
        context = contexts[flat_type]
        positions = np.flatnonzero(arrays["flat_type"][query] == flat_type)
        q = query[positions]
        train, test, y_train, y_query = base._matched_frames(arrays, metadata, context, q)
        h, audit = builder.transform(np.concatenate((context, q)))
        if audit["maximum_history_month_minus_query_month"] > -1:
            raise ValueError("non-prior history admitted")
        for name in added:
            train[name] = h[name].iloc[:len(context)].to_numpy(dtype=float)
            test[name] = h[name].iloc[len(context):].to_numpy(dtype=float)
        train, test = train.loc[:, list(features)].copy(), test.loc[:, list(features)].copy()
        target = np.log1p(y_train / train["floor_area_sqm"].to_numpy(dtype=float) / base._frame_rpi(train, forecast=False))
        formatter = TabPFNRealEstateRegressor(model_version="V3_5", device="cuda", random_state=20261020)
        train = formatter._prepare_fit_X(train)
        for name in formatter.categorical_feature_names_:
            test[name] = pd.Categorical(test[name].where(test[name].isin(formatter.categories_[name])), categories=formatter.categories_[name])
        payload = {
            "log_normalized_training_target": target,
            "query_actual_sgd": y_query,
            "query_floor_area_sqm": test["floor_area_sqm"].to_numpy(dtype=float),
            "query_forecast_rpi": base._frame_rpi(test, forecast=True),
            "output_positions": positions,
        }
        schema = {}
        pack_frame(train, "training", payload, schema)
        pack_frame(test, "query", payload, schema)
        for label, frame in (("training", train), ("query", test)):
            pd.testing.assert_frame_equal(frame, unpack_frame(payload, schema, label), check_names=False)
        name = f"flat_type_{flat_type}"
        np.savez_compressed(destination / (name + ".npz"), **payload)
        write_json(destination / (name + ".schema.json"), schema)
        for suffix in (".npz", ".schema.json"):
            files[name + suffix] = sha(destination / (name + suffix))
        partitions.append({"flat_type": flat_type, "context_rows": len(context), "query_rows": len(q), "file": name + ".npz", "schema": name + ".schema.json", "categorical_feature_indices": formatter.categorical_features_indices_})
        print(f"Exported {args.experiment} type {flat_type}: {len(context)} context, {len(q)} queries", flush=True)
    source_modules = [base, ablation, historical, normalized, importlib.import_module("tabular_fm_housing_poc.model")]
    if args.experiment == "model_a":
        source_modules += [similar, geo, geo.geocode]
    else:
        source_modules += [corrected]
    write_json(destination / "manifest.json", {
        "schema": "tabpfn4re.exact-historical-inputs.v1", "experiment": args.experiment,
        "expected_metrics": expected_metrics, "expected_prediction_sha256": result["prediction_sha256"],
        "source_result_sha256": sha(result_path), "source_snapshot_sha256": source_sha,
        "source_projection_sha256": receipt["development_projection"]["protected_sha256"],
        "quarantined_oct16_input_accessed": False,
        "source_reconciliation": "The blocked 16 October acquisition and the approved 20 October research acquisition are distinct paths and snapshots; only the separately approved 20 October source is used.",
        "features": list(features), "evaluation_rows": len(query), "partitions": partitions,
        "files_sha256": files, "seed": 20261020, "n_estimators": "auto", "expected_effective_estimators": 8,
        "fit_mode": "low_memory", "prediction_batch_rows": 32,
        "experimental_aotriton_required": args.experiment == "seven_specialists",
        "checkpoint_sha256": result["checkpoint_sha256"] if args.experiment == "seven_specialists" else result["configuration"]["checkpoint_sha256"],
        "source_module_sha256": {str(Path(m.__file__).resolve().relative_to(archive)).replace('\\', '/'): sha(m.__file__) for m in source_modules},
        "data_description": "Exact model-ready context/query matrices, training labels and evaluation labels; no pretrained weights, credentials, salt, DPAPI files or saved model predictions.",
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
