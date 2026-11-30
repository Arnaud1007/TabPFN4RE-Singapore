"""Verify the stored two-result package; this does not rerun TabPFN."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"


def main():
    manifest = json.loads((ROOT / "MANIFEST.sha256.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["files"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise ValueError(f"missing or invalid package path: {relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"file checksum differs: {relative}")
    for name, rows, mape in (
        ("model_a_q1_2024.json", 89, 2.7172832805268072),
        ("seven_specialists_2024.json", 4000, 4.213160854510286),
    ):
        result = json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))
        if result["evaluation_rows"] != rows or result["metrics"]["rows"] != rows:
            raise ValueError(f"cohort count differs: {name}")
        if not math.isclose(result["metrics"]["mape_percent"], mape, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"stored MAPE differs: {name}")
        if result["model_version"] != "V3_5" or result["checkpoint_sha256"] != CHECKPOINT:
            raise ValueError(f"model identity differs: {name}")
        if result["new_inference_performed_for_showcase"] or result["independent_validation"]:
            raise ValueError(f"unexpected validation claim: {name}")
        evidence = result["source_evidence"]
        if "recorded_prefit_sha256" in evidence:
            if evidence["recorded_prefit_sha256"] != evidence["original_prefit_sha256"]:
                raise ValueError("recorded and observed original prefit hashes differ")
        print(f"{result['result_id']}: {mape:.6f}% MAPE, {rows:,} rows, TabPFN 3.5")
    for archived_name, regenerated_name, experiment in (
        ("model_a_q1_2024.json", "model_a_regenerated.json", "model_a"),
        ("seven_specialists_2024.json", "seven_specialists_regenerated.json", "seven_specialists"),
    ):
        archived = json.loads((ROOT / "results" / archived_name).read_text())
        regenerated = json.loads((ROOT / "results/reproduction" / regenerated_name).read_text())
        if not regenerated["new_model_inference_performed"] or not regenerated["bit_identical_historical_predictions"]:
            raise ValueError(f"published reproduction is not exact: {experiment}")
        if regenerated["prediction_sha256"] != archived["source_evidence"]["prediction_sha256_recorded"]:
            raise ValueError(f"regenerated historical prediction hash differs: {experiment}")
        if regenerated["metrics"] != archived["metrics"]:
            raise ValueError(f"regenerated historical metrics differ: {experiment}")
        if regenerated["checkpoint_sha256"] != CHECKPOINT:
            raise ValueError("regenerated result used a different checkpoint")
        if regenerated["runner_sha256"] != hashlib.sha256((ROOT / "src/tabpfn4re_hdb/reproduce.py").read_bytes()).hexdigest():
            raise ValueError("published reproduction runner differs from the executed code")
        input_manifest = ROOT / "data/reproduction_2024" / experiment / "manifest.json"
        if regenerated["input_manifest_sha256"] != hashlib.sha256(input_manifest.read_bytes()).hexdigest():
            raise ValueError("published reproduction inputs differ from the executed inputs")
    clean = json.loads((ROOT / "results/reproduction/clean_checkout_verification.json").read_text())
    if not clean["source_loaded_from_clean_checkout"] or not clean["original_archive_access_guard_enabled"] or clean["original_archive_access_attempts"] != 0:
        raise ValueError("clean-checkout source/data isolation verification failed")
    print(f"Verified {len(manifest['files'])} package checksums, both historical records and their exact regenerated reports.")
    print("This command checks the committed evidence; use the two reproduction commands to run inference again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
