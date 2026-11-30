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
    print(f"Verified {len(manifest['files'])} package checksums and both stored result records.")
    print("Integrity check only; model predictions were not regenerated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
