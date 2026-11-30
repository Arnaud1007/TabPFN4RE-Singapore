"""Validate the bundled official data hashes and loader without model inference."""

from __future__ import annotations

import json
from pathlib import Path

from .input_data import load_training_and_query, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/official_2026-11-29"


def main() -> int:
    receipt = json.loads((DATA / "download_manifest.json").read_text(encoding="utf-8-sig"))
    expected = {
        "hdb_resale_snapshot.csv": "650d198a387a22eab7b57dba262daf37e0716efb41a1103c5f6d44b0a1abdc96",
        "hdb_rpi_snapshot.csv": "c5ce350679007db8d2996212994aa01d0d6498ef38871ea13a34e4788cc1789e",
    }
    for name, digest in expected.items():
        if sha256_file(DATA / name) != digest or receipt["files"][name]["sha256"] != digest:
            raise ValueError(f"official data hash differs: {name}")
    _, metadata, _ = load_training_and_query(
        DATA / "hdb_resale_snapshot.csv", DATA / "hdb_resale_snapshot.csv",
        evaluation_period="2026-01:2026-10",
    )
    if metadata["training_rows"] != 222066 or metadata["query_rows"] != 21801:
        raise ValueError("bundled data population differs from the expected snapshot")
    print(json.dumps({
        "status": "data_hashes_and_loader_verified",
        "training_rows_2017_2025": metadata["training_rows"],
        "query_rows_2026_jan_oct": metadata["query_rows"],
        "query_rows_by_month": metadata["query_rows_by_month"],
        "raw_rows_emitted": False,
        "model_inference_performed": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
