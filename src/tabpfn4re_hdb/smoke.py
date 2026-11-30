"""Check real official TabPFN 3.5 inference on deterministic synthetic inputs."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .model import FEATURES, predict_specialist


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    rng = np.random.default_rng(20261129)
    n = 66
    frame = pd.DataFrame({name: rng.uniform(1, 10, n) for name in FEATURES})
    frame["town"] = [f"synthetic-town-{i % 3}" for i in range(n)]
    frame["building_token"] = [f"synthetic-building-{i % 8}" for i in range(n)]
    frame["flat_model"] = [f"synthetic-model-{i % 2}" for i in range(n)]
    target = np.log1p(20 + frame["floor_area_sqm"].to_numpy() * 2)
    predictions = predict_specialist(
        frame.iloc[:64], target[:64], frame.iloc[64:],
        checkpoint_path=args.checkpoint, device=args.device, batch_rows=2,
    )
    if predictions.shape != (2,) or not np.isfinite(predictions).all():
        raise RuntimeError("synthetic inference failed")
    print(json.dumps({
        "status": "official_tabpfn35_synthetic_inference_passed",
        "context_rows": 64, "query_rows": 2, "device": args.device,
        "accuracy_claim": False, "predictions_written": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
