"""Download fresh CSV snapshots from the official Singapore open-data API."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DATASETS = {
    "hdb_resale_snapshot.csv": "d_8b84c4ee58e3cfc0ece0d773c8ca6abc",
    "hdb_rpi_snapshot.csv": "d_14f63e595975691e7c24a27ae4c07c79",
}
EXPECTED_HEADERS = {
    "hdb_resale_snapshot.csv": (
        "month",
        "town",
        "flat_type",
        "block",
        "street_name",
        "storey_range",
        "floor_area_sqm",
        "flat_model",
        "lease_commence_date",
        "remaining_lease",
        "resale_price",
    ),
    "hdb_rpi_snapshot.csv": ("quarter", "index"),
}
API_ROOT = "https://api-open.data.gov.sg/v1/public/api/datasets"
MIN_API_REQUEST_INTERVAL_SECONDS = 13.0
_next_api_request_time = 0.0


def _respect_public_api_quota() -> None:
    global _next_api_request_time
    now = time.monotonic()
    if _next_api_request_time > now:
        time.sleep(_next_api_request_time - now)
    _next_api_request_time = time.monotonic() + MIN_API_REQUEST_INTERVAL_SECONDS


def _get_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "tabpfn4re-showcase/0.1"})
    for attempt in range(4):
        _respect_public_api_quota()
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            retry_after = exc.headers.get("Retry-After")
            try:
                wait_seconds = max(
                    MIN_API_REQUEST_INTERVAL_SECONDS,
                    float(retry_after) if retry_after else 60.0,
                )
            except ValueError:
                wait_seconds = 60.0
            time.sleep(wait_seconds)
    raise RuntimeError("unreachable public API retry state")


def _download_url(dataset_id: str, *, attempts: int = 12) -> str:
    _get_json(f"{API_ROOT}/{dataset_id}/initiate-download")
    poll_url = f"{API_ROOT}/{dataset_id}/poll-download"
    for attempt in range(attempts):
        payload = _get_json(poll_url)
        if payload.get("code") == 0:
            download = (payload.get("data") or {}).get("url")
            if download:
                return str(download)
    raise RuntimeError(f"data.gov.sg did not return a download URL for {dataset_id}")


def download_snapshots(output_dir: str | Path) -> dict[str, dict[str, str]]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "download_manifest.json"
    paths = [destination / filename for filename in DATASETS]
    if manifest_path.exists() or any(path.exists() for path in paths):
        raise FileExistsError("refusing to overwrite an existing snapshot or manifest")
    receipt: dict[str, dict[str, str]] = {}
    for filename, dataset_id in DATASETS.items():
        path = destination / filename
        if path.exists():
            raise FileExistsError(f"refusing to replace an existing snapshot: {path}")
        url = _download_url(dataset_id)
        request = urllib.request.Request(url, headers={"User-Agent": "tabpfn4re-showcase/0.1"})
        with urllib.request.urlopen(request, timeout=180) as response:
            content_type = response.headers.get_content_type()
            payload = response.read()
        if content_type not in {
            "text/csv",
            "application/csv",
            "application/octet-stream",
            "binary/octet-stream",
        }:
            raise RuntimeError(f"unexpected download content type for {dataset_id}: {content_type}")
        try:
            first_line = payload.decode("utf-8-sig").splitlines()[0]
            actual_header = tuple(next(csv.reader(io.StringIO(first_line))))
        except (IndexError, UnicodeDecodeError, StopIteration, csv.Error) as exc:
            raise RuntimeError(f"invalid CSV response for {dataset_id}") from exc
        if actual_header != EXPECTED_HEADERS[filename]:
            raise RuntimeError(f"unexpected CSV header for {dataset_id}: {actual_header}")
        with path.open("xb") as stream:
            stream.write(payload)
        receipt[filename] = {
            "dataset_id": dataset_id,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": str(len(payload)),
        }
    manifest = {
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "source": "official data.gov.sg dataset download API",
        "licence_url": "https://developers.data.gov.sg/open-data-licence",
        "files": receipt,
    }
    with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/raw", help="local ignored folder")
    args = parser.parse_args()
    manifest = download_snapshots(args.output_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
