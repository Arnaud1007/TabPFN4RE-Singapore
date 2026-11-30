"""Download the official, hash-pinned TabPFN 3.5 checkpoint after license review."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

MODEL_REPOSITORY = "Prior-Labs/tabpfn_3_5"
MODEL_REVISION = "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
MODEL_FILENAME = "tabpfn-v3.5-20260909.safetensors"
EXPECTED_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
MODEL_LICENSE_URL = (
    f"https://huggingface.co/{MODEL_REPOSITORY}/blob/{MODEL_REVISION}/LICENSE"
)
MODEL_URL = (
    f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/"
    f"{MODEL_REVISION}/{MODEL_FILENAME}"
)


def download_checkpoint(output_path: str | Path, *, license_reviewed: bool = False) -> str:
    if not license_reviewed:
        raise ValueError(f"review the TabPFN 3.5 license before downloading: {MODEL_LICENSE_URL}")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to replace an existing checkpoint: {destination}")
    digest = hashlib.sha256()
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".tabpfn35-", suffix=".download", dir=destination.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            request = urllib.request.Request(
                MODEL_URL, headers={"User-Agent": "tabpfn4re-showcase/0.1"}
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                while block := response.read(1024 * 1024):
                    digest.update(block)
                    temporary.write(block)
        actual = digest.hexdigest()
        if actual != EXPECTED_SHA256:
            raise ValueError(f"checkpoint SHA-256 mismatch: {actual}")
        temporary_path.replace(destination)
        return actual
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="data/cache/tabpfn-v3.5-20260909.safetensors",
        help="local ignored checkpoint path",
    )
    parser.add_argument(
        "--license-reviewed", action="store_true",
        help="confirm you reviewed the official license and your use is authorized",
    )
    args = parser.parse_args()
    sha256 = download_checkpoint(args.output, license_reviewed=args.license_reviewed)
    print(f"Downloaded {MODEL_REPOSITORY}@{MODEL_REVISION}/{MODEL_FILENAME}")
    print(f"SHA-256: {sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
