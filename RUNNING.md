# Running TabPFN 3.5

**To reproduce the 2.7% and 4.2% historical scores, use [REPRODUCE_2024.md](REPRODUCE_2024.md).** The remaining instructions on this page describe the separate optional 2026 benchmark; those November CSVs are not the historical replay inputs.

The repository includes a complete portable inference/evaluation path and the official data snapshot it uses. The two archived 2024 scores remain separate evidence. A new execution of the portable runner is a 2026 benchmark, not a reconstruction of those exact 2024 scores.

## Install

Use Python **3.11**. Create a virtual environment and install a PyTorch build suitable for your CPU or GPU, then the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

On Linux/macOS, activate with `source .venv/bin/activate`. TabPFN's dependency installer provides PyTorch, but GPU support depends on the selected PyTorch distribution. Follow the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) for your hardware. The tested local AMD environment is recorded in [environments/tested-runtime.json](environments/tested-runtime.json); its ROCm build is specific to that machine and is not required on an NVIDIA machine. A GPU is recommended for the full benchmark. CPU smoke checks are supported, but full CPU evaluation can be slow.

## Data

The complete official snapshots are already included in `data/official_2026-11-29/`. No API key is needed to read the bundled snapshots. Their provenance, attribution and hashes are in that directory.

```powershell
python scripts/verify_results.py
python -m tabpfn4re_hdb.check_data
```

To acquire a newer snapshot separately, use `python -m tabpfn4re_hdb.download_data --output-dir data/new_snapshot`. Newer source data can have different hashes and cannot silently replace the locked benchmark input.

## Model weights

Review the [official TabPFN 3.5 license](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/LICENSE). When your use is authorized, download the hash-pinned official weights into the ignored local cache:

```powershell
python -m tabpfn4re_hdb.download_model --license-reviewed
```

The download is about 876 MB. The script refuses to overwrite an existing checkpoint and verifies its SHA-256. If the provider requests account login or licence acceptance, complete its official process; no authentication checks are disabled. The repository does not include or redistribute weights. A matching existing checkpoint can instead be passed directly with `--checkpoint`.

The free license is limited to qualifying non-commercial and non-production use and also restricts commercial use of outputs. This code's availability does not grant a commercial model or output license.

## Smoke check

```powershell
python -m tabpfn4re_hdb.smoke --checkpoint data/cache/tabpfn-v3.5-20260909.safetensors --device cuda
```

Use `--device cpu` if no supported GPU is available. The smoke check fits a small, deterministic synthetic context and confirms that the real official 3.5 checkpoint returns finite predictions. It reports no property accuracy score and writes no row predictions. Data and leakage checks can run independently with `python -m unittest discover -s tests -v`.

## Full portable benchmark

```powershell
python -m tabpfn4re_hdb.runner --source-csv data/official_2026-11-29/hdb_resale_snapshot.csv --rpi-csv data/official_2026-11-29/hdb_rpi_snapshot.csv --evaluation-period 2026-01:2026-10 --checkpoint data/cache/tabpfn-v3.5-20260909.safetensors --output outputs/hdb_tabpfn35_2026_jan_oct.json --device cuda
```

This uses training contexts from 2017–2025 and all eligible January–October 2026 registrations. It fixes four estimators, up to 500 context rows per type, 64-row inference batches and strictly prior-month transaction history. Earlier evaluation months can inform later months' historical features; contexts stay frozen. These settings differ from the original 2024 experiments. The 2026 population has already been examined in earlier research, so this is not an untouched independent test.

The runner verifies its [protocol and source code hashes](protocols/hdb_tabpfn35_2026_benchmark_v2.json), the data receipt and the model checkpoint before inference. It refuses to overwrite an existing final result. Partial prediction vectors are saved locally under `outputs/.partial/` for interruption recovery; keep them private. Only aggregate outputs are intended for review.

The full portable 3.5 benchmark has not been scored for this repository. No new accuracy claim is made. Memory needs vary by hardware; the small smoke check does not establish that the full benchmark will fit every machine. Record failures before changing settings, and use a new protocol if the frozen benchmark configuration changes.
