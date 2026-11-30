# Reproduce the 2.7% and 4.2% experiments

These commands rerun **official pretrained TabPFN 3.5** on the exact frozen model inputs for the two historical 2024 experiments. The data, row order, category dictionaries, normalized targets and price-inversion factors are included. No archive access, DPAPI, source API keys, cached predictions or external property datasets are needed. Weights are fetched separately from the official provider.

## Installation

Use Python **3.11**, a supported GPU-enabled PyTorch build, and the recorded preprocessing versions:

```powershell
git clone https://github.com/Arnaud1007/TabPFN4RE-Singapore.git
cd TabPFN4RE-Singapore
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -c environments/reproduction-constraints.txt -e .
python -m tabpfn4re_hdb.download_model --license-reviewed
python scripts/verify_historical_inputs.py
```

On Linux/macOS, activate the environment with `source .venv/bin/activate`. Choose a suitable PyTorch distribution for the GPU using its [official installation instructions](https://pytorch.org/get-started/locally/). The observed historical runtime is recorded in `environments/tested-runtime.json`: Windows, Radeon 860M, PyTorch 2.14.0+ROCm 10.1, TabPFN 9.2.0. Other devices/kernels may have small numerical differences. The 10,000-row specialist contexts need a GPU with sufficient memory; a small smoke check cannot establish support on every machine. The original complete 4,000-sale run took about 2.8 hours on the recorded hardware.

Review the TabPFN 3.5 license before the download; its non-commercial terms also constrain outputs. No provider authentication or acceptance checks are bypassed. The official checkpoint is about 876 MB and its SHA-256 must be `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`. An existing matching checkpoint may be supplied instead of downloading again.

## 89-sale Model A experiment

```powershell
python -m tabpfn4re_hdb.reproduce --experiment model_a --checkpoint data/cache/tabpfn-v3.5-20260909.safetensors --output outputs/model_a.json --device cuda
```

Historical reference: **2.7172832805268072% MAPE**, **2.400860096018472% MdAPE**, 89 selected Q1 2024 3 ROOM / Model A sales. One 1,000-row global flat-type context, 17 columns, eight effective estimators, seed 20261020, original 32-query batches. New local replay and a repeat from a fresh GitHub checkout regenerated all predictions bit for bit. The [clean-checkout receipt](results/reproduction/clean_checkout_verification.json) records the archive-access guard with zero forbidden accesses. The first aggregate report is [`results/reproduction/model_a_regenerated.json`](results/reproduction/model_a_regenerated.json).

## Seven-specialist 4,000-sale experiment

```powershell
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = '1'
python -m tabpfn4re_hdb.reproduce --experiment seven_specialists --checkpoint data/cache/tabpfn-v3.5-20260909.safetensors --output outputs/seven_specialists.json --device cuda
```

The environment flag reproduces the recorded experimental AMD attention backend. It is not required on NVIDIA/CUDA. For Bash on AMD, prefix the command with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`.

Historical reference: **4.213160854510286% MAPE**, **3.275539382040498% MdAPE**, 4,000 matched 2024 sales. Seven flat-type contexts contain 64, 2,866, 10,000, 10,000, 10,000, 10,000 and 74 rows, respectively. All use eight effective estimators, seed 20261020, the original 15 columns, conservative RPI timing corrections and 32-query batches. The complete new replay regenerated all 4,000 predictions bit for bit. Its MAPE and MdAPE equal the historical values exactly; the [new aggregate report](results/reproduction/seven_specialists_regenerated.json) records the input/code/checkpoint hashes, metric differences and matching prediction hash. This complete local rerun took about 3 hours on the recorded AMD machine.

## What verification means

Every input file and model checkpoint is checked by SHA-256. A fresh inference call fits the official model to each frozen training context and predicts query features only. Evaluation labels are used for scoring, never passed to `fit` or `predict`. Outputs include actual regenerated metrics, historical references, differences, model/input/code hashes and runtime versions. The runner reports whether the entire new prediction vector is bit-identical to the historical vector.

The declared compatibility tolerance is 0.0001 percentage points for both MAPE and MdAPE. This permits small hardware/kernel effects without changing reported one-decimal claims. Exact equality is reported separately rather than assumed. The command exits unsuccessfully if the tolerance is exceeded. A different score must be investigated and preserved; it must not be relabeled as the old result.

Outputs and local interruption checkpoints are ignored by Git. The runner refuses to replace a completed result. If interrupted before completion, rerun the same command with the same output path to resume verified partial predictions. Keep partial prediction vectors private. The successful aggregate verification reports can be reviewed and committed separately.

These are reproductions of exploratory/development experiments. They do not turn the selected 89-sale cohort or the reused 2024 development screen into independent final validation.
