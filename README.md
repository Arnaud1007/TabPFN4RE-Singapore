# TabPFN4RE — Singapore HDB research results

My research on predicting Singapore HDB resale prices using **official pretrained TabPFN 3.5**. The repository includes exact frozen model inputs and a standalone inference runner for the two historical experiments. Start with **[2024 experiment instructions](REPRODUCE_2024.md)** to regenerate the two scores; no private archive or Windows-protected intermediates are needed.

| Experiment | Evaluation population | MAPE | MdAPE |
| --- | --- | ---: | ---: |
| [Model A / Q1 2024](results/model_a_q1_2024.json) | 89 selected 3 ROOM / Model A sales | **2.717283%** | 2.400860% |
| [Seven flat-type specialists / 2024](results/seven_specialists_2024.json) | Matched 4,000-sale development screen | **4.213161%** | 3.275539% |

The 2.7% score describes a selected exploratory cohort. The 4.2% score describes the larger retrospective development experiment after conservative RPI timing corrections. These populations differ, so the figures should not be ranked as a direct comparison. Both are development evidence; neither is a new independent final test or a claim of accuracy across the whole Singapore market.

## Run TabPFN 3.5

**Run and verify the original experiments:** [the frozen experiment inputs](data/reproduction_2024/) contains the exact context/query matrices, category schemas, targets and inversion factors for the 89-sale and 4,000-sale experiments. [The standalone inference runner](src/tabpfn4re_hdb/reproduce.py) fits official 3.5 on those contexts and regenerates predictions in the original 32-row batches. **Both experiments have been rerun with bit-identical predictions and exactly matching metrics.** The 89-sale replay was also repeated from a fresh GitHub clone with a guard blocking original archive data/source reads; that check passed. See the [regenerated result reports](results/reproduction/) and [clean-checkout receipt](results/reproduction/clean_checkout_verification.json). These checks verify the original experimental results; they do not constitute independent scientific validation. [Instructions and expected outputs](REPRODUCE_2024.md).

### Optional 2026 benchmark

The separate 2026 benchmark in `src/tabpfn4re_hdb/runner.py` loads the included official snapshots, builds strict-prior transaction features, selects training contexts, calls the real official 3.5 checkpoint and writes aggregate evaluation metrics. It has no dependency on the private archive. The snapshots are in [`data/official_2026-11-29/`](data/official_2026-11-29/). Model weights are downloaded separately from Prior Labs and verified by hash.

The portable runner evaluates January–October 2026 with a documented, smaller context configuration. It is a new executable benchmark path, **not an exact rerun of the two historical 2024 scores above**. The full portable 3.5 benchmark has not been scored for this repository. [Optional 2026 instructions](RUNNING_2026.md), [method and limits](REPRODUCTION.md), [locked configuration](protocols/hdb_tabpfn35_2026_benchmark_v2.md).

## Evidence

The result records preserve the original measured metrics, model/checkpoint identity, context settings, feature names, and source artifact hashes. Exact original result files remain in the local research archive. The original two result records preserve archived measurements; new aggregate reports separately record the actual model re-executions and exact prediction-hash matches. Exact minimized context/query datasets are included for rerunning and verifying the experiments. Local archive/prediction paths and original identity salts are omitted.

- [PROVENANCE.json](PROVENANCE.json) records the original artifact paths/hashes and the source checkout observed during packaging.
- [reference_code/](reference_code/) contains byte-identical copies of the two current archive driver scripts. Historical execution against those exact code bytes has not been established.
- [2024 experiment instructions](REPRODUCE_2024.md) gives the two historical inference commands. [Experimental methodology and limitations](REPRODUCTION.md) distinguishes frozen-input replay from rebuilding features from raw sources.
- [MANIFEST.sha256.json](MANIFEST.sha256.json) records checksums for the files in this package.

Verify the packaged evidence with standard Python; no model or data download is needed:

```powershell
python scripts/verify_results.py
```

This quick check validates package integrity and the committed regenerated reports. The two commands in the [2024 experiment instructions](REPRODUCE_2024.md) perform new model inference; they are the way to independently check the calculations on your machine.

## Model and data

The shared official checkpoint SHA-256 is `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`. The 89-sale experiment used a 1,000-row global flat-type context. The seven-specialist result used up to 10,000 context rows per type (43,004 actual rows across the seven specialists), with eight estimators and seed 20261020. No foundation weights were updated.

The exact model-ready inputs behind the archived scores are included for private research verification. The source reconciliation in [the input documentation](data/reproduction_2024/README.md) distinguishes the quarantined 16 October CSV from the separately acquired and approved 20 October research source used by the experiments. The quarantined source remains untouched. Original raw/protected layers, identity salts and pretrained weights are not bundled. The separate November CSVs belong to the optional 2026 benchmark and are not substituted for the historical inputs. Source licence and model/output-use conditions remain applicable.

Source: Housing & Development Board through data.gov.sg, [HDB resale registrations](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) and [quarterly HDB Resale Price Index](https://data.gov.sg/datasets/d_14f63e595975691e7c24a27ae4c07c79/view), under the [Singapore Open Data Licence](https://developers.data.gov.sg/open-data-licence), subject to its attribution and reserved-rights conditions. Dataset links identify the source, not an exact recreation of the historical snapshot.

The model and outputs are subject to the [TabPFN 3.5 license](notices/TABPFN35-LICENSE.txt), which limits commercial use. The TABPFN-3.5 Model is licensed by Prior Labs GmbH under the TABPFN-3.5 Non-Commercial License. Copyright © Prior Labs GmbH 2026. The included upstream license contains the full attribution and disclaimer terms. This private repository presents personal research for review and grants no commercial model or output rights. No project code license has been selected; repository access alone does not grant a license to reuse the project code.
