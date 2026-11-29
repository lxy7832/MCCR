# MCCR

Mobility Context Candidate Refinement reranks frozen STHGCN or LSTPM candidates using a base score and 15 mobility-context features.

## Layout

`data/`: eight raw CSV files for NYC and five Massive-STEPS cities. `configs/protocol_inputs/`: fixed Palembang partitions, OOF assignment and protocol inputs. `code/src/`: models, Context15, LOO, scaling, scorers, ranking and metrics. `code/configs/`: formal configurations and four baseline configurations. `code/experiments/`: analysis and comparison entry points. `code/vendor/` and `licenses/`: third-party implementations and notices. `results/historical/`: historical experiment evidence; `results/recomputed/`: separate validation/statistical/timing outputs.

## Environment

Python3.10. STHGCN uses PyTorch2.7.0+cu128 and matching torch-geometric/torch-scatter/torch-sparse; see `code/requirements-sthgcn-verified.txt`. LSTPM preprocessing requires NumPy1.26.4 and scikit-learn1.5.2; see `code/requirements-pytorch-verified-lock.txt`. Use separate environments for the two backbones. Install `code/requirements-baselines.txt` for LightGBM4.6.0. DLCM runtime requirements are in `code/DEPENDENCIES.md`.

## Raw data, preprocessing and training

Run commands from the MCCR directory. Outputs must be outside the source directory.

```sh
python run.py --backbone sthgcn --city palembang --seed 1 --check-only
python run.py --backbone lstpm --city palembang --seed 0 --check-only
python run.py --backbone sthgcn --city palembang --seed 1 --stage preprocess --output ../sthgcn_run
python run.py --backbone lstpm --city palembang --seed 0 --stage preprocess --output ../lstpm_run
python run.py --backbone sthgcn --city palembang --seed 1 --stage all --output ../sthgcn_run
python run.py --backbone lstpm --city palembang --seed 0 --stage all --output ../lstpm_run
```

The unified raw-data pipeline binds the packaged Palembang protocols. Stage choices are `preprocess`, `base`, `oof`, `mccr`, `evaluate`, `all`; each includes prerequisites and reuses completed outputs. STHGCN preprocessing includes graph construction. Training builds Base and three-fold OOF predictions, fits TRAIN-only scaling and the MCCR listwise scorer, then evaluates frozen TEST queries. MCCR changes only candidate ordering and preserves the remaining base ranking. Model-specific prediction entry points are `code/export_predictions.py`, `code/run_lstpm.py` and `train/infer_sthgcn_full.py`; consult their `--help` for explicit configurations and checkpoints.

## Shared-feature baselines

Provide an external `paper_k20.yaml` whose paths resolve formal frozen assets:

```sh
python code/experiments/run_shared_baselines.py --baseline-config code/configs/baselines/LinearDirect.json --config /path/to/paper_k20.yaml --city nyc --seed 1 --output /path/to/output/linear.json
```

Replace `LinearDirect.json` with `LogisticPointwise.json`, `LambdaMART.json` or `AdditiveFusion.json`. All four methods train on OOF inputs and evaluate TEST once; each writes JSON.

## Bootstrap and latency

```sh
python code/experiments/run_lstpm_bootstrap.py --source-project /path/to/original_mccr --output /path/to/output/bootstrap
python code/experiments/run_latency.py --source-project /path/to/original_mccr --output /path/to/output/latency
```

The source project supplies formal configuration templates and frozen experiment assets. Bootstrap uses seed42 and10000 paired query draws without LSTPM training; output includes `lstpm_bootstrap_results.json`. Latency uses NYC seed1 K20, batch1, ten scorer warmups and three complete query passes with CUDA synchronization. It includes candidate sorting, Context15, scaler/transfer/scorer and reranking, excluding backbone inference and offline setup. `latency_results.json` records mean/P50/P95/standard deviation, query count and environment. Existing4041-query measurements are retained; timings depend on current machine load.

## Results and sources

`PROVENANCE.md` maps paper tables and figures to JSON and source hashes. `results/source_manifest.json` records original files; `results/raw_data_manifest.json` hashes the eight raw CSV files. Historical values retain original precision. Newly calculated statistics, four NYC seed1 baseline validation outputs and current timing measurements are stored separately. Original input-ablation numeric files are not included where no source was found.

Raw CSV data and protocol inputs are included directly. Full frozen model assets, checkpoints, scorers/scalers, OOF/TEST caches and generated preprocessing data are excluded. Contact the authors for frozen assets and additional city/seed inputs. Verify the release with `SHA256SUMS.txt`.
