# MCCR

Mobility Context Candidate Refinement for Next POI Recommendation reranks a frozen STHGCN or LSTPM candidate list using the base score and 15 mobility-context features. It preserves candidate membership and the base ranking outside Top-K.

## Repository

| Directory | Contents |
| --- | --- |
| `code/` | Backbones, MCCR, baseline implementations and analysis entry points |
| `configs/protocol_inputs/` | Palembang fixed partitions, OOF assignment and protocol inputs |
| `data/` | Eight upstream CSV tables; see [data/README.md](data/README.md) |
| `experiments/`, `train/` | Palembang STHGCN pipeline and training helpers |
| `results/historical/` | Historical experiment evidence |
| `results/recomputed/` | Separate recalculations, baseline validation and timing outputs |
| `licenses/` | Required third-party license texts |

## Installation

Use Python 3.10 and separate STHGCN and LSTPM environments. Install the CUDA-specific PyTorch and graph wheels before numerical requirements. Exact commands and the separate DLCM environment are in [code/DEPENDENCIES.md](code/DEPENDENCIES.md).

```sh
# STHGCN: activate a Python 3.10 environment first
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-sparse torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
python -m pip install -r code/requirements-sthgcn-verified.txt
python -m pip install scipy==1.13.1 tqdm==4.67.1
```

```sh
# LSTPM: use a separate Python 3.10 environment
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r code/requirements.txt
```

`code/requirements-pytorch-verified-lock.txt` records the historical Linux stack, including graph wheels; use matching wheel indexes rather than treating CUDA packages as platform-independent. Keep scikit-learn 1.5.2 for LSTPM trajectory-group folds. For the four shared-feature baselines, additionally install `code/requirements-baselines.txt`.

## Raw data and the Palembang pipeline

Run all commands from the repository root and write generated outputs outside it. The unified complete raw-data route is bound to **Palembang K=20, STHGCN seed 1 or LSTPM seed 0**. Other city configurations and research entry points are retained; this route does not establish independent validation of all six cities.

```sh
python code/read_raw_data.py --data-path data --city palembang
python run.py --backbone sthgcn --city palembang --seed 1 --check-only
python run.py --backbone lstpm --city palembang --seed 0 --check-only
```

Run each backbone in its matching environment:

```sh
python run.py --backbone sthgcn --city palembang --seed 1 --stage preprocess --output ../sthgcn_run
python run.py --backbone lstpm --city palembang --seed 0 --stage preprocess --output ../lstpm_run
python run.py --backbone sthgcn --city palembang --seed 1 --stage all --output ../sthgcn_run
python run.py --backbone lstpm --city palembang --seed 0 --stage all --output ../lstpm_run
```

Stages are `preprocess`, `base`, `oof`, `mccr`, `evaluate`, `all`; each includes prerequisites and reuses completed outputs. STHGCN preprocessing builds the graph. The full route trains Base and three-fold OOF models, fits TRAIN-only scaling and the MCCR listwise scorer, and evaluates TEST. Inspect the result paths printed by the pipeline.

## Frozen-model inference and external assets

Raw CSVs and the packaged Palembang protocol are included. Full frozen checkpoints, scorers/scalers, OOF/TEST predictions and generated preprocessing data are external. Request these assets and their formal city/seed branch configurations from the authors; there is no packaged download endpoint.

Frozen-weight inference uses a branch JSON with `roots`, `resources` and input hashes. Each root is resolved relative to that JSON; each resource names a root and a path. Supply the actual external branch configuration:

```sh
python code/run_mccr.py --config ../frozen_assets/branch.json --output ../inference_run
```

`code/export_predictions.py` and `code/run_lstpm.py` expose backbone prediction commands; use their `--help` to supply the matching checkpoints/configurations.

The shared-feature experiments use `code/configs/paper_k20.yaml`. Set `MCCR_ASSET_ROOT` to the supplied frozen `MCCR_PROJECT` asset directory (shell environment variable), or set `paths.project_root` relative to an external copy of the YAML. Its data, OOF, TEST, freeze-manifest and hyperparameter paths must match the actual supplied asset layout. The environment override changes resource location only, not the experimental protocol.

## Four shared-feature baselines

After installing `code/requirements-baselines.txt` and providing frozen assets:

```sh
python code/experiments/run_shared_baselines.py --baseline-config code/configs/baselines/LinearDirect.json --config code/configs/paper_k20.yaml --city nyc --seed 1 --output ../baseline_run/linear.json
```

Replace `LinearDirect.json` with `LogisticPointwise.json`, `LambdaMART.json` or `AdditiveFusion.json`. All four fit on OOF inputs and evaluate TEST once. These are new-run outputs, separate from preserved historical paper results.

## Bootstrap and latency

These commands need the external original source-project layout, including `nextpoi/POI_Code` configuration templates and `nextpoi/POI_Data` frozen assets. A clone of this repository alone is insufficient. Pass the supplied project root explicitly:

```sh
python code/experiments/run_lstpm_bootstrap.py --source-project ../original_mccr --output ../bootstrap_run
python code/experiments/run_latency.py --source-project ../original_mccr --output ../latency_run
```

Bootstrap uses seed 42 and 10,000 paired query draws without retraining LSTPM; it writes `lstpm_bootstrap_results.json`. Latency uses NYC seed 1, K=20, batch size 1, ten warmups and three complete query passes with CUDA synchronization. It includes sorting, Context15, scaler/transfer/scorer and reranking, and excludes backbone inference and offline setup. Existing 4,041-query measurements remain in `results/`; rerunning these commands is optional.

## Paper results and provenance

[PROVENANCE.md](PROVENANCE.md) maps Tables 2–8 and Figure 2 to result files, metrics and seeds. `results/source_manifest.json` retains original source identifiers and SHA256 values; `results/raw_data_manifest.json` identifies the eight raw CSVs. `results/recomputed/table6_input_ablation.json` retains all 90 calculation units separately from available historical Table 6 values. Missing historical BaseScoreOnly evidence is not relabeled as recovered paper evidence.

`external://mccr-source/` identifiers denote omitted original-project assets, not paths inside this repository. See PROVENANCE for resolution and hash conventions. `SHA256SUMS.txt` checks the current delivered files, excluding itself.

## Third-party sources

Adapted [STHGCN](https://github.com/alipay/Spatio-Temporal-Hypergraph-Model) code is distributed under its upstream Apache-2.0 license. The complete Apache-2.0 terms are retained in `licenses/LibCity_LICENSE`; the same terms apply to the packaged [LibCity](https://github.com/LibCity/Bigscity-LibCity) / [LSTPM](https://github.com/NLPWM-WHU/LSTPM) implementation. LibCity source identity and local adapter changes are recorded in `code/src/lstpm_nyc_runtime/lstpm_adapter.py`. [DLCM](https://github.com/QingyaoAi/Deep-Listwise-Context-Model-for-Ranking-Refinement) license terms and its distinct copyright statement remain in `licenses/DLCM_LICENSE`. Preserve original source copyright and license headers when redistributing these components. No new license is assigned to MCCR as a whole.

[Massive-STEPS](https://github.com/cruiseresearchgroup/Massive-STEPS) is the source of the Main5 CSV data. Its code repository identifies Apache-2.0 as its code license; this does not establish a license grant for the CSV datasets. Data provenance and upstream usage terms are described in [data/README.md](data/README.md), which grants no additional data rights.
