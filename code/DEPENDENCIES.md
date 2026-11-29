# Dependencies

Use Python 3.10. Create separate environments for the following stacks.

## STHGCN, SetRank and MCCR

PyTorch 2.7.0+cu128, torch-geometric 2.8.0, torch-sparse 0.6.18+pt27cu128, torch-scatter 2.1.2+pt27cu128, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.6.1 and PyYAML 6.0.2. Windows uses tzdata. A CUDA GPU is required for the STHGCN full pipeline.

```sh
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-sparse torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
python -m pip install -r code/requirements-sthgcn-verified.txt
python -m pip install scipy==1.13.1 tqdm==4.67.1
```

## LSTPM and MCCR

Linux Python 3.10, PyTorch 2.5.1+cu124, NumPy 1.26.4, scikit-learn 1.5.2, pandas 2.2.3, scipy 1.13.1, PyYAML 6.0.2 and tqdm 4.67.1.

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r code/requirements.txt
```

Keep the scikit-learn version when generating trajectory-group folds. See `requirements-pytorch-verified-lock.txt` for the package versions.

## DLCM

Use a separate CPU environment with TensorFlow 2.13.1 (compat.v1), NumPy 1.24.3, pandas 2.2.3, scipy 1.13.1 and scikit-learn 1.5.2.

```sh
python -m pip install tensorflow-cpu==2.13.1 numpy==1.24.3 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.5.2 PyYAML==6.0.2 tqdm==4.67.1
python code/run_dlcm.py --help
```

Run commands from the project root. Use `python run.py --help` for the STHGCN/LSTPM pipeline and explicit configuration/output arguments for baseline scripts.
