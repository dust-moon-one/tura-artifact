# Installation

This artifact requires Python 3.10 or newer and a PyTorch installation compatible with your CUDA or CPU environment.

## Basic Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
pip install -r requirements.txt
```

For detector backends that use Hugging Face Transformers or Ultralytics, the required packages are listed in `requirements.txt`.

## Environment Variables

Set these variables before downloading assets or running experiments:

```bash
export TURA_DATA_ROOT=/path/to/datasets
export TURA_MODEL_ROOT=/path/to/checkpoints
export TURA_OUTPUT_ROOT=/path/to/outputs
```

The paths above are examples. Use local paths on your machine. Do not commit datasets, checkpoints, logs, or outputs to the repository.

## Smoke Test

After preparing data and checkpoints, run:

```bash
python scripts/smoke_test.py --config configs/coco_fasterrcnn_min1000.yaml --limit 1 --steps 5
```

The smoke test should create a small metrics-only output under `TURA_OUTPUT_ROOT`.
