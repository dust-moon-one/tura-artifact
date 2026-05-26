# TURA Artifact

This repository contains the artifact for reproducing the main experiments of the submitted paper. It includes the implementation of TURA-U and TURA-T, configuration files, and scripts for evaluating relation-level attack success and object-preservation metrics.

The artifact is anonymized for peer review. Author names, affiliations, identifying paths, experiment outputs, model weights, datasets, scheduler scripts, and paper-generation files are not included.

## Repository Layout

```text
configs/                 Sample dataset, detector, and attack configs
scripts/                 Download, run, smoke-test, and aggregation entry points
src/tura/attacks/        Targeted and untargeted TURA implementations
src/tura/data/           Dataset path checks and image loading
src/tura/metrics/        Object, relation, stealth, and mAP metrics
src/tura/models/         Detector, SGG oracle, and LPIPS wrappers
src/tura/pipeline/       Attack runner, evaluation, and result export
checkpoints/README.md    Checkpoint download and placement notes
examples/README.md       Minimal example commands
INSTALL.md               Python environment setup
DATA.md                  COCO, VOC, and KITTI preparation
requirements.txt         Python dependency list
pyproject.toml           Editable install metadata
```

## Quick Start

Install the environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
pip install -r requirements.txt
```

Set local roots:

```bash
export TURA_DATA_ROOT=/path/to/datasets
export TURA_MODEL_ROOT=/path/to/checkpoints
export TURA_OUTPUT_ROOT=/path/to/outputs
```

Prepare data and checkpoints following `DATA.md` and `checkpoints/README.md`.

Run TURA-U:

```bash
python scripts/run_tura_u.py --config configs/coco_fasterrcnn_min1000.yaml
```

Run TURA-T:

```bash
python scripts/run_tura_t.py --config configs/coco_fasterrcnn_min1000.yaml
```

Aggregate one completed run:

```bash
python scripts/aggregate_results.py --metrics-dir "$TURA_OUTPUT_ROOT/coco_fasterrcnn_min500/untargeted/tables"
```

## Main Experiment Commands

```bash
python scripts/run_tura_u.py --config configs/coco_fasterrcnn_min1000.yaml
python scripts/run_tura_t.py --config configs/coco_fasterrcnn_min1000.yaml
python scripts/run_tura_u.py --config configs/voc_fasterrcnn.yaml
python scripts/run_tura_t.py --config configs/voc_fasterrcnn.yaml
python scripts/run_tura_u.py --config configs/kitti_fasterrcnn.yaml
python scripts/run_tura_t.py --config configs/kitti_fasterrcnn.yaml
```

For a small sanity check, reduce the number of images and attack steps:

```bash
python scripts/smoke_test.py --config configs/coco_fasterrcnn_min1000.yaml --limit 1 --steps 5
```

## What Is Not Included

- Dataset files
- Pretrained model weights
- Generated adversarial images or metric outputs
- Visualization utilities and figures
- Batch-scheduler scripts
- Paper source, drafts, compiled PDFs, and paper-generation assets
- Git history from the development repository

The pipeline in this package writes JSON and CSV metrics only.

