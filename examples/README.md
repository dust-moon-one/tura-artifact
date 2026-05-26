# Examples

Run a one-image smoke test:

```bash
python scripts/smoke_test.py --config configs/coco_fasterrcnn_min1000.yaml --limit 1 --steps 5
```

Run untargeted TURA on the COCO Faster R-CNN configuration:

```bash
python scripts/run_tura_u.py --config configs/coco_fasterrcnn_min1000.yaml
```

Run targeted TURA on the same configuration:

```bash
python scripts/run_tura_t.py --config configs/coco_fasterrcnn_min1000.yaml
```

Aggregate the metrics from one run:

```bash
python scripts/aggregate_results.py --metrics-dir "$TURA_OUTPUT_ROOT/coco_fasterrcnn_min500/untargeted/tables"
```
