# Checkpoints

Pretrained model weights are not included in this repository.

Set the checkpoint root before running experiments:

```bash
export TURA_MODEL_ROOT=/path/to/checkpoints
```

Detector weights can be warmed up or downloaded through the detector wrappers:

```bash
python scripts/download_detectors.py --root "$TURA_MODEL_ROOT" --model fasterrcnn
```

LPIPS weights:

```bash
python scripts/download_lpips.py --root "$TURA_MODEL_ROOT"
```

SGG oracle assets:

```bash
python scripts/download_sgg.py --root "$TURA_MODEL_ROOT" --checkpoint-name sgtr_vg_new.pth
```

If the SGG checkpoint is obtained from an external official source, place it at:

```text
$TURA_MODEL_ROOT/sgtr_vg_new.pth
```

Do not commit `.pth`, `.pt`, or other checkpoint files.
