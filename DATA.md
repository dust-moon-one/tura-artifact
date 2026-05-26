# Data Preparation

Datasets are not included in this artifact. Prepare each dataset under `TURA_DATA_ROOT` and keep the files outside Git.

## COCO

```bash
python scripts/download_coco.py --root "$TURA_DATA_ROOT/COCO"
```

Expected layout:

```text
$TURA_DATA_ROOT/COCO/
├── images/val2017/
└── annotations/instances_val2017.json
```

## VOC

```bash
python scripts/download_voc.py --root "$TURA_DATA_ROOT/VOC"
```

Expected layout:

```text
$TURA_DATA_ROOT/VOC/
└── VOCdevkit/VOC2007/
    ├── Annotations/
    ├── JPEGImages/
    └── ImageSets/Main/test.txt
```

## KITTI

```bash
python scripts/download_kitti.py --root "$TURA_DATA_ROOT/KITTI"
```

Expected layout:

```text
$TURA_DATA_ROOT/KITTI/
├── images/training/image_2/
├── labels/training/label_2/
└── ImageSets/
```

The dataset layout checks are implemented in `src/tura/data/dataset_paths.py`.
