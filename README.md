# Hard Hat Detection with YOLO26

Detecting workers **with** and **without** hard hats in construction-site images using a fine-tuned
[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) object detector, a building block for
automated PPE (personal protective equipment) compliance monitoring.

![Predictions on test images](results/predictions_grid.jpg)

**Test-set results (750 unseen images):**

| Precision | Recall | mAP@50 | mAP@50-95 | Inference (RTX 3060 Laptop) |
|---|---|---|---|---|
| **0.937** | **0.924** | **0.958** | **0.642** | ~7 ms / image |

At the threshold the apps actually run at (conf = 0.14, chosen for safety), **`no_helmet` recall is 0.965** on test
with precision 0.836. See [Operating threshold](#operating-threshold).

## Contents

- [Dataset](#dataset)
- [Dataset preparation](#dataset-preparation)
- [Model and training](#model-and-training)
- [Results](#results)
- [Inference: images, video, webcam](#inference-images-video-webcam)
- [Web demo (Gradio)](#web-demo-gradio)
- [Project structure](#project-structure)
- [Reproduce from scratch](#reproduce-from-scratch)

## Dataset

[Hard Hat Detection](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) (Kaggle, CC0):

- 5,000 PNG images of construction sites
- Bounding boxes in **Pascal VOC XML** format
- Original classes: `helmet`, `head`, `person`

## Dataset preparation

[scripts/prepare_dataset.py](scripts/prepare_dataset.py) converts the raw dataset into the format Ultralytics expects.

**1. Class mapping.** The task is simplified to *helmet vs. no helmet*:

| VOC label | YOLO id | YOLO name | Meaning |
|---|---|---|---|
| `helmet` | 0 | `helmet` | head wearing a hard hat |
| `head` | 1 | `no_helmet` | bare head (safety violation) |
| `person` | - | dropped | very few, inconsistently labelled boxes |

**2. VOC → YOLO box conversion.** Pascal VOC stores absolute pixel corners; YOLO stores the normalised box centre and size:

```text
VOC : <xmin> <ymin> <xmax> <ymax>                (pixels)
YOLO: <class> <x_center> <y_center> <width> <height>  (0-1, relative to image size)

x_center = (xmin + xmax) / 2 / W        width  = (xmax - xmin) / W
y_center = (ymin + ymax) / 2 / H        height = (ymax - ymin) / H
```

Boxes are clipped to the image and degenerate (zero-area) boxes are skipped.

**3. Train / val / test split** (70 / 15 / 15, random with seed 42):

| Split | Images | `helmet` boxes | `no_helmet` boxes |
|---|---|---|---|
| train | 3,500 | 13,198 | 4,084 |
| val | 750 | 2,823 | 806 |
| test | 750 | 2,945 | 895 |
| **total** | **5,000** | **18,966** | **5,785** |

The classes are imbalanced (about 3.3 helmets per bare head), which is worth keeping in mind when reading the per-class metrics.

**4. Folder structure and `data.yaml`:**

```text
data/hardhat/
├── data.yaml
├── images/
│   ├── train/   *.png
│   ├── val/     *.png
│   └── test/    *.png
└── labels/
    ├── train/   *.txt   (one line per box: class xc yc w h)
    ├── val/     *.txt
    └── test/    *.txt
```

```yaml
path: <absolute path>/data/hardhat
train: images/train
val: images/val
test: images/test

names:
  0: helmet
  1: no_helmet
```

## Model and training

**Model: YOLO26s** (small variant, ~10M parameters), pretrained on COCO and fine-tuned on this dataset.

- YOLO26 is the newest Ultralytics YOLO generation. Its NMS-free end-to-end head and improved small-object
  loss suit this dataset, where heads are often small and crowded.
- The *small* size balances accuracy and speed: noticeably better than *nano* on small heads, while still
  training comfortably on a 6 GB laptop GPU and running in real time on a webcam.

**Training config:** [configs/train.yaml](configs/train.yaml)

| Setting | Value |
|---|---|
| Pretrained weights | `yolo26s.pt` (COCO) |
| Image size | 640 |
| Epochs | 30 (early stopping, patience 10) |
| Batch size | 16 |
| Optimizer | auto (Ultralytics), cosine LR schedule |
| Augmentation | mosaic (off for last 10 epochs), HSV, flip, scale, translate |
| Mixed precision | yes (AMP) |
| Data loading | images cached to disk as `.npy`, 3 workers |
| Hardware | NVIDIA RTX 3060 Laptop GPU (6 GB), PyTorch 2.14 + CUDA 12.6, Ultralytics 8.4 |

**Training command:**

```bash
python scripts/train.py
# equivalent to the Ultralytics CLI:
yolo detect train cfg=configs/train.yaml
# or fully inline:
yolo detect train data=data/hardhat/data.yaml model=yolo26s.pt epochs=30 imgsz=640 batch=16
```

## Results

Training took **1.0 hour** for 30 epochs. The best checkpoint (epoch 26, chosen on validation mAP) was
then evaluated once on the held-out test split. All numbers below come from
[results/metrics.json](results/metrics.json), produced by `scripts/evaluate.py`.

### Metrics

| Split | Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| val | all | 0.903 | 0.911 | 0.929 | 0.606 |
| val | helmet | 0.944 | 0.918 | 0.961 | 0.633 |
| val | no_helmet | 0.862 | 0.903 | 0.896 | 0.579 |
| **test** | **all** | **0.937** | **0.924** | **0.958** | **0.642** |
| test | helmet | 0.955 | 0.937 | 0.970 | 0.649 |
| test | no_helmet | 0.919 | 0.910 | 0.946 | 0.635 |

- **Precision**: of the boxes the model predicts, the fraction that are correct.
- **Recall**: of the real heads in the images, the fraction the model finds.
- **mAP@50**: mean average precision, counting a box as correct when it overlaps the ground truth by at least 50% (IoU ≥ 0.5).
- **mAP@50-95**: the same metric averaged over stricter IoU thresholds from 0.5 to 0.95, so it also rewards precise box placement.

Note that Ultralytics reports precision and recall at the confidence threshold that maximises F1 for
that run, which is not the threshold a deployed app uses. The next section fixes that.

### Operating threshold

The live script and the web demo need one fixed confidence threshold, and in a safety application a
missed bare head is worse than a false alarm. [scripts/choose_threshold.py](scripts/choose_threshold.py)
therefore picks the threshold on the **validation** split that maximises the **F2 score of `no_helmet`**
(recall weighted twice as much as precision), writes it to [configs/inference.yaml](configs/inference.yaml),
and then measures the test split at exactly that threshold
([results/threshold.json](results/threshold.json)):

| Split | Class | Precision | Recall |
|---|---|---|---|
| val | helmet | 0.875 | 0.955 |
| val | no_helmet | 0.776 | 0.950 |
| **test** | helmet | 0.887 | 0.960 |
| **test** | **no_helmet** | **0.836** | **0.965** |

**Chosen threshold: conf = 0.14.** About 96 in 100 bare heads raise an alert, and about 1 alert in 6 is
a false alarm. For comparison, the previous default of 0.4 gave `no_helmet` precision 0.86 / recall
0.91 on val, missing roughly twice as many bare heads. Most remaining misses are very small or heavily
occluded heads in crowded scenes. To favour fewer false alarms instead, rerun with `--beta 1` (plain F1),
or pass `--conf` to `predict.py`.

| `no_helmet` on val | conf 0.14 | 0.25 | 0.40 | 0.50 |
|---|---|---|---|---|
| Precision | 0.776 | 0.817 | 0.857 | 0.879 |
| Recall | 0.950 | 0.932 | 0.907 | 0.881 |

### Training curves

Losses decrease steadily for both training and validation, with no sign of overfitting. Validation mAP
levels off over the last ~5 epochs. The visible step around epoch 20 is where mosaic augmentation is switched off for the final 10 epochs.

![Training curves](results/training/results.png)

### Ground truth vs. prediction (test images)

![Ground truth vs prediction](results/gt_vs_pred.jpg)

### Confusion matrix and PR curve (test split)

| Confusion matrix (normalised) | Precision-recall curve |
|---|---|
| ![Confusion matrix](results/test_eval/confusion_matrix_normalized.png) | ![PR curve](results/test_eval/BoxPR_curve.png) |

The model almost never confuses the two classes. At the confusion matrix's low confidence threshold,
99% of helmets and 98% of bare heads are detected with the correct label, and only about 1% of bare heads
are labelled `helmet`. Remaining errors are mostly missed detections or extra boxes on the background
(for example a round insulator mistaken for a helmet) rather than helmet ↔ no-helmet swaps.

More plots (F1 / P / R curves, validation-split plots, sample training batches) are in [results/](results/).

### Limitations

- The dataset mostly shows daytime construction sites with close-up, well-lit workers. Expect lower
  accuracy on night footage, CCTV angles or very distant workers.
- A cap, hood or hair can occasionally be mistaken for a helmet, and the reverse.
- The model detects *heads*, not whole people, so a worker whose head is hidden is not counted.

## Inference: images, video, webcam

The trained weights (20 MB) are published as a
[GitHub Release](https://github.com/alinajdi225/hard-hat-detection/releases/tag/v1.0) asset rather than
committed to git, so retraining doesn't grow the repository history. `predict.py` and `app.py` download
them to `weights/best.pt` on first use and verify the SHA-256 checksum. All scripts build their paths
from their own location, so they can be run from any folder. The default confidence threshold
comes from [configs/inference.yaml](configs/inference.yaml).

```bash
python scripts/predict.py --source path/to/image.jpg     # single image
python scripts/predict.py --source path/to/folder/       # folder of images
python scripts/predict.py --source path/to/video.mp4     # video file
python scripts/predict.py --source 0                     # real-time webcam (press q to quit)
```

On live sources a banner shows a **SAFETY ALERT** whenever a bare head is detected.

Or from Python:

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("site.jpg", conf=0.14)
results[0].show()
```

## Web demo (Gradio)

```bash
python app.py     # open http://127.0.0.1:7860
```

Upload an image (or use the webcam) to get the detections plus a safety status message.

## Project structure

```text
hard-hat-detection/
├── app.py                      # Gradio web demo
├── configs/
│   ├── train.yaml              # training hyper-parameters
│   └── inference.yaml          # operating confidence threshold (generated)
├── scripts/
│   ├── common.py               # project paths, weights download, threshold loading
│   ├── download_dataset.py     # download from Kaggle
│   ├── prepare_dataset.py      # VOC -> YOLO conversion, split, data.yaml
│   ├── train.py                # fine-tune YOLO26s
│   ├── evaluate.py             # metrics + result images
│   ├── choose_threshold.py     # pick the operating threshold on val, report test at it
│   └── predict.py              # image / video / webcam inference
├── weights/best.pt             # trained model (downloaded from the release, not in git)
├── results/                    # metrics.json, threshold.json, plots, prediction images
├── assets/                     # README images and demo examples
└── requirements.txt
```

## Reproduce from scratch

```bash
# 1. Environment (Python 3.10-3.12)
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # CUDA build
pip install -r requirements.txt

# 2. Data
python scripts/download_dataset.py
python scripts/prepare_dataset.py --src data/raw --dst data/hardhat

# 3. Train
python scripts/train.py

# 4. Choose the operating threshold (on val), then evaluate and create figures
python scripts/choose_threshold.py --weights runs/detect/hardhat/weights/best.pt
python scripts/evaluate.py --weights runs/detect/hardhat/weights/best.pt

# 5. Publish new weights as a release (then update WEIGHTS_URL / WEIGHTS_SHA256 in scripts/common.py)
gh release create v1.1 runs/detect/hardhat/weights/best.pt --title "Weights v1.1"
```

## Acknowledgements

- Dataset: [Hard Hat Detection](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) by andrewmvd (CC0)
- Model and training framework: [Ultralytics](https://github.com/ultralytics/ultralytics)
