"""
Evaluate a trained model and produce the figures used in the README.

Outputs (in results/):
    metrics.json              precision / recall / mAP50 / mAP50-95, overall and per class,
                              for the val and test splits
    test_eval/                Ultralytics plots on the test split (PR curve, confusion matrix, ...)
    predictions/              test images with predicted boxes drawn
    predictions_grid.jpg      a 3x3 collage of those predictions
    gt_vs_pred.jpg            ground truth (left) vs prediction (right) for a few test images

Usage
-----
    python scripts/evaluate.py --weights runs/detect/hardhat/weights/best.pt
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from common import DATA_YAML, RESULTS, alert_conf, resolve

COLORS = {0: (60, 180, 75), 1: (40, 40, 230), 2: (230, 160, 40)}  # BGR: green, red, blue


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="runs/detect/hardhat/weights/best.pt")
    p.add_argument("--data", default=str(DATA_YAML))
    p.add_argument("--out", default=str(RESULTS))
    p.add_argument("--n-images", type=int, default=9)
    p.add_argument("--conf", type=float, default=None,
                   help="threshold for the prediction images (default: configs/inference.yaml)")
    p.add_argument("--seed", type=int, default=7, help="picks the sample images (7 = the ones in the README)")
    p.add_argument("--skip-metrics", action="store_true", help="Only regenerate the prediction images")
    return p.parse_args()


def metrics_dict(m, names):
    box = m.box
    per_class = {}
    for i, c in enumerate(box.ap_class_index):
        per_class[names[int(c)]] = {
            "precision": round(float(box.p[i]), 4),
            "recall": round(float(box.r[i]), 4),
            "mAP50": round(float(box.ap50[i]), 4),
            "mAP50-95": round(float(box.ap[i]), 4),
        }
    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50-95": round(float(box.map), 4),
        "per_class": per_class,
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
    }


def draw_boxes(img, boxes, names, label_conf=None):
    for j, (cls, x1, y1, x2, y2) in enumerate(boxes):
        color = COLORS.get(cls, (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = names[cls] + (f" {label_conf[j]:.2f}" if label_conf is not None else "")
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, y1), color, -1)
        cv2.putText(img, text, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def read_gt(label_path, w, h):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            c, xc, yc, bw, bh = line.split()
            xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
            boxes.append((int(c), int(xc - bw / 2), int(yc - bh / 2), int(xc + bw / 2), int(yc + bh / 2)))
    return boxes


def tile(images, cols, size=416):
    resized = [cv2.resize(im, (size, size)) for im in images]
    while len(resized) % cols:
        resized.append(np.zeros_like(resized[0]))
    rows = [np.hstack(resized[i:i + cols]) for i in range(0, len(resized), cols)]
    return np.vstack(rows)


def main():
    args = parse_args()
    args.data = str(resolve(args.data))
    conf = alert_conf() if args.conf is None else args.conf
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(resolve(args.weights)))
    names = model.names

    # ---- 1. Metrics on val and test --------------------------------------------------------
    results = {}
    for split in () if args.skip_metrics else ("val", "test"):
        m = model.val(data=args.data, split=split, project=str(out.resolve()), name=f"{split}_eval",
                      exist_ok=True, plots=True, verbose=False, workers=2)
        results[split] = metrics_dict(m, names)
        print(f"{split}: {json.dumps({k: v for k, v in results[split].items() if k != 'per_class'})}")
    if results:
        (out / "metrics.json").write_text(json.dumps(results, indent=2))

    # ---- 2. Prediction images on random test samples ---------------------------------------
    root = Path(yaml.safe_load(Path(args.data).read_text())["path"])
    test_imgs = sorted((root / "images" / "test").glob("*.*"))
    random.Random(args.seed).shuffle(test_imgs)
    sample = test_imgs[: args.n_images]

    pred_dir = out / "predictions"
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir()

    preds, comparisons = [], []
    for img_path in sample:
        r = model.predict(img_path, conf=conf, verbose=False)[0]
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        pb = [(int(c), *map(int, xyxy)) for c, xyxy in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]
        pred_img = draw_boxes(img.copy(), pb, names, r.boxes.conf.tolist())
        cv2.imwrite(str(pred_dir / f"{img_path.stem}.jpg"), pred_img)
        preds.append(pred_img)

        gt_img = draw_boxes(img.copy(), read_gt(root / "labels" / "test" / f"{img_path.stem}.txt", w, h), names)
        comparisons += [gt_img, pred_img]

    cv2.imwrite(str(out / "predictions_grid.jpg"), tile(preds, cols=3))
    grid = tile(comparisons[:8], cols=2)
    header = np.full((40, grid.shape[1], 3), 255, np.uint8)
    half = grid.shape[1] // 2
    for x, text in ((0, "Ground truth"), (half, "Prediction")):
        cv2.putText(header, text, (x + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.imwrite(str(out / "gt_vs_pred.jpg"), np.vstack([header, grid]))
    print(f"\nSaved metrics and figures to {out.resolve()}")


if __name__ == "__main__":
    main()
