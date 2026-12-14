"""
Convert the Hard Hat Detection dataset (Pascal VOC XML) to YOLO format.

What it does
------------
1. Reads every XML annotation in <src>/annotations and the matching image in <src>/images.
2. Converts each bounding box from VOC (xmin, ymin, xmax, ymax in pixels) to
   YOLO (class x_center y_center width height, normalised to 0-1).
3. Splits the images into train / val / test (70 / 15 / 15 by default, fixed seed).
4. Writes the Ultralytics folder structure and a data.yaml file.

Class mapping (simplified "helmet vs. no helmet" task)
-------------------------------------------------------
    VOC label  ->  YOLO id  name
    helmet     ->  0        helmet      (head wearing a hard hat)
    head       ->  1        no_helmet   (bare head, safety violation)
    person     ->  dropped by default (only a few hundred boxes, labelled inconsistently)

Use --keep-person to keep it as a third class (id 2).

Usage
-----
    python scripts/prepare_dataset.py --src data/raw --dst data/hardhat
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root, so defaults work from any folder

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=ROOT / "data" / "raw",
                   help="Folder containing 'annotations/' and 'images/' from Kaggle")
    p.add_argument("--dst", type=Path, default=ROOT / "data" / "hardhat", help="Output YOLO dataset folder")
    p.add_argument("--val", type=float, default=0.15, help="Validation fraction")
    p.add_argument("--test", type=float, default=0.15, help="Test fraction")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-person", action="store_true", help="Keep the 'person' class as id 2")
    return p.parse_args()


def find_subdir(root: Path, name: str) -> Path:
    """Locate e.g. 'annotations' even if the archive was extracted one level deeper."""
    direct = root / name
    if direct.is_dir():
        return direct
    for d in root.rglob(name):
        if d.is_dir():
            return d
    raise FileNotFoundError(f"Could not find a '{name}' folder under {root}")


def voc_to_yolo(xml_path: Path, class_map: dict[str, int]) -> tuple[str, list[str], Counter]:
    """Return (image filename, list of YOLO label lines, per-class counter)."""
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    w = float(root.findtext("size/width"))
    h = float(root.findtext("size/height"))

    lines, counts = [], Counter()
    for obj in root.iter("object"):
        name = obj.findtext("name").strip().lower()
        if name not in class_map:
            continue
        box = obj.find("bndbox")
        xmin = max(0.0, float(box.findtext("xmin")))
        ymin = max(0.0, float(box.findtext("ymin")))
        xmax = min(w, float(box.findtext("xmax")))
        ymax = min(h, float(box.findtext("ymax")))
        if xmax <= xmin or ymax <= ymin:  # skip degenerate boxes
            continue
        xc, yc = (xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h
        bw, bh = (xmax - xmin) / w, (ymax - ymin) / h
        lines.append(f"{class_map[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        counts[name] += 1
    return filename, lines, counts


def main() -> None:
    args = parse_args()
    ann_dir = find_subdir(args.src, "annotations")
    img_dir = find_subdir(args.src, "images")

    class_map = {"helmet": 0, "head": 1}
    names = ["helmet", "no_helmet"]
    if args.keep_person:
        class_map["person"] = 2
        names.append("person")

    xml_files = sorted(ann_dir.glob("*.xml"))
    print(f"Found {len(xml_files)} annotation files in {ann_dir}")

    random.Random(args.seed).shuffle(xml_files)
    n = len(xml_files)
    n_test, n_val = int(n * args.test), int(n * args.val)
    split_of = {}
    for i, x in enumerate(xml_files):
        split_of[x] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    if args.dst.exists():
        shutil.rmtree(args.dst)
    for s in SPLITS:
        (args.dst / "images" / s).mkdir(parents=True)
        (args.dst / "labels" / s).mkdir(parents=True)

    stats = {s: {"images": 0, "boxes": Counter()} for s in SPLITS}
    missing = 0
    for xml_path in xml_files:
        filename, lines, counts = voc_to_yolo(xml_path, class_map)
        img_path = img_dir / filename
        if not img_path.exists():
            img_path = img_dir / f"{xml_path.stem}.png"
        if not img_path.exists():
            missing += 1
            continue
        s = split_of[xml_path]
        shutil.copy2(img_path, args.dst / "images" / s / img_path.name)
        # Images with no kept objects still get an (empty) label file = background image.
        (args.dst / "labels" / s / f"{img_path.stem}.txt").write_text("\n".join(lines))
        stats[s]["images"] += 1
        stats[s]["boxes"].update(counts)

    yaml_text = (
        f"# Hard Hat Detection - YOLO format (generated by scripts/prepare_dataset.py)\n"
        f"path: {args.dst.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"names:\n" + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(names))
    )
    (args.dst / "data.yaml").write_text(yaml_text)

    summary = {s: {"images": v["images"], "boxes": dict(v["boxes"])} for s, v in stats.items()}
    (args.dst / "split_summary.json").write_text(json.dumps(summary, indent=2))

    print("\nSplit summary:")
    for s in SPLITS:
        print(f"  {s:5s}: {stats[s]['images']:5d} images  boxes={dict(stats[s]['boxes'])}")
    if missing:
        print(f"WARNING: {missing} annotations had no matching image and were skipped")
    print(f"\ndata.yaml written to {args.dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
