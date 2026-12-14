"""
Fine-tune a pretrained Ultralytics YOLO model on the hard-hat dataset.

All hyper-parameters live in configs/train.yaml so the run is reproducible.
Any key can be overridden from the command line, e.g.:

    python scripts/train.py                       # use configs/train.yaml
    python scripts/train.py epochs=10 batch=8     # quick override

Equivalent Ultralytics CLI command:

    yolo detect train cfg=configs/train.yaml
"""

import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

from common import CONFIGS, from_root

CFG = CONFIGS / "train.yaml"


def parse_value(v: str):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def main() -> None:
    cfg = yaml.safe_load(CFG.read_text())
    for arg in sys.argv[1:]:
        k, _, v = arg.partition("=")
        cfg[k] = parse_value(v)

    model_name = cfg.pop("model")
    # Paths in the config are relative to the project root, not the current folder.
    # (Ultralytics would also nest a relative project path under its own runs dir.)
    cfg["data"] = str(from_root(cfg["data"]))
    cfg["project"] = str(from_root(cfg.get("project", "runs/detect")))
    print(f"Model: {model_name}\nConfig: {cfg}")
    model = YOLO(model_name)          # downloads the COCO-pretrained weights on first use
    model.train(**cfg)

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nBest weights: {best}")


if __name__ == "__main__":
    main()
