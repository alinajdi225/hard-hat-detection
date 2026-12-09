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

CFG = Path("configs/train.yaml")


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
    # Ultralytics nests relative project paths under its own runs dir; make it absolute.
    cfg["project"] = str(Path(cfg.get("project", "runs/detect")).resolve())
    print(f"Model: {model_name}\nConfig: {cfg}")
    model = YOLO(model_name)          # downloads the COCO-pretrained weights on first use
    model.train(**cfg)

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nBest weights: {best}")


if __name__ == "__main__":
    main()
