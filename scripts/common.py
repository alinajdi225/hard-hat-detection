"""
Shared paths and settings for the scripts and the Gradio app.

Every path is built from this file's location, so the scripts work from any current folder.
The trained weights are not stored in git: they are downloaded from the GitHub Release on first use.
"""

import hashlib
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "best.pt"
CONFIGS = ROOT / "configs"
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
DATA_YAML = ROOT / "data" / "hardhat" / "data.yaml"
INFERENCE_CFG = CONFIGS / "inference.yaml"

# Published as a GitHub Release asset (each retrain = new release tag, git history stays small).
WEIGHTS_URL = "https://github.com/alinajdi225/hard-hat-detection/releases/download/v1.0/best.pt"
WEIGHTS_SHA256 = "e8e68b77929358603c176a25bb0053d151fc8b2dfdc14c19b6c3b473d5049a1c"


def from_root(path) -> Path:
    """A path from a config file: relative paths are relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def resolve(path) -> Path:
    """A path typed on the command line: as given if it exists there, otherwise from the project root."""
    p = Path(path)
    return p.resolve() if p.exists() else from_root(p)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_weights(path=WEIGHTS) -> Path:
    """Return the weights path, downloading the release weights first if the default file is missing."""
    path = resolve(path)
    if path.exists():
        return path
    if path != WEIGHTS:
        raise SystemExit(f"Weights not found: {path}")
    print(f"Downloading trained weights to {path} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    if sha256(tmp) != WEIGHTS_SHA256:
        tmp.unlink()
        raise SystemExit("Downloaded weights failed the checksum check; please try again.")
    tmp.replace(path)
    return path


def alert_conf() -> float:
    """Operating confidence threshold, chosen on the val split by scripts/choose_threshold.py."""
    return float(yaml.safe_load(INFERENCE_CFG.read_text())["conf"])
