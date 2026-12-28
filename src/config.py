"""Project settings, read once from configs/config.yaml."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
SEED = CONFIG["seed"]
TARGET = CONFIG["target"]


def path(name):
    """Full path of an entry under `paths` in the config."""
    return ROOT / CONFIG["paths"][name]
