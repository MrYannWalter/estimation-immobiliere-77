"""Chargement de la configuration et des chemins du projet."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # chemins absolus à partir de la racine du dépôt
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    return cfg
