"""Étape 5 — Registre de modèles : sauvegarde, versionnement, chargement.

models/
  metadata.json            version en production, métriques, données utilisées
  model_maison.joblib      modèle servi pour les maisons
  model_appartement.joblib modèle servi pour les appartements
  communes.json            liste des communes (nom, coordonnées) pour l'app
reports/history.jsonl      historique de toutes les exécutions du pipeline
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

TYPES = {"Maison": "maison", "Appartement": "appartement"}


def model_path(models_dir: Path, type_local: str) -> Path:
    return models_dir / f"model_{TYPES[type_local]}.joblib"


def load_metadata(models_dir: Path) -> dict | None:
    p = models_dir / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_models(models_dir: Path) -> dict | None:
    if load_metadata(models_dir) is None:
        return None
    return {t: joblib.load(model_path(models_dir, t)) for t in TYPES}


def save(models_dir: Path, models: dict, metadata: dict, communes: list[dict]) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    prev = load_metadata(models_dir)
    metadata["version"] = (prev["version"] + 1) if prev else 1
    metadata["entraine_le"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for t, m in models.items():
        joblib.dump(m, model_path(models_dir, t), compress=3)
    (models_dir / "communes.json").write_text(
        json.dumps(communes, ensure_ascii=False, indent=1), encoding="utf-8")
    (models_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def append_history(reports_dir: Path, entry: dict) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
