"""Étape 1 — Détection et ingestion des nouveaux lots de données.

Un « lot » déposé dans data/incoming/ peut être :
- un fichier de données DVF géolocalisé : *.csv ou *.csv.gz ;
- un fichier de référence *.url contenant l'adresse d'un fichier DVF publié
  (ex. https://files.data.gouv.fr/geo-dvf/latest/csv/2025/departements/77.csv.gz).
  Le pipeline télécharge alors lui-même le fichier : pratique pour déclencher
  la CI avec un commit de quelques octets.

Après contrôle qualité réussi, le lot est déplacé dans data/raw/ et fait
désormais partie du jeu d'entraînement.
"""
from __future__ import annotations

import logging
import shutil
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

PATTERNS = ("*.csv", "*.csv.gz")


def _glob(folder: Path, patterns) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(folder.glob(pattern))
    return sorted(files)


def resolve_references(incoming_dir: Path) -> list[Path]:
    """Télécharge les lots référencés par un fichier .url, puis supprime la référence."""
    downloaded = []
    for ref in _glob(incoming_dir, ("*.url",)):
        url = ref.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        suffix = ".csv.gz" if url.endswith(".gz") else ".csv"
        target = incoming_dir / (ref.stem + suffix)
        log.info("Téléchargement du lot %s depuis %s", target.name, url)
        req = urllib.request.Request(url, headers={"User-Agent": "pipeline-ml-estimation-77"})
        with urllib.request.urlopen(req, timeout=300) as r, open(target, "wb") as f:
            shutil.copyfileobj(r, f)
        ref.unlink()
        downloaded.append(target)
    return downloaded


def list_incoming(incoming_dir: Path) -> list[Path]:
    """Renvoie les lots en attente (après téléchargement des références .url)."""
    incoming_dir.mkdir(parents=True, exist_ok=True)
    resolve_references(incoming_dir)
    return _glob(incoming_dir, PATTERNS)


def list_raw(raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    return _glob(raw_dir, PATTERNS)


def archive(files: list[Path], raw_dir: Path) -> list[Path]:
    """Déplace les lots validés de data/incoming vers data/raw."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for f in files:
        target = raw_dir / f.name
        if target.exists():
            raise FileExistsError(f"Un lot nommé {f.name} existe déjà dans {raw_dir}")
        shutil.move(str(f), target)
        log.info("Lot intégré : %s -> %s", f.name, target)
        moved.append(target)
    return moved
