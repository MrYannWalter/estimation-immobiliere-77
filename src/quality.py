"""Étape 2 — Contrôles qualité d'un lot de données DVF.

Bloque le pipeline (exception) si le lot est inexploitable : schéma incorrect,
trop peu de lignes, coordonnées massivement manquantes, mauvais département.
Produit aussi un petit rapport (manquants, valeurs aberrantes) pour la traçabilité.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


class QualityError(Exception):
    """Lot de données refusé par le contrôle qualité."""


def read_dvf(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, low_memory=False)


def check_batch(path: Path, cfg: dict) -> dict:
    q = cfg["quality"]
    df = read_dvf(path)
    report: dict = {"fichier": path.name, "lignes": int(len(df))}

    missing_cols = [c for c in q["required_columns"] if c not in df.columns]
    if missing_cols:
        raise QualityError(f"{path.name} : colonnes manquantes {missing_cols}")

    if len(df) < q["min_rows"]:
        raise QualityError(f"{path.name} : seulement {len(df)} lignes (< {q['min_rows']})")

    dep = cfg["zone"]["departement"]
    hors_zone = (~df["code_commune"].str.startswith(dep)).mean()
    report["part_hors_zone"] = round(float(hors_zone), 4)
    if hors_zone > 0.01:
        raise QualityError(f"{path.name} : {hors_zone:.1%} de lignes hors du département {dep}")

    coords_na = df["longitude"].isna().mean()
    report["part_coords_manquantes"] = round(float(coords_na), 4)
    if coords_na > q["max_missing_coords"]:
        raise QualityError(f"{path.name} : {coords_na:.1%} de coordonnées manquantes")

    dates = pd.to_datetime(df["date_mutation"], errors="coerce")
    if dates.isna().mean() > 0.01:
        raise QualityError(f"{path.name} : dates illisibles")
    report["periode"] = [str(dates.min().date()), str(dates.max().date())]

    valeurs = pd.to_numeric(df["valeur_fonciere"], errors="coerce")
    report["part_valeur_manquante"] = round(float(valeurs.isna().mean()), 4)
    biens = df["type_local"].isin(cfg["filters"]["types"])
    report["lignes_maison_appartement"] = int(biens.sum())
    report["valeur_mediane"] = float(valeurs[biens].median())

    log.info("Qualité OK pour %s : %s", path.name, report)
    return report
