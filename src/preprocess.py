"""Étape 3 — Prétraitement : des lignes DVF brutes aux transactions exploitables.

Particularité du format DVF : une même vente (« mutation ») occupe plusieurs
lignes (une par local, par parcelle, par nature de culture…). On reconstruit
donc UNE ligne par vente, puis on applique les filtres métier.

Règles documentées :
- on garde uniquement nature_mutation == "Vente" ;
- on garde les ventes contenant exactement UN bien Maison ou Appartement
  (dépendances acceptées : garage, cave…), sans local commercial ;
  une vente de 3 appartements en bloc n'a pas un prix unitaire fiable ;
- surface_terrain = somme des parcelles distinctes de la vente (0 pour un appartement) ;
- valeurs aberrantes retirées par bornes métier (config.yaml > filters).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

BIENS = ["Maison", "Appartement"]
REF_DATE = pd.Timestamp("2020-01-01")


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def aggregate_mutations(raw: pd.DataFrame) -> pd.DataFrame:
    """Transforme les lignes DVF en une ligne par vente."""
    df = raw[raw["nature_mutation"] == "Vente"].copy()
    df["valeur_fonciere"] = _to_num(df["valeur_fonciere"])
    df["surface_terrain"] = _to_num(df["surface_terrain"])

    # composition de chaque vente
    compo = df.groupby("id_mutation")["type_local"].agg(
        n_biens=lambda s: int(s.isin(BIENS).sum()),
        n_dependances=lambda s: int((s == "Dépendance").sum()),
        n_commerces=lambda s: int(s.str.startswith("Local", na=False).sum()),
    )
    ok = compo[(compo["n_biens"] == 1) & (compo["n_commerces"] == 0)]

    # surface de terrain : parcelles × natures de culture distinctes
    terr = (
        df.dropna(subset=["surface_terrain"])
        .drop_duplicates(["id_mutation", "id_parcelle", "nature_culture", "surface_terrain"])
        .groupby("id_mutation")["surface_terrain"].sum()
        .rename("surface_terrain_totale")
    )

    biens = df[df["type_local"].isin(BIENS) & df["id_mutation"].isin(ok.index)]
    biens = biens.drop_duplicates("id_mutation")
    cols = ["id_mutation", "date_mutation", "valeur_fonciere", "code_postal",
            "code_commune", "nom_commune", "type_local", "surface_reelle_bati",
            "nombre_pieces_principales", "longitude", "latitude"]
    out = biens[cols].merge(ok[["n_dependances"]], left_on="id_mutation", right_index=True)
    out = out.merge(terr, left_on="id_mutation", right_index=True, how="left")

    out["surface_terrain"] = out.pop("surface_terrain_totale").fillna(0.0)
    out.loc[out["type_local"] == "Appartement", "surface_terrain"] = 0.0
    for c in ["surface_reelle_bati", "nombre_pieces_principales", "longitude", "latitude"]:
        out[c] = _to_num(out[c])
    out["date_mutation"] = pd.to_datetime(out["date_mutation"])
    return out.reset_index(drop=True)


def clean(tx: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Applique les filtres métier et renvoie le journal de nettoyage."""
    f = cfg["filters"]
    journal = {"ventes_initiales": int(len(tx))}

    def step(name: str, mask: pd.Series) -> None:
        nonlocal tx
        avant = len(tx)
        tx = tx[mask]
        journal[name] = int(avant - len(tx))

    step("sans_coordonnees", tx["longitude"].notna() & tx["latitude"].notna())
    step("sans_surface_ou_prix", tx["surface_reelle_bati"].gt(0) & tx["valeur_fonciere"].gt(0))
    step("prix_hors_bornes", tx["valeur_fonciere"].between(f["prix_min"], f["prix_max"]))
    smax = tx["type_local"].map(f["surface_max"])
    step("surface_hors_bornes", tx["surface_reelle_bati"].ge(f["surface_min"]) & tx["surface_reelle_bati"].le(smax))
    prix_m2 = tx["valeur_fonciere"] / tx["surface_reelle_bati"]
    step("prix_m2_hors_bornes", prix_m2.between(f["prix_m2_min"], f["prix_m2_max"]))
    tx = tx.copy()
    tx["nombre_pieces_principales"] = tx["nombre_pieces_principales"].fillna(
        (tx["surface_reelle_bati"] / 25).round().clip(lower=1))
    journal["ventes_finales"] = int(len(tx))
    return tx.reset_index(drop=True), journal


def build_dataset(files: list[Path], cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Lit tous les lots DVF, reconstruit les ventes et nettoie."""
    frames = [pd.read_csv(p, dtype=str, low_memory=False) for p in files]
    raw = pd.concat(frames, ignore_index=True)
    tx = aggregate_mutations(raw)
    tx, journal = clean(tx, cfg)
    journal["fichiers"] = [p.name for p in files]
    log.info("Jeu de données : %s", journal)
    return tx, journal


def add_time(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()
    tx["mois_depuis_2020"] = (tx["date_mutation"] - REF_DATE).dt.days / 30.44
    return tx


def chrono_split(tx: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpage chronologique : les ventes les plus récentes servent de test."""
    tx = tx.sort_values("date_mutation").reset_index(drop=True)
    cut = int(len(tx) * (1 - test_fraction))
    return tx.iloc[:cut].copy(), tx.iloc[cut:].copy()


def log_target(y: pd.Series) -> np.ndarray:
    return np.log(y.to_numpy(dtype=float))
