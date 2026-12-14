"""Feature engineering : le « prix au m² de référence » du quartier.

Le sujet recommande un prix au m² de référence par zone. On en calcule deux :
- prix_m2_voisins : médiane du prix au m² des k ventes les plus proches
  (même type de bien), calculée par distance GPS (formule de haversine) ;
- prix_m2_commune : médiane du prix au m² de la commune, lissée vers la
  médiane globale quand la commune a peu de ventes.

Anti-fuite de données : ces références sont apprises UNIQUEMENT sur le jeu
d'entraînement (méthode fit). Pendant l'entraînement, chaque vente est exclue
de son propre voisinage (leave-one-out), sinon le modèle « verrait » sa réponse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import BallTree

NUM_FEATURES = [
    "surface_reelle_bati", "nombre_pieces_principales", "surface_terrain",
    "n_dependances", "longitude", "latitude", "mois_depuis_2020",
]
OUT_FEATURES = NUM_FEATURES + ["surface_par_piece", "prix_m2_voisins", "prix_m2_commune"]


class ReferencePrixM2(BaseEstimator, TransformerMixin):
    """Ajoute les prix au m² de référence (voisinage + commune)."""

    def __init__(self, k: int = 15, lissage: int = 20):
        self.k = k
        self.lissage = lissage

    # y est le log du prix (TransformedTargetRegressor) -> on revient en euros
    def _prix_m2(self, X: pd.DataFrame, y) -> np.ndarray:
        return np.exp(np.asarray(y, dtype=float)) / X["surface_reelle_bati"].to_numpy(dtype=float)

    def fit(self, X: pd.DataFrame, y):
        pm2 = self._prix_m2(X, y)
        self.coords_ = np.radians(X[["latitude", "longitude"]].to_numpy(dtype=float))
        self.pm2_ = pm2
        self.tree_ = BallTree(self.coords_, metric="haversine")
        self.global_ = float(np.median(pm2))
        g = pd.DataFrame({"c": X["code_commune"].to_numpy(), "p": pm2}).groupby("c")["p"]
        med, n = g.median(), g.size()
        # lissage bayésien simple : peu de ventes -> on se rapproche de la médiane globale
        self.commune_ = ((med * n + self.global_ * self.lissage) / (n + self.lissage)).to_dict()
        return self

    def _voisins(self, X: pd.DataFrame, exclure_soi: bool) -> np.ndarray:
        pts = np.radians(X[["latitude", "longitude"]].to_numpy(dtype=float))
        k = min(self.k + int(exclure_soi), len(self.pm2_))
        _, idx = self.tree_.query(pts, k=k)
        if exclure_soi:
            idx = idx[:, 1:]
        return np.median(self.pm2_[idx], axis=1)

    def _assemble(self, X: pd.DataFrame, voisins: np.ndarray) -> pd.DataFrame:
        out = X[NUM_FEATURES].astype(float).copy()
        out["surface_par_piece"] = X["surface_reelle_bati"] / X["nombre_pieces_principales"].clip(lower=1)
        out["prix_m2_voisins"] = voisins
        out["prix_m2_commune"] = X["code_commune"].map(self.commune_).fillna(self.global_).to_numpy()
        return out[OUT_FEATURES]

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        return self._assemble(X, self._voisins(X, exclure_soi=True))

    def transform(self, X):
        return self._assemble(X, self._voisins(X, exclure_soi=False))

    def get_feature_names_out(self, input_features=None):
        return np.array(OUT_FEATURES)
