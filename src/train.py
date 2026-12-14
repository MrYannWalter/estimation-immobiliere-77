"""Étape 4 — Entraînement : un modèle par type de bien (Maison / Appartement).

Pour chaque type, trois candidats sont comparés :
- baseline : régression linéaire (sur variables standardisées) ;
- Random Forest ;
- Gradient Boosting (HistGradientBoostingRegressor de scikit-learn).

Le modèle apprend log(prix) (les prix ont une distribution très étalée ;
le log rend l'erreur relative : se tromper de 20 000 € compte plus sur un
studio que sur une villa). Les métriques sont toujours calculées en euros.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import ReferencePrixM2

log = logging.getLogger(__name__)

INPUT_COLUMNS = [
    "surface_reelle_bati", "nombre_pieces_principales", "surface_terrain",
    "n_dependances", "longitude", "latitude", "mois_depuis_2020", "code_commune",
]


def candidates(random_state: int) -> dict:
    def wrap(*steps):
        return TransformedTargetRegressor(
            regressor=Pipeline([("ref", ReferencePrixM2()), *steps]),
            func=np.log, inverse_func=np.exp,
        )

    return {
        "regression_lineaire": wrap(("scale", StandardScaler()), ("model", LinearRegression())),
        "random_forest": wrap(("model", RandomForestRegressor(
            n_estimators=120, min_samples_leaf=5, max_features=0.5,
            n_jobs=-1, random_state=random_state))),
        "gradient_boosting": wrap(("model", HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=random_state))),
    }


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 0),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 0),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "erreur_relative_mediane": round(float(np.median(ape)), 4),
        "part_a_moins_de_15pct": round(float((ape < 0.15).mean()), 4),
        "n": int(len(y_true)),
    }


def select_and_fit(train: pd.DataFrame, random_state: int, val_fraction: float = 0.2):
    """Compare les candidats sur une validation chronologique (fin du jeu d'entraînement),
    puis ré-entraîne le meilleur sur tout le jeu d'entraînement."""
    train = train.sort_values("date_mutation")
    cut = int(len(train) * (1 - val_fraction))
    tr, va = train.iloc[:cut], train.iloc[cut:]
    resultats = {}
    for name, model in candidates(random_state).items():
        model.fit(tr[INPUT_COLUMNS], tr["valeur_fonciere"])
        resultats[name] = metrics(va["valeur_fonciere"], model.predict(va[INPUT_COLUMNS]))
        log.info("  validation %-20s %s", name, resultats[name])
    best = min(resultats, key=lambda n: resultats[n]["MAE"])
    model = candidates(random_state)[best]
    model.fit(train[INPUT_COLUMNS], train["valeur_fonciere"])
    return best, model, resultats


def fit_named(name: str, data: pd.DataFrame, random_state: int):
    model = candidates(random_state)[name]
    model.fit(data[INPUT_COLUMNS], data["valeur_fonciere"])
    return model


def importance_lineaire(model) -> dict:
    """Coefficients (standardisés) de la baseline, pour l'interprétation."""
    reg = model.regressor_.named_steps["model"]
    names = model.regressor_.named_steps["ref"].get_feature_names_out()
    return {n: round(float(c), 4) for n, c in zip(names, reg.coef_)}
