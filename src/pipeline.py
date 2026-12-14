"""Orchestrateur du pipeline complet.

    python -m src.pipeline            # traite les nouveaux lots de data/incoming/
    python -m src.pipeline --force    # ré-entraîne même sans nouveau lot

Chaîne exécutée (identique en local et dans GitHub Actions) :
 1. détection des nouveaux lots         (src/ingest.py)
 2. contrôles qualité                   (src/quality.py)    -> bloque si KO
 3. prétraitement                       (src/preprocess.py)
 4. (ré)entraînement Maison/Appartement (src/train.py)
 5. évaluation vs modèle en production  (même jeu de test)  -> promotion ou rejet
 6. packaging de l'artefact versionné   (src/registry.py)
 Le redéploiement de l'application est ensuite fait par la CI
 (.github/workflows/pipeline.yml) si un nouveau modèle a été promu.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import pandas as pd

from . import ingest, quality, registry
from .config import load_config
from .preprocess import add_time, build_dataset, chrono_split
from .train import INPUT_COLUMNS, fit_named, metrics, select_and_fit

log = logging.getLogger("pipeline")


def communes_reference(tx: pd.DataFrame) -> list[dict]:
    g = tx.groupby(["code_commune", "nom_commune"]).agg(
        code_postal=("code_postal", lambda s: s.mode().iat[0]),
        latitude=("latitude", "median"), longitude=("longitude", "median"),
        ventes=("id_mutation", "size")).reset_index()
    g = g.sort_values("nom_commune")
    return g.to_dict(orient="records")


def split_for_comparison(data: pd.DataFrame, prod_meta: dict | None, test_fraction: float):
    """Choisit un jeu de test que NI le modèle en production NI le candidat n'ont vu.

    - Premier entraînement : découpage chronologique classique (les 20 % les plus récents).
    - Ré-entraînement : le test est pris dans les ventes POSTÉRIEURES à la période
      connue du modèle en production (la 2e moitié de ces nouvelles ventes) ; la 1re moitié
      enrichit l'entraînement du candidat. La comparaison est ainsi équitable : le
      modèle en production n'a jamais vu ces ventes de test.
    """
    if prod_meta is None:
        return chrono_split(data, test_fraction)
    fin_connue = pd.Timestamp(prod_meta["periode"][1])
    nouvelles = data[data["date_mutation"] > fin_connue].sort_values("date_mutation")
    if len(nouvelles) < 100:   # trop peu de ventes récentes : repli sur le découpage classique
        return chrono_split(data, test_fraction)
    coupe = nouvelles["date_mutation"].iloc[len(nouvelles) // 2]
    return data[data["date_mutation"] < coupe].copy(), data[data["date_mutation"] >= coupe].copy()


def gh_output(**kv) -> None:
    """Expose des variables aux étapes suivantes de GitHub Actions."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            for k, v in kv.items():
                f.write(f"{k}={v}\n")


def run(force: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    P = cfg["paths"]
    tol = cfg["training"]["tolerance_degradation"]
    seed = cfg["training"]["random_state"]

    # 1. nouveaux lots ?
    incoming = ingest.list_incoming(P["incoming_dir"])
    prod_meta = registry.load_metadata(P["models_dir"])
    if not incoming and prod_meta and not force:
        log.info("Aucun nouveau lot dans %s : rien à faire.", P["incoming_dir"])
        gh_output(promoted="false", version=prod_meta["version"])
        return {"statut": "rien_a_faire"}

    # 2. qualité (le pipeline s'arrête ici si un lot est mauvais)
    rapports_qualite = [quality.check_batch(f, cfg) for f in incoming]
    ingest.archive(incoming, P["raw_dir"])

    # 3. prétraitement de TOUTES les données disponibles
    files = ingest.list_raw(P["raw_dir"])
    tx, journal = build_dataset(files, cfg)
    tx = add_time(tx)
    P["processed_file"].parent.mkdir(parents=True, exist_ok=True)
    tx.to_csv(P["processed_file"], index=False)

    # 4-5. entraînement + évaluation, type par type
    prod_models = registry.load_models(P["models_dir"])
    resultats, finals, decision = {}, {}, True
    for type_local in registry.TYPES:
        data = tx[tx["type_local"] == type_local]
        train, test = split_for_comparison(data, prod_meta, cfg["split"]["test_fraction"])
        log.info("%s : %d ventes d'entraînement, %d de test (à partir du %s)",
                 type_local, len(train), len(test), test["date_mutation"].min().date())
        best, model, validation = select_and_fit(train, seed)
        m_new = metrics(test["valeur_fonciere"], model.predict(test[INPUT_COLUMNS]))
        r = {"modele_retenu": best, "validation": validation, "test": m_new,
             "n_train": len(train), "n_test": len(test),
             "debut_test": str(test["date_mutation"].min().date())}
        if prod_models:
            m_old = metrics(test["valeur_fonciere"], prod_models[type_local].predict(test[INPUT_COLUMNS]))
            r["test_modele_production"] = m_old
            ok = m_new["MAE"] <= m_old["MAE"] * (1 + tol)
            r["promotion_ok"] = ok
            decision &= ok
        resultats[type_local] = r
        finals[type_local] = (best, data)

    entry = {"date": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
             "nouveaux_lots": rapports_qualite, "nettoyage": journal,
             "resultats": resultats, "promu": decision,
             "version_precedente": prod_meta["version"] if prod_meta else None}

    # 6. promotion : ré-entraînement sur toutes les données puis sauvegarde versionnée
    if decision:
        models = {t: fit_named(best, data, seed) for t, (best, data) in finals.items()}
        meta = registry.save(P["models_dir"], models, {
            "zone": cfg["zone"], "fichiers": journal["fichiers"],
            "periode": [str(tx["date_mutation"].min().date()), str(tx["date_mutation"].max().date())],
            "ventes": int(len(tx)), "resultats": resultats,
        }, communes_reference(tx))
        entry["version"] = meta["version"]
        log.info("Nouveau modèle promu : version %s", meta["version"])
    else:
        entry["version"] = prod_meta["version"]
        log.warning("Modèle candidat REJETÉ : le modèle en production est conservé.")

    entry["duree_s"] = round(time.time() - t0, 1)
    registry.append_history(P["reports_dir"], entry)
    (P["reports_dir"] / "latest_run.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    gh_output(promoted=str(decision).lower(), version=entry["version"])
    return entry


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="ré-entraîner même sans nouveau lot")
    args = ap.parse_args()
    try:
        run(force=args.force)
    except quality.QualityError as e:
        log.error("Contrôle qualité en échec : %s", e)
        sys.exit(2)


if __name__ == "__main__":
    main()
