"""Application web d'estimation : formulaire HTML + API JSON.

    python -m app.app                 # http://localhost:5000
    gunicorn app.app:app -b 0.0.0.0:8000

Routes :
  GET  /              formulaire
  POST /              résultat de l'estimation
  POST /api/predict   {"type_local": "Maison", "code_commune": "77288", "surface_reelle_bati": 95,
                       "nombre_pieces_principales": 5, "surface_terrain": 400, "n_dependances": 1}
  GET  /health        état + version du modèle servi
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.preprocess import REF_DATE
from src.registry import load_metadata, load_models
from src.train import INPUT_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

app = Flask(__name__)
MODELS = load_models(MODELS_DIR)
META = load_metadata(MODELS_DIR)
COMMUNES = json.loads((MODELS_DIR / "communes.json").read_text(encoding="utf-8"))
COMMUNES_BY_CODE = {c["code_commune"]: c for c in COMMUNES}


class SaisieInvalide(ValueError):
    pass


def estimer(data: dict) -> dict:
    type_local = data.get("type_local")
    if type_local not in MODELS:
        raise SaisieInvalide("type_local doit être 'Maison' ou 'Appartement'")
    commune = COMMUNES_BY_CODE.get(str(data.get("code_commune", "")))
    if commune is None:
        raise SaisieInvalide("code_commune inconnu (commune de Seine-et-Marne attendue)")
    try:
        surface = float(data["surface_reelle_bati"])
        pieces = int(data.get("nombre_pieces_principales") or max(1, round(surface / 25)))
        terrain = float(data.get("surface_terrain") or 0) if type_local == "Maison" else 0.0
        dep = int(data.get("n_dependances") or 0)
    except (KeyError, TypeError, ValueError) as e:
        raise SaisieInvalide(f"saisie numérique invalide : {e}") from e
    if not 9 <= surface <= 600:
        raise SaisieInvalide("surface habitable attendue entre 9 et 600 m²")

    X = pd.DataFrame([{
        "surface_reelle_bati": surface, "nombre_pieces_principales": pieces,
        "surface_terrain": terrain, "n_dependances": dep,
        "longitude": float(data.get("longitude") or commune["longitude"]),
        "latitude": float(data.get("latitude") or commune["latitude"]),
        "mois_depuis_2020": (pd.Timestamp.now() - REF_DATE).days / 30.44,
        "code_commune": commune["code_commune"],
    }])[INPUT_COLUMNS]
    prix = float(MODELS[type_local].predict(X)[0])
    err = META["resultats"][type_local]["test"]["erreur_relative_mediane"]
    return {
        "prix_estime": round(prix, -3),
        "fourchette": [round(prix * (1 - err), -3), round(prix * (1 + err), -3)],
        "prix_m2": round(prix / surface),
        "commune": commune["nom_commune"],
        "type_local": type_local,
        "modele": META["resultats"][type_local]["modele_retenu"],
        "version_modele": META["version"],
    }


@app.route("/", methods=["GET", "POST"])
def index():
    resultat, erreur = None, None
    if request.method == "POST":
        try:
            resultat = estimer(request.form.to_dict())
        except SaisieInvalide as e:
            erreur = str(e)
    return render_template("index.html", communes=COMMUNES, meta=META,
                           resultat=resultat, erreur=erreur, saisie=request.form)


@app.post("/api/predict")
def api_predict():
    try:
        return jsonify(estimer(request.get_json(force=True) or {}))
    except SaisieInvalide as e:
        return jsonify({"erreur": str(e)}), 400


@app.get("/health")
def health():
    return jsonify({"statut": "ok", "version_modele": META["version"],
                    "entraine_le": META["entraine_le"], "periode_donnees": META["periode"],
                    "ventes": META["ventes"]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
