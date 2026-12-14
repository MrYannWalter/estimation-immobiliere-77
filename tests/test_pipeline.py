"""Tests unitaires : prétraitement, qualité, features et API."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features import OUT_FEATURES, ReferencePrixM2
from src.preprocess import aggregate_mutations, clean
from src.ingest import list_incoming
from src.quality import QualityError, check_batch

ROOT = Path(__file__).resolve().parent.parent


def ligne(mut, type_local, surface=None, terrain=None, parcelle="P1", culture="sols", valeur="200000"):
    return {"id_mutation": mut, "date_mutation": "2024-03-01", "nature_mutation": "Vente",
            "valeur_fonciere": valeur, "code_postal": "77000", "code_commune": "77288",
            "nom_commune": "Melun", "id_parcelle": parcelle, "type_local": type_local,
            "surface_reelle_bati": surface, "nombre_pieces_principales": "4" if surface else None,
            "nature_culture": culture, "surface_terrain": terrain,
            "longitude": "2.66", "latitude": "48.54"}


def test_une_vente_par_mutation_et_terrain_sans_doublon():
    raw = pd.DataFrame([
        ligne("A", "Maison", "100", "300"),
        ligne("A", "Dépendance", None, "300"),                     # même parcelle répétée
        ligne("A", None, None, "200", parcelle="P2", culture="jardins"),
        ligne("B", "Appartement", "50", None),
        ligne("B", "Appartement", "40", None),                     # vente de 2 appartements : exclue
    ]).astype(str).replace("None", np.nan)
    tx = aggregate_mutations(raw)
    assert list(tx["id_mutation"]) == ["A"]
    assert tx.loc[0, "surface_terrain"] == 500        # 300 + 200, pas 800
    assert tx.loc[0, "n_dependances"] == 1


def test_filtres_metier():
    cfg = load_config()
    tx = pd.DataFrame({
        "type_local": ["Maison", "Maison", "Appartement"],
        "valeur_fonciere": [250000.0, 1.0, 150000.0],
        "surface_reelle_bati": [100.0, 100.0, 50.0],
        "nombre_pieces_principales": [4.0, 4.0, np.nan],
        "longitude": [2.6, 2.6, 2.6], "latitude": [48.5, 48.5, 48.5],
    })
    out, journal = clean(tx, cfg)
    assert len(out) == 2 and journal["prix_hors_bornes"] == 1
    assert out["nombre_pieces_principales"].notna().all()


def test_qualite_refuse_colonne_manquante(tmp_path):
    cfg = load_config()
    f = tmp_path / "lot.csv"
    pd.DataFrame({"id_mutation": ["x"]}).to_csv(f, index=False)
    with pytest.raises(QualityError):
        check_batch(f, cfg)


def test_reference_prix_m2_sans_fuite():
    rng = np.random.default_rng(0)
    n = 60
    X = pd.DataFrame({
        "surface_reelle_bati": rng.uniform(40, 150, n), "nombre_pieces_principales": 4,
        "surface_terrain": 0.0, "n_dependances": 0, "mois_depuis_2020": 40.0,
        "longitude": rng.uniform(2.5, 2.8, n), "latitude": rng.uniform(48.4, 48.7, n),
        "code_commune": rng.choice(["77288", "77445"], n),
    })
    y = np.log(X["surface_reelle_bati"] * rng.uniform(2000, 4000, n))
    ref = ReferencePrixM2(k=5)
    train_out = ref.fit_transform(X, y)
    assert list(train_out.columns) == OUT_FEATURES
    # en entraînement, une vente ne fait pas partie de son propre voisinage
    pm2 = np.exp(y) / X["surface_reelle_bati"]
    assert not np.allclose(train_out["prix_m2_voisins"], pm2)


@pytest.mark.skipif(not (ROOT / "models" / "metadata.json").exists(), reason="pas de modèle entraîné")
def test_api():
    from app.app import app
    c = app.test_client()
    assert c.get("/health").json["statut"] == "ok"
    r = c.post("/api/predict", json={"type_local": "Maison", "code_commune": "77288",
                                     "surface_reelle_bati": 100, "surface_terrain": 400})
    assert r.status_code == 200 and 50_000 < r.json["prix_estime"] < 2_000_000
    assert c.post("/api/predict", json={"type_local": "Château"}).status_code == 400


def test_lot_reference_url_telecharge(tmp_path):
    source = tmp_path / "source.csv.gz"
    pd.DataFrame({"id_mutation": ["x"]}).to_csv(source, index=False)
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "dvf_77_2099.url").write_text(source.as_uri() + "\n", encoding="utf-8")
    lots = list_incoming(incoming)
    assert [p.name for p in lots] == ["dvf_77_2099.csv.gz"]
    assert not (incoming / "dvf_77_2099.url").exists()
