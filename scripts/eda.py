"""Analyse exploratoire (EDA) : graphiques + chiffres clés dans reports/.

    python scripts/eda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.ingest import list_raw  # noqa: E402
from src.preprocess import build_dataset  # noqa: E402

COULEURS = {"Maison": "#2457d6", "Appartement": "#e07b39"}


def main() -> None:
    cfg = load_config()
    out = cfg["paths"]["reports_dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tx, journal = build_dataset(list_raw(cfg["paths"]["raw_dir"]), cfg)
    tx["prix_m2"] = tx["valeur_fonciere"] / tx["surface_reelle_bati"]
    tx["trimestre"] = tx["date_mutation"].dt.to_period("Q").astype(str)

    resume = {"nettoyage": journal, "par_type": {}}
    for t, g in tx.groupby("type_local"):
        resume["par_type"][t] = {
            "ventes": int(len(g)),
            "prix_median": float(g["valeur_fonciere"].median()),
            "surface_mediane": float(g["surface_reelle_bati"].median()),
            "prix_m2_median": round(float(g["prix_m2"].median())),
            "terrain_median": float(g["surface_terrain"].median()),
        }
    top = (tx.groupby("nom_commune").agg(ventes=("id_mutation", "size"), prix_m2=("prix_m2", "median"))
             .query("ventes >= 50").sort_values("prix_m2", ascending=False))
    resume["communes_plus_cheres"] = top.head(5).round(0).to_dict(orient="index")
    resume["communes_moins_cheres"] = top.tail(5).round(0).to_dict(orient="index")
    (cfg["paths"]["reports_dir"] / "eda_resume.json").write_text(
        json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. distribution des prix
    fig, ax = plt.subplots(figsize=(8, 4))
    for t, g in tx.groupby("type_local"):
        ax.hist(g["valeur_fonciere"] / 1000, bins=80, range=(0, 900), alpha=.6, label=t, color=COULEURS[t])
    ax.set(xlabel="Prix de vente (k€)", ylabel="Nombre de ventes", title="Distribution des prix — Seine-et-Marne")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "distribution_prix.png", dpi=120); plt.close(fig)

    # 2. prix vs surface
    fig, ax = plt.subplots(figsize=(8, 5))
    for t, g in tx.groupby("type_local"):
        s = g.sample(min(len(g), 3000), random_state=0)
        ax.scatter(s["surface_reelle_bati"], s["valeur_fonciere"] / 1000, s=4, alpha=.3, label=t, color=COULEURS[t])
    ax.set(xlabel="Surface habitable (m²)", ylabel="Prix (k€)", xlim=(0, 300), ylim=(0, 1200),
           title="Prix en fonction de la surface")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "prix_vs_surface.png", dpi=120); plt.close(fig)

    # 3. carte du prix au m²
    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(tx["longitude"], tx["latitude"], c=tx["prix_m2"].clip(1000, 6000), s=2, cmap="viridis")
    fig.colorbar(sc, label="Prix au m² (€)")
    ax.set(title="Prix au m² par localisation", xlabel="Longitude", ylabel="Latitude")
    fig.tight_layout(); fig.savefig(out / "carte_prix_m2.png", dpi=120); plt.close(fig)

    # 4. évolution trimestrielle du prix au m² médian
    fig, ax = plt.subplots(figsize=(8, 4))
    for t, g in tx.groupby("type_local"):
        s = g.groupby("trimestre")["prix_m2"].median()
        ax.plot(s.index, s.values, marker="o", label=t, color=COULEURS[t])
    ax.set(ylabel="Prix au m² médian (€)", title="Évolution du prix au m² médian")
    ax.tick_params(axis="x", rotation=45); ax.legend(); fig.tight_layout()
    fig.savefig(out / "evolution_prix_m2.png", dpi=120); plt.close(fig)
    print(json.dumps(resume["par_type"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
