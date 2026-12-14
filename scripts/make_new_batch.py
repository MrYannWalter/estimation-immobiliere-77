"""Prépare un NOUVEAU lot de données dans data/incoming/ (démonstration de la phase B).

Trois façons de faire :

1) Référence à un fichier DVF publié (le pipeline le téléchargera lui-même) :
       python scripts/make_new_batch.py --year 2025
   -> crée data/incoming/dvf_77_2025.url

   ou fichier DVF déjà téléchargé :
       python scripts/make_new_batch.py --from-file ~/Downloads/77.csv.gz --name dvf_77_2025.csv.gz

2) Lot généré (si aucun fichier réel n'est disponible) : on ré-échantillonne des
   ventes existantes, on les décale dans le temps et on applique une évolution de prix
       python scripts/make_new_batch.py --synthetic --n 3000 --drift 0.02

Ensuite : git add data/incoming && git commit -m "nouveau lot" && git push
-> GitHub Actions relance tout le pipeline jusqu'au redéploiement.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.ingest import list_raw  # noqa: E402


def from_file(src: Path, name: str, incoming: Path) -> Path:
    target = incoming / name
    shutil.copy(src, target)
    return target


DVF_URL = "https://files.data.gouv.fr/geo-dvf/latest/csv/{year}/departements/{dep}.csv.gz"


def reference(year: int, dep: str, incoming: Path) -> Path:
    target = incoming / f"dvf_{dep}_{year}.url"
    target.write_text(DVF_URL.format(year=year, dep=dep) + "\n", encoding="utf-8")
    return target


def synthetic(n: int, drift: float, seed: int, incoming: Path, raw_dir: Path) -> Path:
    rng = np.random.default_rng(seed)
    latest = list_raw(raw_dir)[-1]
    df = pd.read_csv(latest, dtype=str, low_memory=False)
    muts = df["id_mutation"].dropna().unique()
    keep = rng.choice(muts, size=min(n, len(muts)), replace=False)
    lot = df[df["id_mutation"].isin(keep)].copy()
    # décalage d'un an et évolution de prix (+drift) avec un bruit réaliste par vente
    dates = pd.to_datetime(lot["date_mutation"]) + pd.DateOffset(years=1)
    lot["date_mutation"] = dates.dt.strftime("%Y-%m-%d")
    bruit = pd.Series(rng.normal(1 + drift, 0.03, len(keep)), index=keep)
    v = pd.to_numeric(lot["valeur_fonciere"], errors="coerce") * lot["id_mutation"].map(bruit)
    lot["valeur_fonciere"] = v.round(0).astype("Int64").astype(str).replace("<NA>", "")
    lot["id_mutation"] = "SYN-" + lot["id_mutation"]
    annee = dates.dt.year.max()
    target = incoming / f"lot_synthetique_{annee}.csv.gz"
    lot.to_csv(target, index=False)
    return target


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, help="année DVF à référencer (fichier .url)")
    ap.add_argument("--from-file", type=Path)
    ap.add_argument("--name", default=None, help="nom du lot dans data/incoming/")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=3000, help="nombre de ventes du lot généré")
    ap.add_argument("--drift", type=float, default=0.02, help="évolution des prix appliquée")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    incoming = cfg["paths"]["incoming_dir"]
    incoming.mkdir(parents=True, exist_ok=True)
    if a.year:
        out = reference(a.year, cfg["zone"]["departement"], incoming)
    elif a.from_file:
        out = from_file(a.from_file, a.name or a.from_file.name, incoming)
    elif a.synthetic:
        out = synthetic(a.n, a.drift, a.seed, incoming, cfg["paths"]["raw_dir"])
    else:
        ap.error("choisir --year, --from-file ou --synthetic")
    print(f"Nouveau lot prêt : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
