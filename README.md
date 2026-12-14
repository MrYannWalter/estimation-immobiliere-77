# Estimation immobilière — Seine-et-Marne (77)

Projet de machine learning de bout en bout (EADL2 3IL, module *Machine Learning et modélisation des données*) :
prédire le prix de vente d'une **maison** ou d'un **appartement** à partir de ses caractéristiques et de sa localisation,
avec un **pipeline automatisé** qui, à chaque nouveau lot de données, relance tout jusqu'au redéploiement.

```
nouvelles données → contrôle qualité → prétraitement → réentraînement → évaluation → artefact versionné → redéploiement
```

## Démarrage rapide

```bash
git clone <url-du-depot> && cd estimation-immobiliere-77
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

pytest -q                    # tests
python -m app.app            # application sur http://localhost:5000
python scripts/eda.py        # graphiques d'exploration dans reports/figures/
python -m src.pipeline --force   # ré-entraîner localement
```

API :
```bash
curl -X POST localhost:5000/api/predict -H "Content-Type: application/json" \
  -d '{"type_local":"Maison","code_commune":"77288","surface_reelle_bati":100,"nombre_pieces_principales":5,"surface_terrain":400}'
curl localhost:5000/health
```

## Phase B — démontrer le pipeline automatique

```bash
# lot réel : simple référence au fichier DVF publié (la CI le télécharge elle-même) …
python scripts/make_new_batch.py --year 2025          # crée data/incoming/dvf_77_2025.url
# … ou fichier DVF déjà téléchargé …
python scripts/make_new_batch.py --from-file ~/Downloads/77.csv.gz --name dvf_77_2025.csv.gz
# … ou lot généré
python scripts/make_new_batch.py --synthetic --n 3000 --drift 0.02

git add data/incoming && git commit -m "Nouveau lot de données" && git push
```

Le push d'un fichier dans `data/incoming/` déclenche le workflow **`pipeline-ml`** (`.github/workflows/pipeline.yml`) :

| # | Étape | Où |
|---|---|---|
| 1 | Détection / ingestion du nouveau lot (téléchargement si référence `.url`) | `src/ingest.py` |
| 2 | Contrôles qualité (schéma, département, manquants, dates) — **bloque** si KO | `src/quality.py` |
| 3 | Prétraitement (1 ligne par vente, filtres métier) | `src/preprocess.py` |
| 4 | Réentraînement Maison / Appartement (linéaire vs Random Forest vs Gradient Boosting) | `src/train.py` |
| 5 | Évaluation vs modèle en production, sur des ventes qu'aucun des deux n'a vues | `src/pipeline.py` |
| 6 | Artefact versionné : commit `models/`, tag `model-vN`, release GitHub | workflow |
| 7 | Redéploiement : image Docker `ghcr.io/<owner>/<repo>:vN` + smoke test (+ hook Render optionnel) | workflow |

On peut aussi lancer le workflow à la main : onglet **Actions → pipeline-ml → Run workflow**.

## Données

- **DVF géolocalisées** (Demandes de valeurs foncières, DGFiP) — data.gouv.fr, fichiers `geo-dvf/latest/csv/<année>/departements/77.csv.gz`.
- Filtres : `nature_mutation = Vente`, ventes d'**un seul** bien Maison/Appartement, bornes de prix, de surface et de prix au m² (`config.yaml`).

## Arborescence

```
config.yaml                 paramètres (zone, filtres, split, seuil de promotion)
data/raw/                   lots DVF intégrés
data/incoming/              dépôt des nouveaux lots (déclencheur)
src/                        pipeline (ingest, quality, preprocess, features, train, registry, pipeline)
app/                        application Flask (formulaire + API)
models/                     modèle en production + metadata.json (version, métriques)
reports/                    latest_run.json, history.jsonl, figures EDA
scripts/                    eda.py, make_new_batch.py
tests/                      tests unitaires
.github/workflows/          pipeline CI/CD
Dockerfile                  image de l'application
```
