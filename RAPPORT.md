# Rapport — Estimation du prix immobilier en Seine-et-Marne (77)

> **Projet final — Machine Learning et modélisation des données (EADL2 2026-2027, 3IL)**
> Auteur : Yann Walter MANDENG — Décembre 2026
> Sujet : *Exercice : projet de machine learning de bout en bout — Prédiction du prix immobilier — Pipeline automatisé : nouvelles données → réentraînement → redéploiement*

---

## 1. Objectif et démarche

Construire un **moteur d'estimation** du prix de vente d'une maison ou d'un appartement à partir de ses caractéristiques et de sa localisation, puis démontrer qu'à l'arrivée d'un **nouveau lot de données**, **toute la chaîne se relance seule** jusqu'à la mise en production d'une nouvelle version, sans intervention manuelle.

La démarche suit **CRISP-DM** :

```mermaid
flowchart LR
    A[1. Compréhension<br/>du besoin] --> B[2. Compréhension<br/>des données DVF]
    B --> C[3. Préparation<br/>1 ligne par vente]
    C --> D[4. Modélisation<br/>Maison / Appartement]
    D --> E[5. Évaluation<br/>test chronologique]
    E --> F[6. Déploiement<br/>Flask + Docker + CI]
    F -->|nouveau lot DVF| C
```

---

## 2. Choix de la zone : Seine-et-Marne (77)

Le sujet laissait le choix entre Paris, l'Île-de-France et la Seine-et-Marne. **Le 77 a été retenu** pour trois raisons :

- **Les deux modèles sont bien alimentés :** 22 482 ventes de maisons et 18 332 ventes d'appartements après nettoyage. À Paris, les maisons sont quasi absentes.
- **Le marché est hétérogène** (villes nouvelles de Marne-la-Vallée, Fontainebleau, zones rurales du sud-est). Le prix au m² médian varie du simple au triple d'une commune à l'autre, ce qui rend la localisation décisive et le problème intéressant.
- **Le volume est raisonnable** (environ 65 000 à 85 000 lignes DVF par an) : un réentraînement complet tient en moins d'une minute dans la CI.

Conséquence sur les données : seules les ventes du département 77 sont chargées (`code_departement = 77`). Le contrôle qualité rejette tout lot contenant plus de 1 % de lignes hors zone.

---

## 3. Sources de données

| Source | Contenu | Usage |
|---|---|---|
| **DVF géolocalisées** (DGFiP, data.gouv.fr, `geo-dvf/latest/csv/<année>/departements/77.csv.gz`) | Toutes les mutations immobilières, avec coordonnées GPS | Jeu principal |
| Années **2022, 2023, 2024** | 84 870 + 67 302 + 63 421 lignes | Phase A (premier modèle) |
| Année **2025** | 64 371 lignes | Phase B : **vrai** lot de nouvelles données, jamais utilisé en phase A |
| Indices Notaires-INSEE | (optionnel) | Non utilisés, voir les limites en §10 |

Variables exploitées : `valeur_fonciere` (cible), `type_local`, `surface_reelle_bati`, `nombre_pieces_principales`, `surface_terrain`, `code_commune`, `longitude`, `latitude`, `date_mutation`, plus le nombre de dépendances, dérivé de la composition de la vente.

---

## 4. Exploration des données (EDA)

Les chiffres portent sur les 40 814 ventes retenues (2022–2024). Les figures sont dans `reports/figures/`. La CI les régénère à chaque exécution, donc la version du dépôt couvre aussi 2025.

| | Maisons | Appartements |
|---|---|---|
| Ventes | 22 482 | 18 332 |
| Prix médian | 285 000 € | 170 000 € |
| Surface médiane | 92 m² | 55 m² |
| Prix au m² médian | 3 077 €/m² | 3 358 €/m² |
| Terrain médian | 435 m² | — |

**Constats :**
- **La distribution des prix est très asymétrique**, avec une longue traîne vers les biens chers. Le modèle apprend donc le **logarithme** du prix, pour raisonner en erreur relative.
- **La localisation compte énormément.** Les communes les plus chères (au moins 50 ventes) sont Serris (4 818 €/m²), Fontainebleau (4 722), Magny-le-Hongre (4 648), Chessy (4 636) et Montévrain (4 601), soit le secteur Disney / Val d'Europe et Fontainebleau. Les moins chères sont Souppes-sur-Loing (1 866), Bray-sur-Seine (1 853), Égreville (1 806), La Ferté-Gaucher (1 804) et Château-Landon (1 662). Il y a un **facteur 3** entre les extrêmes.
- **Les prix baissent sur la période :** le prix au m² médian des maisons passe d'environ 3 120 € (T1 2022, pic à 3 280 € au T3 2022) à environ 2 820 € (T4 2024). La date est donc une variable nécessaire (`mois_depuis_2020`), et un modèle figé se dégrade avec le temps, ce qui justifie la phase B.

![Évolution du prix au m²](reports/figures/evolution_prix_m2.png)

---

## 5. Prétraitement

### 5.1 Reconstruire une ligne par vente
Dans DVF, **une vente occupe plusieurs lignes** (une par local, par parcelle, par nature de culture). Le prix (`valeur_fonciere`) est répété sur chaque ligne. Additionner ou garder les lignes telles quelles fausserait tout.

Règles appliquées (`src/preprocess.py`) :
1. `nature_mutation == "Vente"` uniquement (exclut VEFA, échanges, adjudications, expropriations).
2. On garde les ventes avec **exactement un** bien Maison ou Appartement et **aucun local commercial**. Les dépendances sont acceptées (garage, cave) et comptées. Une vente de 3 appartements en bloc n'a pas de prix unitaire fiable.
3. `surface_terrain` = somme des couples (parcelle, nature de culture) **distincts**, pour éviter de compter deux fois le terrain répété sur la ligne de la dépendance. Elle vaut 0 pour un appartement.

### 5.2 Nettoyage (journal de la phase A)

| Étape | Ventes retirées |
|---|---|
| Ventes reconstruites | 41 406 |
| Sans coordonnées GPS | −352 |
| Sans surface ou sans prix | −9 |
| Prix hors [15 000 € ; 3 M€] | −91 |
| Surface hors bornes (9–600 m² maison, 9–250 m² appartement) | −5 |
| Prix au m² hors [500 ; 12 000 €] | −135 |
| **Ventes finales** | **40 814** (98,6 %) |

Les pièces manquantes sont imputées à partir de la surface (environ 25 m² par pièce). Toutes les bornes sont dans `config.yaml`, donc documentées et modifiables.

### 5.3 Variables construites (`src/features.py`)

| Variable | Définition | Pourquoi |
|---|---|---|
| `prix_m2_voisins` | Médiane du prix au m² des **15 ventes les plus proches** (distance GPS, formule de haversine) | Le « prix au m² de référence par zone » recommandé par le sujet, à l'échelle du quartier |
| `prix_m2_commune` | Médiane du prix au m² de la commune, **lissée** vers la médiane départementale quand la commune a peu de ventes | Référence plus stable pour les petites communes |
| `surface_par_piece` | Surface / nombre de pièces | Distingue un loft d'un logement cloisonné |
| `mois_depuis_2020` | Ancienneté de la vente | Capte la tendance du marché |

> ⚠️ **Anti-fuite de données :** ces références sont calculées **uniquement sur le jeu d'entraînement**. Pendant l'entraînement, chaque vente est **exclue de son propre voisinage** (leave-one-out). Sinon le modèle verrait son propre prix et paraîtrait bien meilleur qu'il ne l'est.

### 5.4 Découpage
**Chronologique**, comme demandé par le sujet : on apprend sur le passé et on teste sur le futur. Les 20 % de ventes les plus récentes servent de **test** (à partir de mai 2024 pour les maisons, d'avril 2024 pour les appartements). Dans la partie entraînement, les 20 % les plus récents servent de **validation** pour choisir le modèle.

---

## 6. Modélisation

Un **modèle séparé par type de bien**, comme demandé. Trois candidats sont comparés pour chaque type, tous dans un `Pipeline` scikit-learn identique (variables de référence → modèle) et entraînés sur log(prix) :

| Candidat | Rôle |
|---|---|
| Régression linéaire (variables standardisées) | **Baseline** demandée |
| Random Forest (120 arbres, `min_samples_leaf=5`) | Modèle principal demandé |
| Gradient Boosting (`HistGradientBoostingRegressor`, 500 itérations) | Alternative demandée |

### 6.1 Sélection sur la validation

| Type | Modèle | MAE | RMSE | R² | Erreur relative médiane |
|---|---|---|---|---|---|
| Maison | Régression linéaire | 64 686 € | 223 563 € | −1,70 | 15,8 % |
| Maison | **Random Forest** ✅ | **54 705 €** | 87 241 € | 0,589 | 13,6 % |
| Maison | Gradient Boosting | 55 288 € | 87 221 € | 0,589 | 13,7 % |
| Appartement | Régression linéaire | 28 609 € | 43 373 € | 0,670 | 12,2 % |
| Appartement | **Random Forest** ✅ | **24 019 €** | 36 855 € | 0,762 | 9,8 % |
| Appartement | Gradient Boosting | 24 607 € | 37 379 € | 0,755 | 10,3 % |

Le critère de choix est la **MAE**, car c'est l'erreur moyenne en euros, la plus parlante pour un utilisateur. Le R² négatif de la baseline pour les maisons s'explique ainsi : sur log(prix), une relation linéaire **extrapole mal** les biens atypiques (très grands terrains), et quelques prédictions aberrantes font exploser la RMSE. C'est précisément ce que les modèles à base d'arbres corrigent.

### 6.2 Performance finale sur le test (ventes les plus récentes, jamais vues)

| Type | Modèle | MAE | RMSE | R² | Erreur relative médiane | Estimations à ±15 % |
|---|---|---|---|---|---|---|
| **Maison** | Random Forest | **52 422 €** | 83 133 € | **0,599** | **13,8 %** | 53,6 % |
| **Appartement** | Random Forest | **23 805 €** | 36 035 € | **0,755** | **10,0 %** | 67,0 % |

**Lecture :** pour un appartement, l'estimation tombe à moins de 10 % du prix réel une fois sur deux. Les maisons sont plus difficiles à estimer : leur état, le DPE, la qualité du terrain ou une piscine ne figurent pas dans DVF.

### 6.3 Ce qui pèse dans l'estimation (importance des variables, Random Forest)

| Rang | Maison | Appartement |
|---|---|---|
| 1 | Prix au m² de la commune (26,5 %) | Surface (34,7 %) |
| 2 | Surface (26,2 %) | Prix au m² du voisinage (22,9 %) |
| 3 | Prix au m² du voisinage (14,9 %) | Prix au m² de la commune (14,9 %) |
| 4 | Nombre de pièces (7,8 %) | Nombre de pièces (14,4 %) |
| 5 | Surface du terrain (6,6 %) | Longitude (3,6 %) |

C'est l'adage de l'immobilier : **surface × emplacement**. Les deux variables de prix au m² de référence construites en §5.3 sont parmi les trois plus importantes pour les deux types.

---

## 7. Déploiement (v1)

- **Artefacts :** `models/model_maison.joblib` et `models/model_appartement.joblib`. Chacun contient le pipeline complet (calcul des références + modèle), ce qui garantit le même prétraitement à l'entraînement et en production. Ils sont accompagnés de `metadata.json` (version, période, métriques) et de `communes.json`.
- **Application Flask** (`app/app.py`) :
  - `GET /` : formulaire (type, commune, surface, pièces, terrain, dépendances) qui affiche le prix estimé, une fourchette (± l'erreur relative médiane du test) et le prix au m² ;
  - `POST /api/predict` : la même chose en JSON ;
  - `GET /health` : version du modèle servi.
- **Conteneur Docker** (`Dockerfile`, serveur gunicorn), publié sur `ghcr.io` par la CI.

Exemples avec le modèle v1 :
- une maison de 100 m², 5 pièces, 400 m² de terrain et une dépendance à Melun est estimée à **247 000 €** (fourchette 213 000 – 281 000 €, soit 2 471 €/m²) ;
- un appartement de 60 m² et 3 pièces à Melun est estimé à **151 000 €** (fourchette 136 000 – 166 000 €, soit 2 514 €/m²).

Les tests automatiques (`tests/test_pipeline.py`) vérifient que l'API répond avec un prix plausible.

---

## 8. Phase B — Pipeline automatisé après nouvelles données

### 8.1 Architecture

```mermaid
flowchart TD
    N["📂 Nouveau lot<br/>data/incoming/dvf_77_2025.csv.gz<br/>(git push)"] --> GA["GitHub Actions<br/>workflow pipeline-ml"]
    GA --> T["pytest : tests unitaires"]
    T --> Q{"1-2. Contrôle qualité<br/>schéma, département,<br/>dates, coordonnées"}
    Q -->|KO| X["❌ Arrêt du pipeline<br/>(code 2, lot non intégré)"]
    Q -->|OK| P["3. Prétraitement<br/>toutes les années"]
    P --> M["4. Réentraînement<br/>3 candidats × 2 types"]
    M --> E{"5. Évaluation<br/>candidat vs production<br/>sur ventes jamais vues"}
    E -->|"MAE dégradée > 5 %"| R["Modèle en production conservé<br/>(données archivées)"]
    E -->|OK| V["6. Artefact versionné<br/>commit models/ + tag model-vN<br/>+ GitHub Release"]
    V --> D["7. Redéploiement<br/>image Docker ghcr.io :vN et :latest<br/>smoke test /health + /api/predict<br/>(+ hook Render optionnel)"]
```

### 8.2 Déclencheur choisi
**Push Git + GitHub Actions** (option recommandée par le sujet). Le workflow `.github/workflows/pipeline.yml` se déclenche à tout push touchant `data/incoming/**`, ou à la main depuis l'onglet *Actions* (option *force*). La même chaîne tourne en local avec `python -m src.pipeline`, car la CI se contente d'appeler ce script.

### 8.3 Une évaluation équitable
Comparer le nouveau modèle à l'ancien sur des ventes **que l'ancien a déjà vues** favoriserait l'ancien. Le pipeline prend donc le test **dans les ventes postérieures à la période connue du modèle en production**. La première moitié de ces nouvelles ventes enrichit l'entraînement du candidat, et la seconde moitié sert de test aux deux modèles. Le candidat n'est promu que s'il ne dégrade pas la MAE de plus de 5 % (`config.yaml`).

### 8.4 Preuve d'exécution dans GitHub Actions

Dépôt : https://github.com/MrYannWalter/estimation-immobiliere-77 (privé)

| Exécution | Déclencheur (commit) | Résultat |
|---|---|---|
| [Run #1 — phase A](https://github.com/MrYannWalter/estimation-immobiliere-77/actions/runs/49324468571) | `c90c63d` : ajout des références DVF 2022, 2023, 2024 dans `data/incoming/` | Téléchargement + qualité + entraînement ✅, modèle **v1** promu, commit `3526531`, tag `model-v1`, release ✅. Image Docker construite et smoke test ✅, mais publication sur ghcr.io **refusée** (« denied ») |
| [Run #2 — phase B](https://github.com/MrYannWalter/estimation-immobiliere-77/actions/runs/49325362051) | `3df5a51` : ajout de la référence DVF **2025** (+ correctif de publication) | Tout le pipeline ✅ en 1 min 39 + 56 s, modèle **v2** promu, commit `d6e4f7f`, tag `model-v2`, release, image `ghcr.io/mryannwalter/estimation-immobiliere-77:v2` publiée ✅ |

**Incident du run #1 et correction :** l'envoi de la première image vers ghcr.io a été refusé. Le correctif ajoute à l'image le label `org.opencontainers.image.source`, qui la rattache au dépôt. Il prévoit aussi une solution de repli : si la publication échoue, l'image est jointe à la release GitHub. Le run #2 a publié l'image sans recourir au repli. C'est la valeur d'une CI : l'incident est tracé, corrigé et vérifié à l'exécution suivante.

**Détail de la phase B (lot réel 2025)** — `dvf_77_2025.csv.gz` : 64 371 lignes DVF, du 02/01/2025 au 31/12/2025.

| Étape | Résultat |
|---|---|
| Contrôle qualité | ✅ 0 % hors zone, 1,4 % de coordonnées manquantes, valeur médiane 253 000 € |
| Prétraitement | 4 années, entraînement : 26 303 maisons et 21 285 appartements |
| Test (ventes 2025 jamais vues) | Maisons à partir du 17/07/2025 (3 833 ventes), appartements à partir du 04/07/2025 (2 973 ventes) |
| Durée du pipeline Python | 39,7 s |

| Type | Modèle v1 (production) | Candidat v2 | Décision |
|---|---|---|---|
| Maison | Random Forest — MAE 53 426 €, R² 0,614 | **Gradient Boosting** — MAE **51 736 €**, R² 0,624 | ✅ promu (−3,2 %) |
| Appartement | Random Forest — MAE 24 405 €, R² 0,747 | **Random Forest** — MAE **24 025 €**, R² 0,753 | ✅ promu (−1,6 %) |

Les résultats obtenus dans GitHub Actions sont **identiques au centime près** à ceux de l'exécution locale. Les versions de bibliothèques sont figées et la graine aléatoire est fixée, ce qui rend le pipeline **reproductible**.

Constat intéressant : **le réentraînement a changé l'algorithme retenu pour les maisons** (Random Forest → Gradient Boosting). Le pipeline compare réellement les candidats à chaque fois, il ne se contente pas de réentraîner le même modèle.

---

## 9. Livrables et utilisation

| Livrable | Emplacement |
|---|---|
| Code du pipeline | `src/` |
| Application | `app/`, `Dockerfile` |
| Workflow CI/CD | `.github/workflows/pipeline.yml` |
| Dépendances | `requirements.txt`, `requirements-dev.txt` |
| Tests | `tests/test_pipeline.py` (5 tests) |
| Historique des exécutions | `reports/history.jsonl`, `reports/latest_run.json` |
| EDA | `scripts/eda.py`, `reports/figures/`, `reports/eda_resume.json` |
| Démonstration phase B | `scripts/make_new_batch.py` (lot réel ou généré) |

Commandes principales : voir `README.md` (`make test`, `make app`, `make pipeline`, `make batch`).

---

## 10. Limites et pistes d'amélioration

- **Indices Notaires-INSEE non intégrés :** la tendance temporelle est captée par `mois_depuis_2020`. Actualiser les prix historiques avec l'indice INSEE des logements anciens du 77 donnerait une référence plus propre.
- **Variables absentes de DVF :** état du bien, DPE, étage, ascenseur, piscine, vue. C'est la principale cause d'erreur sur les maisons. Un croisement avec la base DPE de l'ADEME (même adresse) serait la meilleure amélioration.
- **Localisation de l'app :** l'utilisateur choisit une commune et le modèle utilise son centre. Saisir l'adresse exacte, via l'API Adresse de data.gouv.fr, rendrait le prix au m² du voisinage plus précis.
- **Hyperparamètres fixes :** un `RandomizedSearchCV` avec validation croisée temporelle (`TimeSeriesSplit`) pourrait gagner quelques points, au prix d'un pipeline plus long.
- **Taille des artefacts** (14 Mo + 11 Mo, versionnés dans Git) : avec beaucoup de versions, il faudrait stocker les modèles hors du dépôt (Git LFS, registre MLflow, stockage objet).
- **Monitoring :** suivre la dérive des données (data drift) entre deux lots, avec un outil comme Evidently (vu au chap 1), pour déclencher le réentraînement sur des critères de qualité et pas seulement à l'arrivée de données.

---

## 11. Checklist du sujet

| Exigence | Statut |
|---|---|
| Choisir la zone : Paris / Île-de-France / 77 | ✅ Seine-et-Marne (77) |
| Télécharger DVF (géolocalisées) | ✅ 2022 à 2025 |
| (Optionnel) Indices INSEE | ➖ Non intégrés (§10) |
| EDA + prétraitement + deux modèles (Maison / Appartement) | ✅ |
| Baseline linéaire + Random Forest / Gradient Boosting, RMSE / MAE / R² | ✅ |
| Déployer l'app v1 (au minimum en local) | ✅ Flask + Docker |
| Générer / préparer un nouveau lot de données | ✅ Lot réel DVF 2025 (+ générateur synthétique) |
| Brancher le déclencheur | ✅ GitHub Actions sur `data/incoming/**` |
| Démontrer : nouvelles données → pipeline auto → redéploiement | ✅ v1 → v2 promue |
| Rapport + code + preuves de la phase B | ✅ ce document + dépôt |
