.PHONY: install test pipeline retrain app eda batch

install:          ## installe les dépendances
	pip install -r requirements-dev.txt

test:             ## tests unitaires
	pytest -q

pipeline:         ## traite les nouveaux lots de data/incoming/
	python -m src.pipeline

retrain:          ## ré-entraîne même sans nouveau lot
	python -m src.pipeline --force

app:              ## lance l'application sur http://localhost:5000
	python -m app.app

eda:              ## génère les graphiques d'exploration dans reports/figures
	python scripts/eda.py

batch:            ## fabrique un lot de démonstration dans data/incoming/
	python scripts/make_new_batch.py
