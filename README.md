# Assistant sport en Île-de-France

Projet d'IA générative (parcours Texte), ECE Paris, Dr Issam Falih. Chloé Lestic et Édouard Menut.

Un assistant conversationnel qui indique où pratiquer un sport en Île-de-France et à quelles aides on a droit.
Il est construit en quatre niveaux, tous mesurés avec le même protocole :

| Niveau | Contenu | Changement par rapport au niveau précédent |
|---|---|---|
| 0 | LLM local seul (Ollama, `qwen2.5:3b`, CPU) | référence |
| 1 | RAG hybride : BM25 + embeddings, fusion RRF, citations, abstention | + documents |
| 2 | Agent avec 5 outils (recherche documentaire, équipements, distance, éligibilité pass Sport, réservation simulée avec confirmation) | + outils |
| 3 | Reranking des passages par un cross-encoder | + reranking |

Composants écrits sans framework : BM25, fusion RRF, distance de Haversine.

## Installation

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
python scripts/download_data.py   # instantané des données, voir data/README.md
python scripts/build_corpus.py     # documents en Markdown dans data/corpus/
python scripts/build_equipment_cards.py  # une fiche texte par équipement
python tests/check_cases.py        # vérifie le jeu de test contre les données
```

## Arborescence

```
data/        instantané des données (raw/ hors Git) et manifest.json
scripts/     téléchargement et préparation des données
src/         code des niveaux 0 à 3
tests/       jeu de test figé (40 cas)
eval.py      recalcule tous les chiffres du rapport à partir de results.csv
results.csv  une ligne par essai (niveau, cas, graine, date, métriques)
```

## Plan de travail (rendu le 20/12/2026 à 23 h 59)

| Étape | Dates | Contenu | État |
|---|---|---|---|
| 1 | 10/12 | Données : instantané Data ES, Service-Public et pass Sport ; corpus Markdown | fait |
| 2 | 10-11/12 | Jeu de test de 40 cas (20 documents, 10 multi-étapes, 5 sans réponse, 5 ambigus), **figé avant le niveau 1** | fait, figé le 10/12 (`tests/cases.json`) |
| 3 | 11/12 | Niveau 0 + boucle d'évaluation + `results.csv` | à faire |
| 4 | 12-13/12 | Niveau 1 : découpage, BM25, embeddings, RRF, citations, abstention | à faire |
| 5 | 14-15/12 | Niveau 2 : agent et 5 outils, confirmation avant réservation | à faire |
| 6 | 16/12 | Niveau 3 : reranking cross-encoder | à faire |
| 7 | 17-18/12 | Évaluation complète, pass^3, comparaison cas par cas, 5 erreurs commentées par niveau | à faire |
| 8 | 19-20/12 | Rapport de 4 pages et vidéo de 3 à 5 min (enregistrer chaque niveau dès qu'il marche) | à faire |
