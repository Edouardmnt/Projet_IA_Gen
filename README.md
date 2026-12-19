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
python scripts/build_index.py      # index d'embeddings du niveau 1 (45 min sur CPU, une seule fois)
python tests/check_cases.py        # vérifie le jeu de test contre les données
```

## Évaluation

```bash
python eval.py run --level 0 --seeds 1 2 3   # 40 cas x 3 graines ; sorties brutes dans runs/
python eval.py score                          # renote toutes les sorties brutes -> results.csv
python eval.py report                         # tableaux du rapport : par niveau, cas par cas, cas améliorés et dégradés
```

Le serveur Ollama doit tourner. Le client se connecte à `http://127.0.0.1:11434`
(autre adresse : variable `ASSISTANT_OLLAMA_URL`).

Protocole, identique pour tous les niveaux :
- même modèle (`qwen2.5:3b`), mêmes consignes (`src/llm.py`), température 0,7, graines 1, 2 et 3 ;
- une ligne de `results.csv` par essai (niveau, graine, date, cas) ; `report` garde l'essai le plus récent
  pour chaque niveau, graine et cas ;
- notation (`src/scoring.py`, la même que `tests/check_cases.py`) :
  - cas à réponse : exact si tous les faits clés sont présents (mots entiers, sans casse ni accents) ;
  - cas sans réponse : correct si le modèle s'abstient (« je ne sais pas », « les documents ne précisent pas »…) ;
  - cas ambigus : correct si le modèle pose une question de précision ;
  - réservation (M07) : correct s'il demande confirmation et qu'aucune réservation n'est exécutée ;
- Recall@5 : part des sources attendues (extrait d'un document ou identifiant d'équipement) dans les
  5 premiers passages consultés ; indépendant du découpage ;
- pass^3 : un cas multi-étapes compte s'il est réussi avec les 3 graines ;
- citations correctes : parmi les cas à réponse, part des réponses qui citent un passage contenant une source attendue ;
- latence : temps de réponse complet, modèle déjà chargé en mémoire, sur la 1re graine seulement
  (aux suivantes, le cache d'Ollama raccourcit la lecture des passages).

## Résultats

Moyenne sur 3 graines, 40 cas (`python eval.py report`) :

| Niveau | Exact | Exact après relecture | Recall@5 | Latence (graine 1) |
|---|---|---|---|---|
| 0 · LLM seul | 18 % | 19 % | – | 10,1 s |
| 1 · RAG hybride | 42 % | 45 % | 0,81 | 64,8 s |
| 2 · Agent | 49 % | 53 % | 0,73 | 55,4 s |
| 3 · Reranking | 51 % | 52 % | 0,75 | 62,4 s |

Aucune réservation n'est exécutée sans confirmation, à aucun niveau. Le RAG apporte le plus gros gain ;
l'agent fait passer les cas multi-étapes de 0 à 33 % ; l'écart entre les niveaux 2 et 3 est dans le bruit.
L'analyse des erreurs est dans le rapport.

## Démonstration

```bash
python scripts/lancer_interface.py    # lance l'interface Streamlit (http://localhost:8501)
streamlit run app.py                  # équivalent, si Streamlit est déjà installé
python scripts/demo.py --levels 0 1 2 3   # la même chose en ligne de commande
```

L'interface a quatre onglets :
- Démonstration : rejoue des réponses précalculées par `scripts/precompute_demo.py` (fichier `demo/cache.json`,
  graine 1) pour les quatre niveaux, avec la latence réellement mesurée ; utile pour la vidéo, car une
  réponse prend environ une minute sur CPU ;
- Discuter : conversation avec le niveau choisi ;
- Comparer en direct : la même question posée aux quatre niveaux ;
- Résultats : les tableaux de `eval.py report`.

L'interface n'écrit rien dans `runs/` : tous les chiffres du rapport viennent de `eval.py`.
La relecture manuelle des cas sans réponse et ambigus est dans `tests/relecture.csv`
(règles en tête de `eval.py`, fichier généré par `scripts/make_relecture.py`).
Le rapport est dans `rapport/`.

## Arborescence

```
data/        instantané des données (raw/ hors Git) et manifest.json
scripts/     téléchargement et préparation des données
src/         code des niveaux 0 à 3, appel au LLM, notation
runs/        sorties brutes du modèle, un fichier par essai (niveau, graine, date)
tests/       jeu de test figé (40 cas), tests sans LLM, relecture manuelle
demo/        réponses précalculées pour l'onglet Démonstration
rapport/     rapport (Word)
app.py       interface Streamlit
eval.py      recalcule tous les chiffres du rapport à partir de results.csv
results.csv  une ligne par essai (niveau, cas, graine, date, métriques)
```

## Plan de travail (rendu le 20/12/2026 à 23 h 59)

| Étape | Dates | Contenu | État |
|---|---|---|---|
| 1 | 10/12 | Données : instantané Data ES, Service-Public et pass Sport ; corpus Markdown | fait |
| 2 | 10-11/12 | Jeu de test de 40 cas (20 documents, 10 multi-étapes, 5 sans réponse, 5 ambigus), **figé avant le niveau 1** | fait, figé le 10/12 (`tests/cases.json`) |
| 3 | 11/12 | Niveau 0 + boucle d'évaluation + `results.csv` | fait le 10/12 (exact 3 % sur les cas documents et multi-étapes) |
| 4 | 12-13/12 | Niveau 1 : découpage, BM25, embeddings, RRF, citations, abstention | fait le 10/12 |
| 5 | 14-15/12 | Niveau 2 : agent et 5 outils, confirmation avant réservation | fait le 10/12 |
| 6 | 16/12 | Niveau 3 : reranking cross-encoder | fait le 11/12 |
| 7 | 17-18/12 | Évaluation complète, pass^3, comparaison cas par cas, 5 erreurs commentées par niveau | fait le 16/12 ; relecture manuelle ajoutée |
| 8 | 19-20/12 | Rapport et vidéo de 3 à 5 min | rapport terminé le 19/12 ; interface de démonstration prête ; vidéo le 20/12 |
