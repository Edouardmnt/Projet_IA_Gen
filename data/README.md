# Données

Instantané figé le **2026-12-10** (voir `manifest.json` : URL et empreinte SHA-256 de chaque fichier).
Toutes les sources sont publiques et réutilisables. Aucune donnée personnelle. Licences vérifiées le 2026-12-10 :

| Source | Licence | Vérification |
|---|---|---|
| Data ES | Licence Ouverte 2.0 | métadonnées de l'API `equipements.sports.gouv.fr` (champ `license`) |
| Fiches Service-Public | Licence Ouverte (`fr-lo`) | fiche du jeu de données sur data.gouv.fr (API) |
| Décret n° 2026-830 | texte officiel, libre de droits (art. L122-5 CPI) ; données Légifrance sous Licence Ouverte | — |
| Communiqué sports.gouv.fr | « document officiel » librement réutilisable, avec mention « © www.sports.gouv.fr » et lien vers l'original ; la réutilisation pédagogique non commerciale est aussi autorisée explicitement | [mentions légales](https://www.sports.gouv.fr/mentions-legales-10140) |

| Fichier | Source | Taille | Récupération |
|---|---|---|---|
| `raw/data_es_idf.csv` | [Data ES, ministère des Sports](https://equipements.sports.gouv.fr/explore/dataset/data-es/) filtrée sur `reg_nom = Île-de-France` | 30 084 équipements, 117 colonnes, 34 Mo | `scripts/download_data.py` |
| `raw/service_public/*.xml` | [Fiches pratiques Service-Public Particuliers](https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers) (dump XML DILA, `vdd/3.5`) | 21 fiches | `scripts/download_data.py` |
| `raw/pass_sport/decret_2026-830.md` | [Décret n° 2026-830 du 28 août 2026](https://www.legifrance.gouv.fr/jorf/id/JORFTEXT000054761806) relatif au Pass'Sport | texte intégral, articles 1 à 9 | récupéré le 2026-12-10 et nettoyé (liens et menus retirés) |
| `raw/pass_sport/sports_gouv_rentree_2026.md` | [Page « Le dispositif pass Sport de retour pour la rentrée 2026 »](https://www.sports.gouv.fr/le-dispositif-pass-sport-de-retour-pour-la-rentree-2026-10272) | communiqué du 29 août 2026 | récupéré le 2026-12-10, avec la mention de source exigée |

`equipements/cards.jsonl.gz` contient une fiche texte par équipement ouvert au public (23 537), produite par `scripts/build_equipment_cards.py` : le RAG les indexe comme passages, l'outil de recherche du niveau 2 utilise leurs champs `meta`. Le fichier est versionné (1,6 Mo).

`corpus/` contient les 23 documents convertis en Markdown par `scripts/build_corpus.py` ; il est versionné, c'est lui que le RAG indexe et que le jeu de test cite.

`raw/` n'est pas versionné, car le CSV et le zip sont trop lourds pour Git. Pour garder **le même instantané**
dans le binôme, partagez le dossier `raw/` (Drive, OneDrive…) au lieu de relancer le script : l'API renvoie
des données mises à jour et les SHA-256 ne correspondraient plus.

## Journal des choix du corpus

- **2026-12-10** : le filtre par mots-clés sur le titre et le sujet faisait remonter 83 fiches, dont beaucoup
  hors sujet (armes, chasse, animaux), parce que leur sujet est « Loisirs - Sports - Culture ». On le remplace
  par une liste explicite de 21 fiches (`SP_FICHES` dans le script). Seules 2 fiches Service-Public citent le
  pass Sport (F1029, F38579) : le décret et la page sports.gouv.fr complètent donc le corpus sur ce point.
