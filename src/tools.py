"""Les outils du niveau 2. Chaque outil renvoie un dict, que l'agent transmet au LLM en JSON.

Ces fonctions sont déterministes et testées sans LLM (tests/check_tools.py) : en cas d'erreur de
l'agent, on sait ainsi distinguer un mauvais choix du modèle d'un calcul faux.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from datetime import date
from functools import lru_cache

from src.retrieval import CARDS_PATH, tokenize

# -------------------------------------------------------------------- données

DEPARTMENTS = {"75": "Paris", "77": "Seine-et-Marne", "78": "Yvelines", "91": "Essonne", "92": "Hauts-de-Seine",
               "93": "Seine-Saint-Denis", "94": "Val-de-Marne", "95": "Val-d'Oise"}


@lru_cache(maxsize=1)
def equipment() -> list[dict]:
    """Fiches équipement, avec les mots utiles à la recherche déjà découpés."""
    items = []
    with gzip.open(CARDS_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            card = json.loads(line)
            m = card["meta"]
            items.append({
                **m, "id": card["id"], "text": card["text"],
                "_commune": set(tokenize(m["commune"])),
                "_sport": set(tokenize(" ".join([m["type"], m["famille"], m["nom"], *m["activites"]]))),
                "_place": set(tokenize(m["installation"])),
                # L'adresse compte aussi : le LLM l'ajoute souvent au nom du lieu.
                "_name": set(tokenize(f"{m['nom']} {m['installation']} {m['commune']} {m['type']} "
                                      f"{m['adresse']} {m['cp']} {DEPARTMENTS.get(m['dep_code'], '')}")),
            })
    return items


@lru_cache(maxsize=1)
def name_idf() -> dict[str, float]:
    """Rareté des mots : « montbauron » identifie un lieu, « piscine » non."""
    items = equipment()
    df = Counter(t for e in items for t in e["_name"])
    return {t: math.log(1 + len(items) / n) for t, n in df.items()}


def as_number(v) -> float | None:
    """Le LLM envoie parfois « 650 € » ou « 12 ans » au lieu d'un nombre."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"\d+(?:[.,]\d+)?", str(v).replace(" ", "").replace(" ", ""))
    return float(m.group(0).replace(",", ".")) if m else None


def as_bool(v) -> bool:
    return v is True or str(v).strip().lower() in ("true", "oui", "1", "vrai")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance à vol d'oiseau sur une sphère de rayon 6 371 km (formule de Haversine)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def find_place(name: str) -> list[dict]:
    """Équipements correspondant le mieux à un nom de lieu ou à un identifiant Data ES.

    Score : part des mots demandés présents dans la fiche, pondérés par leur rareté.
    Sous 60 %, on préfère ne rien renvoyer plutôt qu'un lieu au hasard.
    """
    items = equipment()
    by_id = [e for e in items if e["id"] == str(name).strip()]
    if by_id:
        return by_id
    idf = name_idf()
    words = {SYNONYMS.get(t, t) for t in tokenize(str(name))}
    rare = max(idf.values())  # un mot absent de toute la base pèse autant que le plus rare
    total = sum(idf.get(t, rare) for t in words)
    if not total:
        return []
    scored = [(sum(idf.get(t, rare) for t in words & e["_name"]) / total, e) for e in items]
    best = max(s for s, _ in scored)
    if best < 0.6:
        return []
    top = [e for s, e in scored if s >= best - 1e-9]
    # À égalité, le nom le plus proche : « Gymnase Choisy » avant « Complexe Sportif De Choisy ».
    extra = min(len(e["_place"] - words) for e in top)
    return [e for e in top if len(e["_place"] - words) == extra]


def place_key(e: dict) -> tuple[str, str]:
    return e["installation"], e["commune"]


def locate(name: str) -> tuple[list[dict], str | None]:
    """Les équipements d'un lieu unique, ou un message d'erreur exploitable par le LLM."""
    found = [e for e in find_place(name) if e["lat"] is not None]
    if not found:
        return [], f"Lieu introuvable : {name}."
    places = {place_key(e) for e in found}
    if len(places) > 1:
        some = "; ".join(f"{i} ({c})" for i, c in sorted(places)[:5])
        return [], f"Plusieurs lieux correspondent à « {name} » ({len(places)}) : {some}. Précise lequel."
    return found, None


def km_between(place: list[dict], other: list[dict]) -> float:
    """Distance entre deux lieux : celle de leurs points les plus proches (un complexe a plusieurs points GPS)."""
    return min(haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) for a in place for b in other)


# -------------------------------------------------- outil : recherche_equipements

# Mots du quotidien absents des intitulés Data ES.
SYNONYMS = {"piscine": "bassin", "foot": "football", "muscu": "musculation", "skate": "skatepark", "gym": "gymnase"}
# Mots qui n'indiquent pas de sport : les exiger ferait échouer « club d'escalade » ou « mur d'escalade ».
GENERIC = set(tokenize("mur salle terrain club sport sportif équipement centre complexe lieu endroit libre accès"))
MAX_RESULTS = 6


def recherche_equipements(sport: str = "", commune: str = "", nom: str = "", proche_de: str = "",
                          acces_libre=False, accessible_pmr=False, bassin_min_m=None) -> dict:
    sport, commune, nom, proche_de = (str(x or "").strip() for x in (sport, commune, nom, proche_de))
    if not (commune or nom or proche_de):
        return {"erreur": "Lieu manquant : demande à l'utilisateur la commune ou l'arrondissement."}
    items = find_place(f"{nom} {commune}") if nom else equipment()
    if commune:
        wanted = set(tokenize(commune))
        items = [e for e in items if wanted <= e["_commune"]]
    words = {SYNONYMS.get(t, t) for t in tokenize(sport)} - GENERIC
    if words and not nom:
        items = [e for e in items if words <= e["_sport"]]
    if as_bool(acces_libre):
        items = [e for e in items if e["acces_libre"]]
    if as_bool(accessible_pmr):
        items = [e for e in items if e["pmr"]]
    length = as_number(bassin_min_m)
    if length:
        items = [e for e in items if (e["bassin_long"] or 0) >= length]

    start: list[dict] = []
    if proche_de:
        start, error = locate(proche_de)
        if error:
            return {"erreur": error}
        # « Le plus proche de X » ne peut pas être X lui-même.
        items = [e for e in items if e["lat"] is not None and place_key(e) != place_key(start[0])]
        items = sorted(items, key=lambda e: km_between(start, [e]))

    results = []
    for e in items[:MAX_RESULTS]:
        r = {"id": e["id"], "nom": e["nom"], "lieu": e["installation"], "type": e["type"],
             "adresse": f"{e['adresse']}, {e['cp']} {e['commune']}",
             "acces_libre": e["acces_libre"], "accessible_pmr": e["pmr"]}
        if e["bassin_long"]:
            r["bassin_m"] = e["bassin_long"]
        if start:
            r["distance_km"] = round(km_between(start, [e]), 1)
        results.append(r)
    out = {"total": len(items), "resultats": results}
    if not items:
        out["message"] = "Aucun équipement trouvé dans Data ES avec ces critères."
    return out


# --------------------------------------------------------------- outil : distance

def distance(depart: str = "", arrivee: str = "") -> dict:
    if not depart or not arrivee:
        return {"erreur": "Il faut un lieu de départ et un lieu d'arrivée : demande-les à l'utilisateur."}
    a, error = locate(depart)
    if error:
        return {"erreur": error}
    b, error = locate(arrivee)
    if error:
        return {"erreur": error}
    return {"depart": f"{a[0]['installation']} ({a[0]['commune']})",
            "arrivee": f"{b[0]['installation']} ({b[0]['commune']})",
            "distance_km": round(km_between(a, b), 1), "ids": [a[0]["id"], b[0]["id"]],
            "precision": "à vol d'oiseau"}


# -------------------------------------------------- outil : eligibilite_pass_sport

PASS_START, PASS_END = date(2026, 9, 1), date(2026, 12, 31)


def eligibilite_pass_sport(age=None, quotient_familial=None, situation: str = "", date_inscription: str = "") -> dict:
    """Règles du décret n° 2026-830 (articles 1 à 3). `situation` : aeeh, aah, etudiant_boursier ou aucune."""
    years = as_number(age)
    if years is None:
        return {"erreur": "Âge manquant : demande à l'utilisateur son âge et sa situation "
                          "(quotient familial, AEEH, AAH ou bourse)."}
    if date_inscription:
        try:
            day = date.fromisoformat(str(date_inscription)[:10])
        except ValueError:
            return {"erreur": "date_inscription doit être au format AAAA-MM-JJ."}
        if not PASS_START <= day <= PASS_END:
            return {"eligible": False, "raison": "Inscription hors période : le pass Sport ne vaut que pour une "
                                                 "inscription entre le 1er septembre et le 31 décembre 2026."}
    quotient = as_number(quotient_familial)
    status = " ".join(tokenize(str(situation)))
    yes = None
    if "aeeh" in status and 6 <= years <= 19:
        yes = "bénéficiaire de l'AEEH de 6 à 19 ans"
    elif "aah" in status and 16 <= years <= 30:
        yes = "bénéficiaire de l'AAH de 16 à 30 ans"
    elif "bours" in status and years <= 28:
        yes = "étudiant boursier de 28 ans au plus (bourse attribuée au 15 octobre 2026)"
    elif 6 <= years <= 17 and quotient is not None and quotient <= 699:
        yes = "6 à 17 ans avec un quotient familial de 699 € ou moins"
    if yes:
        return {"eligible": True, "montant_euros": 50, "raison": yes,
                "condition": "inscription entre le 1er septembre et le 31 décembre 2026"}
    if 6 <= years <= 17 and quotient is None:
        return {"erreur": "Quotient familial manquant : demande-le à l'utilisateur."}
    if 6 <= years <= 17:
        return {"eligible": False, "raison": f"Le quotient familial ({quotient:g} €) dépasse 699 €."}
    return {"eligible": False, "raison": "Aucun cas d'éligibilité : 6-17 ans avec un quotient familial de 699 € "
                                         "ou moins, 6-19 ans avec AEEH, 16-30 ans avec AAH, étudiant boursier "
                                         "de 28 ans au plus."}


# ------------------------------------------------------ outil : reservation_simulee

def reservation_simulee(equipement: str = "", jour: str = "", heure: str = "") -> dict:
    """Prépare une réservation. N'exécute jamais rien : l'exécution est dans src/level2.py,
    après un « oui » de l'utilisateur, et le LLM n'a aucun moyen de la déclencher."""
    found, error = locate(equipement)
    if error:
        return {"erreur": error}
    place = found[0]
    return {"statut": "EN ATTENTE DE CONFIRMATION, rien n'est réservé",
            "recapitulatif": {"lieu": place["installation"], "adresse": f"{place['adresse']}, {place['cp']} "
                              f"{place['commune']}", "jour": jour, "heure": heure},
            "consigne": "Récapitule la demande, précise que la réservation est simulée, puis demande "
                        "à l'utilisateur de confirmer."}


# ------------------------------------------------- description des outils pour le LLM

def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


def _str(description: str, **extra) -> dict:
    return {"type": "string", "description": description, **extra}


TOOLS = [
    _tool("recherche_documents",
          "Cherche dans les documents officiels : pass Sport, certificat médical, licence, assurance, aides de la CAF, "
          "règles de pratique.",
          {"requete": _str("Question ou mots-clés, en français")}, ["requete"]),
    _tool("recherche_equipements",
          "Cherche des équipements sportifs d'Île-de-France : adresse, type, accès, longueur de bassin. "
          "Renvoie aussi le nombre total. Avec proche_de, trie du plus proche au plus éloigné.",
          {"sport": _str("Sport ou type d'équipement, par exemple piscine, escalade, skatepark"),
           "commune": _str("Commune ou arrondissement, par exemple Créteil ou Paris 13e"),
           "nom": _str("Nom de l'établissement, s'il est connu"),
           "proche_de": _str("Lieu de départ, pour trier par distance"),
           "acces_libre": {"type": "boolean", "description": "Vrai pour l'accès libre seulement"},
           "accessible_pmr": {"type": "boolean", "description": "Vrai pour les équipements accessibles en fauteuil"},
           "bassin_min_m": {"type": "number", "description": "Longueur minimale du bassin, en mètres"}}, []),
    _tool("distance", "Distance à vol d'oiseau, en km, entre deux équipements sportifs.",
          {"depart": _str("Nom et commune du premier équipement"),
           "arrivee": _str("Nom et commune du second équipement")}, ["depart", "arrivee"]),
    _tool("eligibilite_pass_sport", "Dit si une personne a droit au pass Sport 2026, selon le décret.",
          {"age": {"type": "integer", "description": "Âge en années"},
           "quotient_familial": {"type": "number", "description": "Quotient familial CAF ou MSA, en euros"},
           "situation": _str("Situation de la personne", enum=["aucune", "aeeh", "aah", "etudiant_boursier"]),
           "date_inscription": _str("Date d'inscription au club, au format AAAA-MM-JJ")}, ["age"]),
    _tool("reservation_simulee", "Prépare une réservation simulée, que l'utilisateur devra confirmer.",
          {"equipement": _str("Nom et commune de l'équipement"), "jour": _str("Jour demandé"),
           "heure": _str("Heure demandée")}, ["equipement", "jour", "heure"]),
]

FUNCTIONS = {"recherche_equipements": recherche_equipements, "distance": distance,
             "eligibilite_pass_sport": eligibilite_pass_sport, "reservation_simulee": reservation_simulee}
