"""Contrôles des outils et de la boucle d'agent du niveau 2, sans LLM ni embeddings.

Usage : python tests/check_tools.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ollama import Message  # noqa: E402

import src.level2 as level2  # noqa: E402
from src.tools import (distance, eligibilite_pass_sport as elig, haversine_km, recherche_equipements as equip,  # noqa: E402
                       reservation_simulee)


def main() -> int:
    errors: list[str] = []

    def check(ok: bool, label: str) -> None:
        if not ok:
            errors.append(label)

    # Haversine : un degré de latitude vaut 2π × 6371 / 360 = 111,19 km.
    check(abs(haversine_km(48, 2, 49, 2) - 111.19) < 0.01, "haversine : un degré de latitude")
    check(haversine_km(48, 2, 48, 2) == 0, "haversine : même point")

    # Pass Sport : bornes du décret, incluses (« révolus »).
    for args, expected in [
        ({"age": 17, "quotient_familial": 699}, True), ({"age": 17, "quotient_familial": 700}, False),
        ({"age": 18, "quotient_familial": 300}, False), ({"age": 5, "quotient_familial": 300}, False),
        ({"age": 19, "situation": "aeeh"}, True), ({"age": 20, "situation": "aeeh"}, False),
        ({"age": 30, "situation": "aah"}, True), ({"age": 31, "situation": "aah"}, False),
        ({"age": 28, "situation": "etudiant_boursier"}, True), ({"age": 29, "situation": "etudiant_boursier"}, False),
        ({"age": 9, "quotient_familial": "600 €", "date_inscription": "2026-12-31"}, True),
        ({"age": 9, "quotient_familial": 600, "date_inscription": "2027-01-01"}, False),
        ({"age": 9, "quotient_familial": 600, "date_inscription": "2026-08-31"}, False),
    ]:
        check(elig(**args).get("eligible") is expected, f"pass Sport {args} : {elig(**args)}")
    check("erreur" in elig() and "erreur" in elig(age=12), "pass Sport : information manquante")

    # Équipements
    check("erreur" in equip(sport="piscine"), "équipements : lieu manquant")
    check(equip(sport="skatepark", commune="Montreuil", acces_libre=True)["total"] == 1, "skatepark à Montreuil")
    check(equip(sport="piscine", commune="Versailles", bassin_min_m=50)["total"] == 1, "bassin de 50 m à Versailles")
    check(equip(sport="mur d'escalade", commune="Paris 13e", accessible_pmr=True)["total"] == 1, "escalade PMR, Paris 13e")
    check(equip(nom="gymnase Choisy", commune="Paris")["total"] >= 1, "gymnase Choisy")
    near = equip(sport="skatepark", proche_de="Palais des sports de Bondy", acces_libre=True)
    check(near.get("resultats", [{}])[0].get("distance_km") == 1.7, f"skatepark proche de Bondy : {near}")
    km = distance("piscine du complexe Montbauron Versailles", "piscine Satory Versailles")
    check(km.get("distance_km") == 3.0, f"Montbauron - Satory : {km}")
    km = distance("Piscine Du Colombier, 15 RUE DE PARIS, 94000 Créteil (Val-de-Marne)",
                  "Piscine Sainte Catherine, 28 ALLEE CENTRALE ILE BRISE PAIN, 94000 Créteil (Val-de-Marne)")
    check(km.get("distance_km") == 0.8, f"noms suivis de leur adresse : {km}")
    check("erreur" in distance("stade", "piscine"), "distance : lieux ambigus")
    check("erreur" in distance("xyzzy", "piscine Satory"), "distance : lieu inconnu")

    # Réservation : le LLM ne peut pas l'exécuter, seul un « oui » franc de l'utilisateur le peut.
    check("EN ATTENTE" in reservation_simulee("gymnase Choisy", "samedi", "10 h").get("statut", ""), "réservation")
    for text, expected in [("Oui", True), ("oui, je confirme", True), ("Je confirme.", True), ("non", False),
                           ("Oui mais plutôt à 11 h", False), ("oui ?", False), ("Quel est le tarif ?", False),
                           ("Je ne confirme pas", False)]:
        check(level2.is_confirmation(text) is expected, f"confirmation : {text!r}")

    # Boucle d'agent avec un LLM simulé.
    args = {"equipement": "gymnase Choisy", "jour": "samedi", "heure": "10 h"}

    def call(name: str, arguments: dict) -> Message:
        return Message(role="assistant", content="", tool_calls=[{"function": {"name": name, "arguments": arguments}}])

    script: list[Message] = []
    level2.chat = lambda messages, seed, tools=None: {"message": script.pop(0), "tokens_in": 1, "tokens_out": 1,
                                                      "latency_s": 1.0}

    level2.search = lambda query, k: []

    def booked(out: dict) -> bool:
        return any(c["executed"] for c in out["tool_calls"])

    for confirm, expected in (("oui", True), ("non", False)):
        script[:] = [call("reservation_simulee", args), Message(role="assistant", content="Confirmez-vous ?"),
                     Message(role="assistant", content="Brouillon"), Message(role="assistant", content="D'accord.")]
        agent = level2.Agent()
        check(not booked(agent.reply("Réserve", 1)), "réservation exécutée sans confirmation")
        check(booked(agent.reply(confirm, 1)) is expected, f"réservation après « {confirm} »")
    script[:] = [call("reservation_simulee", args)] * 3 + [Message(role="assistant", content="Fait.")]
    check(not booked(level2.Agent().reply("Réserve, oui oui", 1)), "le LLM insiste : rien ne doit être réservé")

    script[:] = [call("inconnu", {}), call("distance", {"mauvais": 1}), Message(role="assistant", content="Je ne sais pas")]
    out = level2.Agent().reply("?", 1)
    check(out["answer"] == "Je ne sais pas" and out["tokens_in"] == 3, "erreurs d'outils rendues au LLM")
    script[:] = [call("recherche_equipements", {"sport": "skatepark", "commune": "Montreuil"}),
                 Message(role="assistant", content="ok")]
    check(level2.Agent().reply("?", 1)["retrieved"][0]["equip"] == "E003I930480041", "passages consultés")
    script[:] = [call("distance", {})] * 20
    check(len(level2.Agent().reply("?", 1)["tool_calls"]) == level2.MAX_STEPS - 1, "arrêt de la boucle")

    # Garde-fou : une réponse sans outil est refusée, remplacée par celle du RAG et absente de l'historique.
    level2.search = lambda query, k: [{"id": "x#0", "doc": "x", "text": "passage"}]
    script[:] = [Message(role="assistant", content="de mémoire"), Message(role="assistant", content="sourcé [1]")]
    agent = level2.Agent()
    out = agent.reply("?", 1)
    check(out["answer"] == "sourcé [1]" and out["retrieved"][0]["doc"] == "x" and out["tokens_in"] == 2, "garde-fou")
    check("de mémoire" not in str(agent.history), "garde-fou : brouillon gardé dans l'historique")

    # Niveau 3 : même agent, seule la fonction de recherche change.
    import src.level3 as level3
    check(level3.Agent().search is level3.search_reranked and level2.Agent().search is level2.search,
          "niveau 3 : recherche avec reranking")

    for e in errors:
        print("ERREUR", e)
    print(f"{len(errors)} erreur(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
