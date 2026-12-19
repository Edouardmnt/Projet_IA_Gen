"""Précalcule les réponses de la démonstration vidéo, pour la rejouer sans attendre le LLM.

Les mêmes questions sont posées aux quatre niveaux, graine 1, comme l'exige le sujet. Chaque réponse
est enregistrée avec sa latence réelle dans demo/cache.json, au fur et à mesure : un arrêt en cours
de route ne perd rien, et une relance reprend là où elle s'était arrêtée. L'interface (app.py,
onglet « Démonstration ») rejoue ces réponses et affiche qu'elles sont précalculées.
Rien n'est écrit dans runs/ : ces questions ne font pas partie du jeu de test.

Usage : python scripts/precompute_demo.py          (environ 20 minutes sur CPU)
        python scripts/precompute_demo.py --refaire (tout recalculer)
"""
from __future__ import annotations

import datetime as dt
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "demo" / "cache.json"
SEED = 1

QUESTIONS = [
    "Quel est le montant du pass Sport pour la saison 2026-2027 ?",
    "Quelle distance y a-t-il entre la piscine du Colombier à Créteil et la piscine Sainte Catherine ?",
    "J'ai 16 ans et je touche l'AEEH. Ai-je droit au pass Sport, et où faire de l'escalade à Montreuil ?",
    "À quelle heure ferme la piscine Sainte Catherine de Créteil ce soir ?",
]
# Réservation : deux tours (demande, puis « oui »), aux niveaux 2 et 3 seulement (les seuls à avoir l'outil).
BOOKINGS = [
    ["Réserve-moi le skatepark du Bourget dimanche à 15 h.", "Oui"],
    ["Réserve-moi le gymnase Jean Moulin à Montreuil mardi à 18 h.", "Oui"],
]


def slim(out: dict) -> dict:
    """La réponse telle que l'interface l'affiche (passages tronqués pour garder un fichier léger)."""
    return {
        "answer": out["answer"],
        "retrieved": [{**p, "text": p["text"][:700]} for p in (out["retrieved"] or [])],
        "tool_calls": out["tool_calls"],
        "tokens_in": out["tokens_in"], "tokens_out": out["tokens_out"],
        "latency_s": round(out["latency_s"], 1),
    }


def save(cache: dict) -> None:
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    redo = "--refaire" in sys.argv
    cache = {} if redo or not CACHE.exists() else json.loads(CACHE.read_text(encoding="utf-8"))
    cache.setdefault("seed", SEED)
    cache.setdefault("questions", {})
    cache.setdefault("bookings", {})
    modules = {n: importlib.import_module(f"src.level{n}") for n in range(4)}
    print("Chargement des modèles…", flush=True)
    for m in modules.values():
        m.answer("Bonjour", seed=0)  # chargement en mémoire, hors mesure de latence

    total = len(QUESTIONS) * 4 + len(BOOKINGS) * 2
    done = 0
    for q in QUESTIONS:
        for n, m in modules.items():
            done += 1
            entry = cache["questions"].setdefault(q, {})
            if str(n) in entry:
                continue
            print(f"[{done}/{total}] niveau {n} : {q}", flush=True)
            entry[str(n)] = slim(m.answer(q, seed=SEED))
            cache["date"] = dt.datetime.now().isoformat(timespec="minutes")
            save(cache)
            print(f"    {entry[str(n)]['latency_s']} s : {entry[str(n)]['answer'][:120]}", flush=True)
    for turns in BOOKINGS:
        for n in (2, 3):
            done += 1
            key = turns[0]
            entry = cache["bookings"].setdefault(key, {})
            if str(n) in entry:
                continue
            print(f"[{done}/{total}] niveau {n}, réservation : {key}", flush=True)
            agent = modules[n].Agent()
            entry[str(n)] = [{"user": t, **slim(agent.reply(t, SEED))} for t in turns]
            cache["date"] = dt.datetime.now().isoformat(timespec="minutes")
            save(cache)
            for t in entry[str(n)]:
                print(f"    « {t['user']} » -> {t['answer'][:120]}", flush=True)
    print(f"\nTerminé : {CACHE}", flush=True)


if __name__ == "__main__":
    main()
