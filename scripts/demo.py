"""Démonstration : les mêmes questions posées à chaque niveau, sans rien écrire dans runs/.

Les questions par défaut ne font pas partie du jeu de test : on peut mettre le système au point
avec elles sans fausser l'évaluation.

Usage : python scripts/demo.py                                  # le dernier niveau
        python scripts/demo.py --levels 0 1 2 --question "…"    # plusieurs niveaux, une question
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUESTIONS = [
    "Faut-il un certificat médical pour s'inscrire dans un club de fitness non affilié à une fédération ?",
    "Où se trouve le skatepark du Bourget ?",
    "À quelle heure ferme la piscine Sainte Catherine de Créteil ce soir ?",
    "J'ai 16 ans et je touche l'AEEH. Ai-je droit au pass Sport, et où faire de l'escalade à Montreuil ?",
    "Quelle distance y a-t-il entre la piscine du Colombier à Créteil et la piscine Sainte Catherine ?",
    "Réserve-moi le skatepark du Bourget dimanche à 15 h.",
]


def main() -> None:
    levels = [n for n in range(4) if (ROOT / "src" / f"level{n}.py").exists()]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=levels[-1:], choices=levels)
    p.add_argument("--question", help="remplace les questions par défaut")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    modules = {n: importlib.import_module(f"src.level{n}") for n in args.levels}
    for m in modules.values():
        m.answer("Bonjour", seed=0)  # chargement en mémoire, hors mesure de latence
    for question in [args.question] if args.question else QUESTIONS:
        print(f"\n{'=' * 78}\n{question}")
        for n, m in modules.items():
            out = m.answer(question, seed=args.seed)
            print(f"\n--- Niveau {n} ({out['latency_s']:.1f} s, {out['tokens_in']} + {out['tokens_out']} jetons)")
            for call in out["tool_calls"]:
                print(f"    outil {call['name']} {call['args']}")
            if out["retrieved"]:
                print("    passages : " + ", ".join(p.get("id") or p["equip"] for p in out["retrieved"][:5]))
            print(out["answer"], flush=True)


if __name__ == "__main__":
    main()
