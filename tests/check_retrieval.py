"""Contrôles de src/retrieval.py : découpage, BM25 et RRF. Ni Ollama ni embeddings nécessaires.

Usage : python tests/check_retrieval.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval import BM25, MAX_WORDS, load_passages, rrf, tokenize  # noqa: E402
from src.scoring import recall_at_k, source_found  # noqa: E402


def main() -> int:
    errors: list[str] = []

    def check(ok: bool, label: str) -> None:
        if not ok:
            errors.append(label)

    check(tokenize("Les piscines d'Île-de-France") == ["piscine", "ile", "france"], "tokenisation")

    # BM25 recalculé à la main : 2 textes, terme présent 1 fois dans le premier seulement,
    # longueurs égales à la moyenne -> score = idf = ln(1 + 1,5/1,5).
    s = BM25(["piscine Créteil", "gymnase Bondy"]).search("piscine", 5)
    check(len(s) == 1 and s[0][0] == 0 and math.isclose(s[0][1], math.log(2)), f"BM25 : {s}")

    # RRF : 7 est 1er et 2e (1/61 + 1/62), devant 5 (1er seulement, 1/61) et 9 (2e seulement, 1/62).
    check(rrf([[7, 9], [5, 7]]) == [7, 5, 9], "RRF")

    passages = load_passages()
    docs = [p for p in passages if "doc" in p]
    check(len({p["id"] for p in passages}) == len(passages), "identifiants de passages en double")
    longest = max(len(p["text"].split()) for p in docs)
    check(longest <= MAX_WORDS, f"passage de {longest} mots, plafond {MAX_WORDS}")
    print(f"{len(docs)} passages de documents (le plus long : {longest} mots, titres compris), "
          f"{len(passages) - len(docs)} fiches équipement")

    # Le découpage ne doit couper aucun extrait attendu par le jeu de test.
    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))["cases"]
    for c in cases:
        for src in c.get("sources", []):
            check(source_found(src, passages), f"{c['id']} : source introuvable après découpage {src}")

    # Recall@5 de BM25 seul, pour information (un seul composant de la recherche hybride).
    bm25 = BM25([p["text"] for p in passages])
    rec = {c["id"]: recall_at_k(c.get("sources", []), [passages[i] for i, _ in bm25.search(c["question"], 5)])
           for c in cases}
    rec = {k: v for k, v in rec.items() if v is not None}
    print(f"Recall@5 de BM25 seul : {sum(rec.values()) / len(rec):.3f} sur {len(rec)} cas ; "
          f"cas incomplets : {' '.join(f'{k}={v:.2f}' for k, v in rec.items() if v < 1)}")

    for e in errors:
        print("ERREUR", e)
    print(f"{len(errors)} erreur(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
