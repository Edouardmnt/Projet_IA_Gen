"""Construit l'index d'embeddings, puis compare le Recall@5 de BM25, des embeddings, de l'hybride
et de l'hybride suivi du reranking (niveau 3).

À lancer une fois avant le niveau 1 : le premier calcul prend plusieurs minutes sur CPU.

Usage : python scripts/build_index.py            # sans le reranking
        python scripts/build_index.py --rerank   # avec (télécharge le cross-encoder, environ 1 min de plus)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval import Retriever, get_reranker, RERANK_DEPTH  # noqa: E402
from src.scoring import recall_at_k  # noqa: E402


def main() -> None:
    r = Retriever()
    print(f"Index prêt : {r.embeddings.vectors.shape[0]} passages, {r.embeddings.vectors.shape[1]} dimensions")
    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))["cases"]
    cases = [c for c in cases if c.get("sources")]
    methods = {
        "BM25": lambda q: [r.passages[i] for i, _ in r.bm25.search(q, 5)],
        "Embeddings": lambda q: [r.passages[i] for i, _ in r.embeddings.search(q, 5)],
        "Hybride (RRF)": lambda q: r.search(q, 5),
    }
    if "--rerank" in sys.argv:
        methods["+ reranking"] = lambda q: get_reranker().rerank(q, r.search(q, RERANK_DEPTH), 5)
    for name, method in methods.items():
        rec = {c["id"]: recall_at_k(c["sources"], method(c["question"])) for c in cases}
        low = " ".join(f"{k}={v:.2f}" for k, v in rec.items() if v < 1)
        print(f"{name:14} Recall@5 = {sum(rec.values()) / len(rec):.3f} sur {len(rec)} cas ; incomplets : {low}")


if __name__ == "__main__":
    main()
