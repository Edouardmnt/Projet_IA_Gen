"""Niveau 0 : le LLM seul, sans documents ni outils (référence)."""
from __future__ import annotations

from src.llm import SYSTEM_PROMPT, chat

LEVEL_PROMPT = "\n\nTu n'as accès à aucun document ni outil : réponds avec tes seules connaissances."


def answer(question: str, seed: int) -> dict:
    """Interface commune à tous les niveaux.

    Renvoie : answer (texte), retrieved (passages consultés, None si pas de recherche),
    tool_calls (appels d'outils), tokens_in, tokens_out, latency_s.
    """
    out = chat(
        [{"role": "system", "content": SYSTEM_PROMPT + LEVEL_PROMPT},
         {"role": "user", "content": question}],
        seed=seed,
    )
    return {
        "answer": out["message"]["content"].strip(),
        "retrieved": None,
        "tool_calls": [],
        "tokens_in": out["tokens_in"],
        "tokens_out": out["tokens_out"],
        "latency_s": out["latency_s"],
    }
