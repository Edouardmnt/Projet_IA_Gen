"""Niveau 1 : RAG hybride. Le même LLM que le niveau 0, avec 5 passages en plus."""
from __future__ import annotations

import time

from src.llm import SYSTEM_PROMPT, chat
from src.retrieval import search

K = 5

LEVEL_PROMPT = """

Tu disposes des passages numérotés ci-dessous, extraits de documents officiels et de la base \
des équipements sportifs Data ES.
- Réponds uniquement à partir de ces passages.
- Cite le numéro du passage après chaque information, par exemple [1].
- Si les passages ne contiennent pas la réponse, dis « Je ne sais pas ».

Passages :

"""


def format_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[{n}] {p['text']}" for n, p in enumerate(passages, start=1))


def answer(question: str, seed: int) -> dict:
    t0 = time.perf_counter()
    passages = search(question, K)
    search_s = time.perf_counter() - t0
    out = chat(
        [{"role": "system", "content": SYSTEM_PROMPT + LEVEL_PROMPT + format_passages(passages)},
         {"role": "user", "content": question}],
        seed=seed,
    )
    return {
        "answer": out["message"]["content"].strip(),
        "retrieved": passages,
        "tool_calls": [],
        "tokens_in": out["tokens_in"],
        "tokens_out": out["tokens_out"],
        "latency_s": search_s + out["latency_s"],  # recherche comprise
    }
