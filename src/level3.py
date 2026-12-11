"""Niveau 3 : l'agent du niveau 2, avec reranking des passages par un cross-encoder.

Un seul changement par rapport au niveau 2 : la recherche documentaire (outil recherche_documents et
repli sur le RAG) relit les 20 premiers passages de la recherche hybride avec un cross-encoder et garde
les 5 meilleurs. Outils, consignes, modèle et boucle sont identiques.
"""
from __future__ import annotations

from src.level2 import Agent as Level2Agent
from src.retrieval import search_reranked


class Agent(Level2Agent):
    def __init__(self):
        super().__init__()
        self.search = search_reranked


def answer(question: str, seed: int) -> dict:
    return Agent().reply(question, seed)
