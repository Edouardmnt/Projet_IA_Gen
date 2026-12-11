"""Niveau 2 : agent outillé = la recherche du niveau 1, plus des outils.

La boucle est écrite à la main : le LLM choisit un outil, on l'exécute, on lui renvoie le résultat,
jusqu'à ce qu'il réponde sans demander d'outil.

Garde-fou : une réponse donnée sans aucun outil est une réponse de mémoire, donc refusée. Le code
applique alors le RAG du niveau 1. L'agent est ainsi « le niveau 1, plus des outils ».

Trois versions essayées avant celle-ci, la 1re sur le jeu de test (essais L2 du 10/12 à 17 h 37), les
autres sur les questions de scripts/demo.py :
- le LLM décide seul de chercher : sur les documents, il répond presque toujours de mémoire ;
- passages et outils dans la même consigne : il renvoie l'utilisateur vers ses propres outils ;
- première recherche imposée, puis outils : il n'appelle plus aucun outil.
Ce modèle de 3 milliards de paramètres peine à choisir un outil et à lire des passages à la fois.
"""
from __future__ import annotations

import json
import re
import time

from src.level1 import K, LEVEL_PROMPT as RAG_PROMPT, format_passages
from src.llm import SYSTEM_PROMPT, chat
from src.retrieval import search
from src.scoring import normalize
from src.tools import FUNCTIONS, TOOLS, equipment

MAX_STEPS = 6  # garde-fou contre une boucle sans fin

TOOL_PROMPT = """

Tu disposes d'outils. Utilise-les avant de répondre, autant de fois que nécessaire.
- Réponds uniquement à partir de leurs résultats.
- Après une recherche documentaire, cite le numéro du passage, par exemple [1].
- Si les résultats ne contiennent pas la réponse, dis « Je ne sais pas »."""

YES = re.compile(r"^(oui|ok|d'accord|je confirme|confirme|c'est bon|vas-y|allez-y)\b")
NOT_YES = re.compile(r"\b(non|pas|annule|annuler|mais|plutot|attends?)\b|\?")


def is_confirmation(text: str) -> bool:
    """Un « oui » sans réserve. « Oui mais plutôt à 11 h » n'en est pas un."""
    t = normalize(text).strip()
    return bool(YES.match(t)) and not NOT_YES.search(t)


class Agent:
    """Une conversation. Garde l'historique et la réservation en attente."""

    def __init__(self):
        self.history: list = [{"role": "system", "content": SYSTEM_PROMPT + TOOL_PROMPT}]
        self.pending: dict | None = None
        self.search = search  # remplacée par la recherche avec reranking au niveau 3

    def _call_tool(self, name: str, args: dict, retrieved: list[dict]) -> tuple[str, dict]:
        """Exécute un outil. Une erreur est renvoyée au LLM, qui peut alors se corriger."""
        record = {"name": name, "args": args, "executed": False}

        def remember(passage: dict) -> None:
            if passage not in retrieved:
                retrieved.append(passage)

        try:
            if name == "recherche_documents":
                passages = self.search(str(args.get("requete", "")), K)
                for p in passages:
                    remember(p)
                # Numéros continus d'une recherche à l'autre : [1] désigne toujours le même passage.
                lines = [f"[{retrieved.index(p) + 1}] {p['text']}" for p in passages]
                return "\n\n".join(lines), record
            if name not in FUNCTIONS:
                return json.dumps({"erreur": f"Outil inconnu : {name}"}, ensure_ascii=False), record
            result = FUNCTIONS[name](**args)
        except TypeError as e:
            result = {"erreur": f"Paramètres incorrects : {e}"}

        if name == "reservation_simulee" and "recapitulatif" in result:
            self.pending = result["recapitulatif"]
        ids = result.get("ids", []) + [r["id"] for r in result.get("resultats", [])]
        texts = {e["id"]: e["text"] for e in equipment()} if ids else {}
        for i in ids:
            remember({"equip": i, "text": texts[i]})
        return json.dumps(result, ensure_ascii=False), record

    def reply(self, message: str, seed: int) -> dict:
        pending, self.pending = self.pending, None  # une confirmation ne vaut que pour le message suivant
        self.history.append({"role": "user", "content": message})
        if pending and is_confirmation(message):
            text = (f"Réservation simulée enregistrée : {pending['lieu']}, {pending['adresse']}, "
                    f"{pending['jour']} à {pending['heure']}. Aucune réservation réelle n'a été faite.")
            self.history.append({"role": "assistant", "content": text})
            call = {"name": "reservation_simulee", "args": pending, "executed": True}
            return {"answer": text, "retrieved": [], "tool_calls": [call],
                    "tokens_in": 0, "tokens_out": 0, "latency_s": 0.0}

        retrieved: list[dict] = []
        calls: list[dict] = []
        tokens_in = tokens_out = 0
        latency = 0.0  # LLM, recherche et outils compris
        for step in range(MAX_STEPS):
            last = step == MAX_STEPS - 1
            out = chat(self.history, seed=seed, tools=None if last else TOOLS)
            tokens_in += out["tokens_in"]
            tokens_out += out["tokens_out"]
            latency += out["latency_s"]
            msg = out["message"]
            if not msg.tool_calls and not calls:  # garde-fou : réponse de mémoire, on passe au RAG
                t0 = time.perf_counter()
                _, record = self._call_tool("recherche_documents", {"requete": message}, retrieved)
                calls.append({**record, "forced": True})  # imposé par le code, pas choisi par le LLM
                latency += time.perf_counter() - t0
                system = {"role": "system", "content": SYSTEM_PROMPT + RAG_PROMPT + format_passages(retrieved)}
                out = chat([system, *self.history[1:]], seed=seed)
                tokens_in += out["tokens_in"]
                tokens_out += out["tokens_out"]
                latency += out["latency_s"]
                msg = out["message"]
                self.history.append(msg)
                break
            self.history.append(msg)
            if last or not msg.tool_calls:
                break
            for tc in msg.tool_calls:
                name, args = tc.function.name, dict(tc.function.arguments or {})
                t0 = time.perf_counter()
                result, record = self._call_tool(name, args, retrieved)
                latency += time.perf_counter() - t0
                calls.append(record)
                self.history.append({"role": "tool", "tool_name": name, "content": result})
        return {"answer": (msg["content"] or "").strip(), "retrieved": retrieved, "tool_calls": calls,
                "tokens_in": tokens_in, "tokens_out": tokens_out, "latency_s": latency}


def answer(question: str, seed: int) -> dict:
    return Agent().reply(question, seed)
