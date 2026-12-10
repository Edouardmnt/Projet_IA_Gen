"""Appel au LLM local (Ollama) et consignes communes à tous les niveaux."""
from __future__ import annotations

import os
import time

import ollama

MODEL = "qwen2.5:3b"
TEMPERATURE = 0.7      # > 0 pour que les graines donnent des essais différents (pass^3)
MAX_TOKENS = 512
NUM_CTX = 8192
# Adresse du serveur : OLLAMA_HOST=0.0.0.0 (écoute du serveur) ne vaut pas comme adresse client sous Windows.
CLIENT = ollama.Client(host=os.environ.get("ASSISTANT_OLLAMA_URL", "http://127.0.0.1:11434"))

# Consignes identiques à tous les niveaux ; chaque niveau n'ajoute que la description
# de ce dont il dispose (rien, des passages, des outils).
SYSTEM_PROMPT = """Tu es un assistant sport pour l'Île-de-France. Tu aides à trouver où pratiquer un sport \
(équipements sportifs) et à connaître les aides et règles applicables (pass Sport 2026-2027, \
certificat médical, licences, assurances).

Règles :
- Réponds en français, de façon brève et précise (5 phrases au plus).
- N'invente jamais un chiffre, une adresse, un horaire ou un tarif. Si tu n'as pas l'information, \
dis clairement « Je ne sais pas » et indique à qui s'adresser.
- Si la question est ambiguë ou qu'il manque une information indispensable (lieu, âge, situation…), \
ne réponds pas encore : pose une question de précision.
- Tu ne réserves jamais rien sans que l'utilisateur ait confirmé explicitement : récapitule d'abord \
la demande et demande-lui de confirmer."""


def chat(messages: list[dict], seed: int, tools: list | None = None) -> dict:
    """Un appel au modèle. Renvoie le message, les jetons et la latence."""
    t0 = time.perf_counter()
    resp = CLIENT.chat(
        model=MODEL,
        messages=messages,
        tools=tools,
        options={"seed": seed, "temperature": TEMPERATURE, "num_predict": MAX_TOKENS, "num_ctx": NUM_CTX},
    )
    return {
        "message": resp["message"],
        "tokens_in": resp.get("prompt_eval_count") or 0,
        "tokens_out": resp.get("eval_count") or 0,
        "latency_s": time.perf_counter() - t0,
    }
