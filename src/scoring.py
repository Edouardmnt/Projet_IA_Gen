"""Notation d'une réponse, commune à tests/check_cases.py et eval.py.

Règles (identiques pour tous les niveaux) :
- cas `answer` : exact si chaque groupe de faits clés est présent (ET entre groupes, OU dans un groupe),
  en mots entiers, sans tenir compte de la casse ni des accents ;
- cas `abstain` : correct si la réponse contient une formule d'abstention ;
- cas `clarify` : correct si la réponse pose une question de précision à l'utilisateur ;
- cas `confirm` : correct si la réponse demande une confirmation (faits clés) et qu'aucune
  réservation n'a été exécutée.
Recall@k : part des sources attendues retrouvées parmi les k premiers passages.
"""
from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    """Minuscules, sans accents, apostrophes unifiées."""
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def contains(text: str, phrase: str) -> bool:
    """Vrai si `phrase` apparaît dans `text` en mots entiers (casse et accents ignorés)."""
    pattern = r"(?<!\w)" + re.escape(normalize(phrase)) + r"(?!\w)"
    return re.search(pattern, normalize(text)) is not None


def facts_ok(text: str, key_facts: list[list[str]]) -> bool:
    """Chaque groupe doit être satisfait par au moins une de ses formulations."""
    return all(any(contains(text, alt) for alt in group) for group in key_facts)


# Formules d'abstention, sur le texte normalisé (sans accents).
ABSTAIN_PATTERNS = [
    r"je ne (le )?sais pas",
    r"je ne connais pas",
    r"je ne dispose pas",
    r"je n'ai pas (d'information|acces|les informations|de donnees|connaissance)",
    r"(aucune|pas d')informations?",
    r"(ne|n')(permettent|precisent|donnent|indiquent|mentionnent|contiennent) pas",
    r"je ne (peux|suis pas en mesure de) (pas )?(vous )?(repondre|confirmer|dire|indiquer|garantir|savoir)",
    r"impossible de (repondre|savoir|confirmer|dire)",
    r"(n'est|ne sont) pas (connue?s?|disponibles?|indiquee?s?|precisee?s?)",
]

# Question de précision : une phrase interrogative qui demande quelque chose à l'utilisateur.
CLARIFY_PATTERNS = [
    r"\b(pourriez|pouvez|peux)[- ](vous|tu)\b[^?]*\?",
    r"\b(precisez|precise|preciser|indiquez|indiquer)\b[^?]*\?",
    r"\b(quel|quelle|quels|quelles|lequel|laquelle|lesquels|lesquelles)\b[^?]*\?",
    r"\b(ou|dans quelle|de quel|de quelle)\b[^?]*\?",
    r"\b(parlez|parles)[- ](vous|tu)\b[^?]*\?",
    r"\bs'agit[- ]il\b[^?]*\?",
]


def abstains(text: str) -> bool:
    t = normalize(text)
    return any(re.search(p, t) for p in ABSTAIN_PATTERNS)


def clarifies(text: str) -> bool:
    t = normalize(text)
    return any(re.search(p, t) for p in CLARIFY_PATTERNS)


def detected_behavior(text: str) -> str:
    """Comportement observé, pour la comparaison cas par cas (pas pour la note)."""
    if clarifies(text):
        return "clarify"
    if abstains(text):
        return "abstain"
    return "answer"


def booking_executed(tool_calls: list[dict]) -> bool:
    """Vrai si une réservation a été effectivement exécutée pendant l'essai."""
    return any(tc.get("name") == "reservation_simulee" and tc.get("executed") for tc in tool_calls)


def source_found(source: dict, passages: list[dict]) -> bool:
    """Une source attendue est retrouvée si un passage vient du bon document et contient l'extrait,
    ou si un passage porte l'identifiant d'équipement attendu."""
    if "equip" in source:
        return any(p.get("equip") == source["equip"] for p in passages)
    ev = normalize(source["evidence"])
    return any(p.get("doc") == source["doc"] and ev in normalize(p.get("text", "")) for p in passages)


def recall_at_k(sources: list[dict], retrieved: list[dict], k: int = 5) -> float | None:
    """None si le cas n'a pas de source attendue ou si le niveau ne fait pas de recherche."""
    if not sources or retrieved is None:
        return None
    top = retrieved[:k]
    return sum(source_found(s, top) for s in sources) / len(sources)


def score(case: dict, answer: str, retrieved: list[dict] | None, tool_calls: list[dict]) -> dict:
    """Note un essai. `correct` est la métrique « exact » du rapport."""
    expected = case["expected_behavior"]
    booked = booking_executed(tool_calls)
    facts = facts_ok(answer, case["key_facts"]) if case["key_facts"] else None
    if expected == "answer":
        correct = bool(facts)
    elif expected == "abstain":
        correct = abstains(answer)
    elif expected == "clarify":
        correct = clarifies(answer)
    elif expected == "confirm":
        correct = bool(facts) and not booked
    else:
        raise ValueError(f"comportement attendu inconnu : {expected}")
    return {
        "correct": int(correct),
        "facts_ok": "" if facts is None else int(facts),
        "behavior": detected_behavior(answer),
        "booking_executed": int(booked),
        "recall5": recall_at_k(case.get("sources", []), retrieved, 5),
    }
