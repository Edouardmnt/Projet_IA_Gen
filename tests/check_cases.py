"""Vérifie la cohérence du jeu de test avec l'instantané des données.

- répartition des types (20 doc, 10 multi, 5 no_answer, 5 ambiguous) ;
- chaque extrait `evidence` figure mot pour mot dans data/corpus/<doc>.md ;
- chaque `equip` existe dans Data ES, est ouvert au public et a sa fiche équipement ;
- la réponse de référence satisfait ses propres `key_facts` ;
- aucun fait clé ne figure déjà dans la question (sinon répéter la question suffirait).

Usage : python tests/check_cases.py
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"doc": 20, "multi": 10, "no_answer": 5, "ambiguous": 5}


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


def main() -> int:
    cases = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))["cases"]
    errors: list[str] = []

    for c in cases:
        if not facts_ok(c["expected_answer"], c["key_facts"]):
            errors.append(f"{c['id']} : la réponse de référence ne satisfait pas ses faits clés")
        for group in c["key_facts"]:
            if any(contains(c["question"], alt) for alt in group):
                errors.append(f"{c['id']} : fait clé déjà présent dans la question : {group}")

    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        errors.append("identifiants en double")
    counts = Counter(c["type"] for c in cases)
    if dict(counts) != EXPECTED:
        errors.append(f"répartition {dict(counts)} au lieu de {EXPECTED}")

    corpus = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / "data" / "corpus").glob("*.md")}
    equips: dict[str, dict] = {}
    es_path = ROOT / "data" / "raw" / "data_es_idf.csv"
    with es_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            equips[row["equip_numero"]] = row

    cards_path = ROOT / "data" / "equipements" / "cards.jsonl.gz"
    with gzip.open(cards_path, "rt", encoding="utf-8") as f:
        card_ids = {json.loads(line)["id"] for line in f}

    for c in cases:
        for s in c.get("sources", []):
            if "equip" in s and s["equip"] not in card_ids:
                errors.append(f"{c['id']} : pas de fiche équipement pour {s['equip']}")
            if "doc" in s:
                text = corpus.get(s["doc"])
                if text is None:
                    errors.append(f"{c['id']} : document inconnu {s['doc']}")
                elif s["evidence"] not in text:
                    errors.append(f"{c['id']} : extrait absent de {s['doc']} : {s['evidence']!r}")
            if "equip" in s:
                e = equips.get(s["equip"])
                if e is None:
                    errors.append(f"{c['id']} : équipement inconnu {s['equip']}")
                elif e["equip_ouv_public_bool"] != "true":
                    errors.append(f"{c['id']} : équipement non ouvert au public {s['equip']}")

    for e in errors:
        print("ERREUR", e)
    print(f"{len(cases)} cas, {dict(counts)}, {len(errors)} erreur(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
