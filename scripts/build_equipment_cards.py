"""Transforme chaque équipement Data ES ouvert au public en une courte fiche texte.

Ces fiches sont indexées par le RAG (niveau 1) comme des passages, au même titre que les
documents de data/corpus/. Les champs structurés (`meta`) servent aussi à l'outil de
recherche d'équipements du niveau 2 : les deux niveaux lisent donc les mêmes données.

Sortie : data/equipements/cards.jsonl.gz, une ligne JSON par équipement :
  {"id": "E001I786460055", "text": "...", "meta": {...}}

Usage : python scripts/build_equipment_cards.py
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "data_es_idf.csv"
OUT = ROOT / "data" / "equipements" / "cards.jsonl.gz"


def clean(v: str | None) -> str:
    v = (v or "").strip()
    return "" if v.lower() in ("", "null", "none", "nan") else " ".join(v.split())


def as_list(v: str | None) -> list[str]:
    """Les colonnes multi-valeurs sont au format JSON (["Bus", "Métro"]) ou séparées par des virgules."""
    v = clean(v)
    if not v:
        return []
    if v.startswith("["):
        try:
            return [clean(x) for x in json.loads(v) if clean(x)]
        except json.JSONDecodeError:
            pass
    return [clean(x) for x in v.split(",") if clean(x)]


def num(v: str | None) -> float | None:
    try:
        return float(clean(v))
    except ValueError:
        return None


def fmt(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def yes(v: str | None) -> bool:
    return clean(v).lower() == "true"


def card(r: dict) -> dict:
    name = clean(r["equip_nom"]).title()
    inst = clean(r["inst_nom"]).title()
    commune = clean(r["new_name"])
    lines = [
        f"{name} — {inst}",
        f"Type : {clean(r['equip_type_name'])} ({clean(r['equip_type_famille'])}).",
        f"Adresse : {clean(r['inst_adresse'])}, {clean(r['inst_cp'])} {commune} ({clean(r['dep_nom'])}).",
    ]
    sports = as_list(r.get("aps_name"))
    if sports:
        lines.append("Activités : " + ", ".join(sports[:8]) + ".")
    if clean(r.get("equip_nature")):
        lines.append(f"Nature : {clean(r['equip_nature'])}.")

    dims = []
    for col, label in (("equip_bassin_long", "bassin de {} m de long"), ("equip_long", "{} m de long"),
                       ("equip_larg", "{} m de large"), ("equip_sae_haut", "mur de {} m de haut")):
        x = num(r.get(col))
        if x:
            dims.append(label.format(fmt(x)))
        if col == "equip_bassin_long" and x:
            break  # pour une piscine, la longueur du bassin suffit
    if dims:
        lines.append("Dimensions : " + ", ".join(dims) + ".")

    acces = ["accès libre" if yes(r["equip_acc_libre"]) else "accès non libre"]
    if yes(r["equip_eclair"]):
        acces.append("éclairé")
    if yes(r["equip_douche"]):
        acces.append("douches")
    lines.append("Accès : " + ", ".join(acces) + ".")

    # Deux niveaux distincts dans Data ES : l'équipement lui-même (equip_pmr_acc) et
    # l'installation qui l'abrite (inst_acc_handi_type). On ne les mélange pas.
    pmr = yes(r["equip_pmr_acc"])
    lines.append("Accessibilité de l'équipement : " + (
        "accessible aux personnes à mobilité réduite." if pmr
        else "non renseigné comme accessible aux personnes à mobilité réduite."))
    handi = as_list(r.get("inst_acc_handi_type"))
    if handi:
        lines.append("Installation adaptée pour : " + ", ".join(handi) + ".")

    trans = as_list(r.get("inst_trans_type"))
    if trans:
        lines.append("Transports en commun : " + ", ".join(trans) + ".")
    lines.append(f"Identifiant Data ES : {r['equip_numero']}.")

    lat = lon = None
    coords = clean(r.get("equip_coordonnees"))
    if coords:
        lat, lon = (float(x) for x in coords.split(","))

    return {
        "id": r["equip_numero"],
        "text": "\n".join(lines),
        "meta": {
            "nom": name, "installation": inst, "type": clean(r["equip_type_name"]),
            "famille": clean(r["equip_type_famille"]), "activites": sports,
            "adresse": clean(r["inst_adresse"]), "cp": clean(r["inst_cp"]), "commune": commune,
            "dep_code": clean(r["dep_code"]), "lat": lat, "lon": lon,
            "acces_libre": yes(r["equip_acc_libre"]), "pmr": pmr,
            "bassin_long": num(r.get("equip_bassin_long")), "maj": clean(r.get("equip_maj_date")),
        },
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    # utf-8-sig : le CSV exporté commence par un BOM
    with SRC.open(encoding="utf-8-sig", newline="") as f, \
            gzip.open(OUT, "wt", encoding="utf-8", compresslevel=9) as out:
        for r in csv.DictReader(f, delimiter=";"):
            if r["equip_ouv_public_bool"] != "true":
                continue
            out.write(json.dumps(card(r), ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} fiches équipement écrites dans {OUT} ({OUT.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
