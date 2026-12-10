"""Télécharge et fige l'instantané des données (à lancer une seule fois, avant le niveau 1).

Sources (toutes sous Licence Ouverte 2.0) :
  1. Data ES (ministère des Sports), filtré sur l'Île-de-France, via l'API Opendatasoft.
  2. Fiches pratiques Service-Public « Particuliers » (dump XML officiel de la DILA),
     dont on ne garde que les fiches liées au sport.

Le pass Sport (décret) se récupère à la main : voir data/README.md.

Usage : python scripts/download_data.py [--force]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"

DATA_ES_URL = (
    "https://equipements.sports.gouv.fr/api/explore/v2.1/catalog/datasets/data-es/exports/csv"
    "?refine=reg_nom%3A%22%C3%8Ele-de-France%22&delimiter=%3B"
)
SP_URL = "https://lecomarquage.service-public.gouv.fr/vdd/3.5/part/zip/vosdroits-latest.zip"

# Fiches Service-Public retenues, choisies à la main dans le dump (le filtre par mots-clés
# remontait des fiches sur les armes, la chasse ou les animaux). Toute modification est datée
# et justifiée dans data/README.md.
SP_FICHES = {
    # Pratique sportive
    "N184": "Dossier Sport",
    "F1029": "Licence sportive (mentionne le pass Sport)",
    "F1030": "Certificat médical pour faire du sport",
    "F2143": "Assurances pour le sport",
    "F308": "Trottinette, rollers, skateboard",
    # Événements et sécurité
    "F1318": "Sécurité dans les stades",
    "F32962": "Interdiction de stade",
    "F35116": "Interdiction de déplacement des supporters",
    "F34326": "Course à pied ou marche sur la voie publique",
    "F34667": "Course cycliste sur la voie publique",
    # Aides financières
    "F33680": "Aide aux loisirs pour les enfants",
    "F38579": "Étudiant : aides financières (mentionne le pass Sport)",
    "F2038": "Aide aux vacances enfants ou familles",
    # Santé et handicap
    "F34068": "ALD (activité physique adaptée, sport sur ordonnance)",
    "F2326": "Étudiant en situation de handicap",
    "F967": "Visites médicales de l'enfant",
    "F3077": "Accident de la vie courante : indemnisation",
    "F32556": "Vacances à la montagne : assurance",
    # Clubs (associations)
    "F1124": "Assurance des associations",
    "F11966": "Agrément d'une association",
    "F3180": "Subventions versées aux associations",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, timeout: int = 300) -> bytes:
    print(f"GET {url}")
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "projet-etudiant-ia-gen"})
    r.raise_for_status()
    print(f"  {len(r.content) / 1e6:.1f} Mo")
    return r.content


def get_data_es(force: bool) -> Path:
    out = RAW / "data_es_idf.csv"
    if out.exists() and not force:
        print(f"déjà présent : {out}")
        return out
    out.write_bytes(download(DATA_ES_URL))
    # csv.reader gère les champs entre guillemets qui contiennent des retours à la ligne.
    with out.open(encoding="utf-8", newline="") as f:
        n = sum(1 for _ in csv.reader(f, delimiter=";")) - 1
    print(f"  {n} équipements en Île-de-France")
    return out


def get_service_public(force: bool) -> Path:
    out_dir = RAW / "service_public"
    zip_path = RAW / "vosdroits-latest.zip"
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        print(f"déjà présent : {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.xml"):
        old.unlink()
    zip_path.write_bytes(download(SP_URL))
    zf = zipfile.ZipFile(zip_path)
    by_id = {Path(n).stem: n for n in zf.namelist() if n.endswith(".xml")}
    missing = []
    for fid, label in SP_FICHES.items():
        if fid not in by_id:
            missing.append(fid)
            continue
        (out_dir / f"{fid}.xml").write_bytes(zf.read(by_id[fid]))
        print(f"  + {fid} : {label}")
    print(f"  {len(SP_FICHES) - len(missing)} fiches extraites")
    if missing:
        print(f"  ATTENTION, fiches absentes du dump : {missing}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="retélécharger même si présent")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    es = get_data_es(args.force)
    sp = get_service_public(args.force)

    manifest = {
        "snapshot_date": date.today().isoformat(),
        "licence": "Licence Ouverte 2.0 (Etalab)",
        "sources": {
            "data_es_idf.csv": {"url": DATA_ES_URL, "sha256": sha256(es)},
            "service_public/": {
                "url": SP_URL,
                "files": {p.name: sha256(p) for p in sorted(sp.glob("*.xml"))},
            },
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"manifeste écrit : {MANIFEST}")


if __name__ == "__main__":
    sys.exit(main())
