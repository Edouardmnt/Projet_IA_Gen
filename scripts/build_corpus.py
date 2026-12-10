"""Convertit les documents bruts (data/raw) en Markdown propre dans data/corpus/.

Le corpus produit est petit et versionné dans Git : c'est lui que le RAG indexe
et que le jeu de test cite (champ `sources`).

Usage : python scripts/build_corpus.py
"""
from __future__ import annotations

import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CORPUS = ROOT / "data" / "corpus"

# Blocs de navigation ou de métadonnées sans contenu utile pour répondre.
SKIP = {
    "FilDAriane", "Theme", "SousThemePere", "DossierPere", "Audience", "Canal", "SurTitre",
    "ServiceEnLigne", "Reference", "PourEnSavoirPlus", "OuSAdresser", "QuiPeutMAider",
    "Source", "Partenaire", "InformationComplementaire", "Montant", "Abreviation",
    "QuestionReponse", "CommentFaireSi", "VoirAussi", "Definition", "ActualiteLiee",
}
DC = "{http://purl.org/dc/elements/1.1/}"


def text_of(el: ET.Element) -> str:
    """Texte d'un élément, y compris ses enfants en ligne (liens, mises en évidence)."""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def render(el: ET.Element, depth: int, out: list[str]) -> None:
    tag = el.tag
    if tag in SKIP or tag.startswith(DC):
        return
    if tag in ("Titre", "TitreFlottant", "TitreRiche"):
        t = text_of(el)
        if t:
            out.append(f"\n{'#' * min(depth, 6)} {t}\n")
        return
    if tag == "Paragraphe":
        t = text_of(el)
        if t:
            out.append(t + "\n")
        return
    if tag == "Item":
        t = text_of(el)
        if t:
            out.append(f"- {t}")
        return
    if tag == "Cellule":
        return
    if tag == "Tableau":
        for row in el.iter("Rangée"):
            cells = [text_of(c) for c in row.iter("Cellule")]
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
        return
    child_depth = depth + 1 if tag in ("Chapitre", "SousChapitre", "Cas", "Situation", "BlocCas") else depth
    for child in el:
        render(child, child_depth, out)


def convert_fiche(xml_path: Path) -> str:
    root = ET.parse(xml_path).getroot()
    fid = root.get("ID")
    title = root.findtext(f"{DC}title", "").strip()
    desc = root.findtext(f"{DC}description", "").strip()
    date = root.findtext(f"{DC}date", "").replace("modified", "").strip()
    url = root.get("spUrl", "")
    body: list[str] = []
    for child in root:
        render(child, 2, body)
    # Le XML répète souvent le titre d'un cas (Titre puis TitreFlottant) : on retire les doublons.
    dedup: list[str] = []
    for line in body:
        if line.lstrip("\n").startswith("#") and dedup and dedup[-1] == line:
            continue
        dedup.append(line)
    text = "\n".join(dedup)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    header = f"Source : {url} (fiche {fid}, mise à jour {date})\n\n# {title}\n\n{desc}\n\n"
    return header + text + "\n"


def main() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    for old in CORPUS.glob("*.md"):
        old.unlink()
    n = 0
    for xml_path in sorted((RAW / "service_public").glob("*.xml")):
        md = convert_fiche(xml_path)
        (CORPUS / f"sp_{xml_path.stem}.md").write_text(md, encoding="utf-8")
        n += 1
    for md in sorted((RAW / "pass_sport").glob("*.md")):
        shutil.copy(md, CORPUS / f"passsport_{md.name}")
        n += 1
    print(f"{n} documents écrits dans {CORPUS}")


if __name__ == "__main__":
    main()
