"""Recherche hybride : BM25 + embeddings, fusionnés par RRF. BM25 et RRF sont écrits sans framework.

Un passage est un dict : {"id", "text"} + {"doc"} (document de data/corpus/) ou {"equip"}
(fiche équipement Data ES). Ce sont les clés que lit src/scoring.py pour le Recall@5.
"""
from __future__ import annotations

import gzip
import hashlib
import heapq
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.scoring import normalize

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
CARDS_PATH = ROOT / "data" / "equipements" / "cards.jsonl.gz"

# ------------------------------------------------------------------- découpage

MAX_WORDS = 300      # plafond d'un passage : environ 450 jetons, sous les 512 lus par le modèle d'embeddings
OVERLAP_WORDS = 40   # chevauchement maximal entre deux passages consécutifs d'un même document


def split_units(markdown: str) -> list[tuple[str, str]]:
    """Découpe un document en unités (fil d'Ariane des titres, ligne de texte).

    Le fil d'Ariane (« Club > Vous êtes mineur > … ») compte : sans lui, deux paragraphes
    presque identiques sur les majeurs et les mineurs seraient impossibles à distinguer.
    """
    units: list[tuple[str, str]] = []
    path: list[tuple[int, str]] = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line or line.startswith("Source : "):
            continue
        m = re.match(r"(#+)\s+(.*)", line)
        if m:
            depth = len(m.group(1))
            path = [p for p in path if p[0] < depth] + [(depth, m.group(2))]
            continue
        crumb = " > ".join(title for depth, title in path if depth > 1)
        units.append((crumb, line))
    return units


def chunk_document(doc: str, markdown: str) -> list[dict]:
    """Regroupe les unités en passages de MAX_WORDS mots au plus, avec chevauchement."""
    m = re.search(r"^# (.+)$", markdown, flags=re.M)
    title = m.group(1).strip() if m else doc

    def render(units: list[tuple[str, str]]) -> str:
        lines, last = [f"Document : {title}"], ""
        for crumb, text in units:
            if crumb and crumb != last:
                lines.append(f"[{crumb}]")
            last = crumb
            lines.append(text)
        return "\n".join(lines)

    def words(units: list[tuple[str, str]]) -> int:
        return len(render(units).split())  # titres compris : c'est ce texte que le modèle lit

    groups: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    for unit in split_units(markdown):
        if current and words(current + [unit]) > MAX_WORDS:
            groups.append(current)
            # Chevauchement : on reprend les dernières lignes entières du passage précédent,
            # sauf si la ligne suivante est si longue qu'elles feraient déborder le passage.
            tail: list[tuple[str, str]] = []
            for prev in reversed(current):
                candidate = [prev] + tail
                if (sum(len(u[1].split()) for u in candidate) > OVERLAP_WORDS
                        or words(candidate + [unit]) > MAX_WORDS):
                    break
                tail = candidate
            current = tail
        current.append(unit)
    if current:
        groups.append(current)

    return [{"id": f"{doc}#{i}", "doc": doc, "text": render(g)} for i, g in enumerate(groups)]


def load_passages() -> list[dict]:
    """Tous les passages, dans un ordre stable : documents découpés, puis fiches équipement."""
    passages = []
    for path in sorted(CORPUS_DIR.glob("*.md")):
        passages += chunk_document(path.stem, path.read_text(encoding="utf-8"))
    with gzip.open(CARDS_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            card = json.loads(line)
            passages.append({"id": card["id"], "equip": card["id"], "text": card["text"]})
    return passages


# ------------------------------------------------------------------------ BM25

STOPWORDS = frozenset("""
a ai au aux avec c ce ces cet cette d dans de des du elle en est et eu il ils j je l la le les leur lui
m ma mais me mes moi mon n ne nos notre nous on ou par pas pour qu que quel quelle quelles quels qui s sa
se ses si son sont sur t ta te tes toi ton tu un une vos votre vous y
""".split())


def tokenize(text: str) -> list[str]:
    """Minuscules, sans accents ni mots vides ; le « s » ou « x » final est retiré (pluriels)."""
    tokens = []
    for t in re.findall(r"[a-z0-9]+", normalize(text)):
        if t in STOPWORDS:
            continue
        tokens.append(t[:-1] if len(t) > 3 and t[-1] in "sx" else t)
    return tokens


class BM25:
    """BM25 Okapi avec index inversé.

    score(q, p) = Σ_t idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|p|/moy))
    """

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [tokenize(t) for t in texts]
        n = len(docs)
        mean = (sum(len(d) for d in docs) / n) or 1.0
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                postings[term].append((i, tf))
        norm = [k1 * (1 - b + b * len(d) / mean) for d in docs]
        # Poids calculés une fois pour toutes : une requête ne fait plus que des additions.
        self.weights: dict[str, list[tuple[int, float]]] = {}
        for term, plist in postings.items():
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            self.weights[term] = [(i, idf * tf * (k1 + 1) / (tf + norm[i])) for i, tf in plist]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Les k meilleurs (indice du passage, score), du meilleur au moins bon."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            for i, w in self.weights.get(term, ()):
                scores[i] += w
        # Égalité départagée par l'indice : le classement est le même à chaque lancement.
        return heapq.nsmallest(k, scores.items(), key=lambda x: (-x[1], x[0]))


# ------------------------------------------------------------------ fusion RRF

def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion : score(p) = Σ 1/(k + rang), le rang commençant à 1.

    On fusionne des rangs et non des scores : un score BM25 (non borné) et un cosinus
    (entre −1 et 1) ne sont pas sur la même échelle.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            scores[i] += 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


# ------------------------------------------------------------------ embeddings

EMBED_MODEL = "intfloat/multilingual-e5-small"  # multilingue, 384 dimensions, lit 512 jetons
INDEX_DIR = ROOT / "data" / "index"             # ignoré par Git, reconstruit à la demande


class Embeddings:
    """Recherche sémantique : cosinus entre le vecteur de la question et ceux des passages.

    Les vecteurs sont calculés une seule fois. Le nom du fichier contient une empreinte des textes
    et du modèle : si l'un des deux change, l'index est recalculé au lieu d'être réutilisé à tort.
    """

    def __init__(self, texts: list[str], model_name: str = EMBED_MODEL):
        # Import ici : torch met plusieurs secondes à charger, inutile pour BM25 seul.
        from sentence_transformers import SentenceTransformer
        try:
            # Modèle déjà téléchargé : on n'interroge pas le réseau, qui peut être lent ou coupé.
            self.model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except OSError:
            self.model = SentenceTransformer(model_name, device="cpu")
        digest = hashlib.sha256("\0".join([model_name, *texts]).encode("utf-8")).hexdigest()[:12]
        path = INDEX_DIR / f"embeddings_{digest}.npy"
        if path.exists():
            self.vectors = np.load(path)
        else:
            print(f"Calcul des vecteurs de {len(texts)} passages (une seule fois, plusieurs minutes)…", flush=True)
            # « passage: » et « query: » : préfixes avec lesquels les modèles E5 ont été entraînés.
            self.vectors = self._encode([f"passage: {t}" for t in texts], progress=True)
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            np.save(path, self.vectors)

    def _encode(self, texts: list[str], progress: bool = False) -> np.ndarray:
        # Vecteurs de norme 1 : le produit scalaire est alors égal au cosinus.
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                            show_progress_bar=progress), dtype=np.float32)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.vectors @ self._encode([f"query: {query}"])[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order]


# ----------------------------------------------------------- recherche hybride

DEPTH = 50  # passages gardés dans chaque classement avant la fusion


class Retriever:
    def __init__(self):
        self.passages = load_passages()
        texts = [p["text"] for p in self.passages]
        self.bm25 = BM25(texts)
        self.embeddings = Embeddings(texts)

    def search(self, query: str, k: int = 5) -> list[dict]:
        lexical = [i for i, _ in self.bm25.search(query, DEPTH)]
        semantic = [i for i, _ in self.embeddings.search(query, DEPTH)]
        return [self.passages[i] for i in rrf([lexical, semantic])[:k]]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Chargé au premier appel, puis gardé en mémoire."""
    return Retriever()


def search(query: str, k: int = 5) -> list[dict]:
    """Les k meilleurs passages pour la question (réutilisé par les niveaux 2 et 3)."""
    return get_retriever().search(query, k)


# ------------------------------------------------------------ reranking (niveau 3)

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # multilingue, entraîné sur mMARCO (dont le français)
RERANK_DEPTH = 20  # candidats de la recherche hybride relus par le cross-encoder


class Reranker:
    """Cross-encoder : lit la question et le passage ensemble, puis note leur pertinence.

    Plus précis que les embeddings, qui codent question et passage séparément, mais trop lent pour
    23 685 passages : on ne relit que les RERANK_DEPTH premiers de la recherche hybride.
    """

    def __init__(self, model_name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        try:
            self.model = CrossEncoder(model_name, device="cpu", max_length=512, local_files_only=True)
        except OSError:
            self.model = CrossEncoder(model_name, device="cpu", max_length=512)

    def rerank(self, query: str, passages: list[dict], k: int) -> list[dict]:
        scores = self.model.predict([(query, p["text"]) for p in passages], batch_size=8)
        order = sorted(range(len(passages)), key=lambda i: (-float(scores[i]), i))  # stable si égalité
        return [passages[i] for i in order[:k]]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()


def search_reranked(query: str, k: int = 5) -> list[dict]:
    """Recherche hybride sur RERANK_DEPTH passages, puis les k meilleurs selon le cross-encoder."""
    return get_reranker().rerank(query, search(query, RERANK_DEPTH), k)
