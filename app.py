"""Interface de démonstration (vidéo) : discuter avec un niveau, comparer les quatre, lire les résultats.

Usage : streamlit run app.py
Ollama doit tourner, avec qwen2.5:3b ; l'index d'embeddings doit exister (python scripts/build_index.py).
Rien n'est écrit dans runs/ : les chiffres du rapport viennent uniquement de eval.py.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

ECE = "#005157"
LEVELS = {
    0: "Niveau 0 · LLM seul",
    1: "Niveau 1 · RAG hybride",
    2: "Niveau 2 · Agent outillé",
    3: "Niveau 3 · Agent + reranking",
}
EXAMPLES = [
    "Quel est le montant du pass Sport pour la saison 2026-2027 ?",
    "Où se trouve le skatepark du Bourget ?",
    "Quelle distance y a-t-il entre la piscine du Colombier à Créteil et la piscine Sainte Catherine ?",
    "J'ai 16 ans et je touche l'AEEH. Ai-je droit au pass Sport, et où faire de l'escalade à Montreuil ?",
    "Réserve-moi le skatepark du Bourget dimanche à 15 h.",
    "À quelle heure ferme la piscine Sainte Catherine de Créteil ce soir ?",
]

st.set_page_config(page_title="Assistant sport Île-de-France", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {ECE}; }}
div[data-testid="stMetricValue"] {{ color: {ECE}; }}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du niveau…")
def load_level(n: int):
    module = importlib.import_module(f"src.level{n}")
    if n >= 1:  # index et modèles chargés une fois, hors mesure de latence
        from src.retrieval import get_retriever
        get_retriever()
    if n == 3:
        from src.retrieval import get_reranker
        get_reranker()
    return module


def ask(n: int, question: str, seed: int) -> dict:
    """Niveaux 0 et 1 : une question isolée. Niveaux 2 et 3 : la conversation continue (confirmation)."""
    module = load_level(n)
    if n < 2:
        return module.answer(question, seed)
    agents = st.session_state.setdefault("agents", {})
    if n not in agents:
        agents[n] = module.Agent()
    return agents[n].reply(question, seed)


def source_label(p: dict) -> str:
    return f"document {p['doc']}" if "doc" in p else f"équipement Data ES {p['equip']}"


def show_trace(out: dict) -> None:
    """Ce que le système a fait : chiffres, outils appelés, passages lus."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Latence", f"{out['latency_s']:.1f} s")
    c2.metric("Jetons lus", out["tokens_in"])
    c3.metric("Jetons écrits", out["tokens_out"])
    for call in out["tool_calls"]:
        tag = " (imposé par le code)" if call.get("forced") else ""
        done = " · exécutée" if call.get("executed") else ""
        st.markdown(f"**Outil** `{call['name']}`{tag}{done}")
        st.json(call["args"], expanded=False)
    if out["retrieved"]:
        with st.expander(f"{len(out['retrieved'])} passages consultés"):
            for i, p in enumerate(out["retrieved"], start=1):
                st.markdown(f"**[{i}]** {source_label(p)}")
                st.caption(p["text"][:700] + ("…" if len(p["text"]) > 700 else ""))


def tab_chat() -> None:
    with st.sidebar:
        n = st.radio("Niveau", list(LEVELS), format_func=LEVELS.get, index=2)
        seed = st.number_input("Graine", 1, 99, 1)
        if st.button("Nouvelle conversation", use_container_width=True):
            st.session_state.pop("history", None)
            st.session_state.pop("agents", None)
            st.rerun()
        st.caption("Aux niveaux 2 et 3, la conversation garde le fil : une réservation préparée "
                   "n'est exécutée qu'après un « oui » de votre part.")
        example = st.selectbox("Exemples", ["…"] + EXAMPLES)

    history = st.session_state.setdefault("history", [])
    for turn in history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "assistant":
                st.caption(LEVELS[turn["level"]])
            st.markdown(turn["text"])
            if "out" in turn:
                with st.expander("Ce que le système a fait"):
                    show_trace(turn["out"])

    question = st.chat_input("Votre question sur le sport en Île-de-France")
    if not question and example != "…" and st.session_state.get("last_example") != example:
        question = example
    st.session_state["last_example"] = example
    if question:
        history.append({"role": "user", "text": question})
        with st.spinner(f"{LEVELS[n]} réfléchit…"):
            out = ask(n, question, int(seed))
        history.append({"role": "assistant", "level": n, "text": out["answer"], "out": out})
        st.rerun()


def tab_compare() -> None:
    st.markdown("La même question posée aux quatre niveaux, avec la même graine : c'est la démonstration "
                "exigée par le sujet. Compter une à trois minutes au total sur CPU.")
    question = st.selectbox("Question", EXAMPLES, key="cmp_q")
    custom = st.text_input("…ou une autre question")
    question = custom or question
    if st.button("Comparer les 4 niveaux", type="primary"):
        cols = st.columns(4)
        for n, col in zip(LEVELS, cols):
            with col:
                st.subheader(LEVELS[n].split(" · ")[1])
                with st.spinner("…"):
                    module = load_level(n)
                    out = module.answer(question, 1)
                st.markdown(out["answer"])
                show_trace(out)


CACHE = ROOT / "demo" / "cache.json"


def tab_demo() -> None:
    """Rejoue les réponses précalculées par scripts/precompute_demo.py (latences réelles affichées)."""
    import json
    if not CACHE.exists():
        st.info("Pas encore de réponses précalculées : lancer python scripts/precompute_demo.py.")
        return
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    st.caption(f"Réponses précalculées le {cache.get('date', '?').replace('T', ' à ')}, graine {cache.get('seed', 1)}, "
               "rejouées telles quelles ; la latence affichée est celle mesurée au calcul.")
    questions = list(cache.get("questions", {}))
    bookings = list(cache.get("bookings", {}))
    choice = st.radio("Exemple", questions + [f"Réservation : {b}" for b in bookings], key="demo_q")
    if choice.startswith("Réservation : "):
        entry = cache["bookings"][choice.removeprefix("Réservation : ")]
        st.markdown("Les niveaux 0 et 1 n'ont pas d'outil de réservation. Aux niveaux 2 et 3, l'agent prépare "
                    "la réservation, et seul le code l'exécute après le « oui » de l'utilisateur.")
        cols = st.columns(2)
        for n, col in zip(("2", "3"), cols):
            with col:
                st.subheader(LEVELS[int(n)].split(" · ")[1])
                for turn in entry.get(n, []):
                    with st.chat_message("user"):
                        st.markdown(turn["user"])
                    with st.chat_message("assistant"):
                        st.markdown(turn["answer"])
                        show_trace(turn)
        return
    entry = cache["questions"][choice]
    cols = st.columns(4)
    for n, col in zip(LEVELS, cols):
        with col:
            st.subheader(LEVELS[n].split(" · ")[1])
            out = entry.get(str(n))
            if out is None:
                st.caption("Pas encore calculé.")
                continue
            st.markdown(out["answer"])
            show_trace(out)


def tab_results() -> None:
    import eval as evaluation
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        evaluation.cmd_report(None)
    report = buf.getvalue()
    st.caption("Tableaux recalculés à l'instant par eval.py à partir de runs/ (aucun chiffre saisi à la main).")

    # Premier tableau -> graphique de l'exactitude par niveau.
    lines = [l for l in report.split("## Cas par cas")[0].splitlines() if l.startswith("| ")]
    head = [h.strip() for h in lines[0].strip("|").split("|")]
    data = [[c.strip() for c in l.strip("|").split("|")] for l in lines[1:]]
    df = pd.DataFrame(data, columns=head)
    pct = lambda s: float(re.sub(r"[^\d.]", "", s) or 0)  # noqa: E731
    chart = pd.DataFrame({
        "Exact (notation automatique)": df["Exact (40 cas)"].map(pct).values,
        "Exact après relecture": df["Exact après relecture"].map(pct).values,
    }, index=[f"N{l}" for l in df["Niveau"]])
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Réponses exactes, en %**")
        st.bar_chart(chart, color=[ECE, "#7FB3B6"], stack=False, height=280)
    with c2:
        st.markdown("**Par type de cas, en %**")
        types = {"doc": "Documents", "multi": "Multi-étapes", "sans réponse": "Sans réponse", "ambigus": "Ambigus"}
        by_type = pd.DataFrame({v: df[k].map(pct).values for k, v in types.items()},
                               index=[f"N{l}" for l in df["Niveau"]])
        st.line_chart(by_type, height=280)
    st.markdown(report)


st.title("Assistant sport Île-de-France")
st.caption("IA générative · parcours Texte · Chloé Lestic et Édouard Menut · ECE Paris")
demo, chat, compare, results = st.tabs(["Démonstration", "Discuter", "Comparer en direct", "Résultats"])
with demo:
    tab_demo()
with chat:
    tab_chat()
with compare:
    tab_compare()
with results:
    tab_results()
