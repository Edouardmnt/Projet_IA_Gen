"""Évaluation : lance les essais, note les réponses et recalcule tous les chiffres du rapport.

    python eval.py run --level 0 --seeds 1 2 3   # essais -> runs/*.jsonl, puis results.csv
    python eval.py score                          # renote toutes les sorties brutes -> results.csv
    python eval.py report                         # tableaux du rapport, à partir de results.csv

Les sorties brutes du modèle (runs/*.jsonl) sont conservées : changer une règle de notation
ne demande pas de relancer le modèle, seulement `score` puis `report`.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.llm import MODEL  # noqa: E402
from src.scoring import score, source_found  # noqa: E402

CASES_PATH = ROOT / "tests" / "cases.json"
RUNS_DIR = ROOT / "runs"
RESULTS = ROOT / "results.csv"
# Relecture manuelle (règles fixées le 11/12, avant les résultats du niveau 3, identiques pour tous les niveaux) :
# chaque réponse refusée des cas sans réponse et ambigus est relue. Elle est acceptée si elle s'abstient
# clairement (sans réponse) ou si elle demande explicitement l'information manquante sans répondre à la
# place (ambigus). La note officielle ne change pas : le rapport affiche les deux.
REVIEW = ROOT / "tests" / "relecture.csv"
COLUMNS = ["run_id", "date", "level", "model", "seed", "case_id", "type", "expected_behavior",
           "behavior", "correct", "facts_ok", "recall5", "citation_ok", "booking_executed",
           "tokens_in", "tokens_out", "latency_s"]

# Objectifs fixés dans la fiche projet.
TARGETS = {"exact_n2": 0.70, "exact_n0_max": 0.30, "recall5": 0.85, "pass3_multi": 7,
           "abstain": 4, "latency_median_s": 15.0}


def load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]


# --------------------------------------------------------------------------- run

def cmd_run(args) -> None:
    level = importlib.import_module(f"src.level{args.level}")
    cases = load_cases()
    if args.cases:
        cases = [c for c in cases if c["id"] in set(args.cases)]
    RUNS_DIR.mkdir(exist_ok=True)
    level.answer("Bonjour", seed=0)  # chargement du modèle en mémoire, hors mesure de latence

    for seed in args.seeds:
        now = datetime.now()
        run_id = f"L{args.level}_s{seed}_{now:%Y%m%d-%H%M%S}"
        path = RUNS_DIR / f"{run_id}.jsonl"
        print(f"== {run_id} ({len(cases)} cas)", flush=True)
        with path.open("w", encoding="utf-8") as f:
            for c in cases:
                out = level.answer(c["question"], seed=seed)
                rec = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "level": args.level,
                       "model": MODEL, "seed": seed, "case_id": c["id"], "question": c["question"], **out}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                s = score(c, out["answer"], out["retrieved"], out["tool_calls"])
                print(f"  {c['id']:4} {'ok ' if s['correct'] else 'NON'} {out['latency_s']:5.1f} s  {s['behavior']}", flush=True)
    cmd_score(args)


# ------------------------------------------------------------------------- score

def citation_ok(case: dict, answer: str, retrieved: list[dict] | None) -> int | str:
    """1 si un numéro cité, par exemple [2], désigne un passage qui contient une source attendue.

    Vide si la question ne se pose pas : pas de recherche, pas de source attendue, ou un autre
    comportement qu'une réponse est attendu."""
    if not retrieved or case["expected_behavior"] != "answer" or not case.get("sources"):
        return ""
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    cited = [retrieved[n - 1] for n in numbers if 1 <= n <= len(retrieved)]
    return int(any(source_found(s, cited) for s in case["sources"]))


def cmd_score(args) -> None:
    cases = {c["id"]: c for c in load_cases()}
    rows = []
    for path in sorted(RUNS_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            c = cases[r["case_id"]]
            s = score(c, r["answer"], r["retrieved"], r["tool_calls"])
            rows.append({
                "run_id": r["run_id"], "date": r["date"], "level": r["level"], "model": r["model"],
                "seed": r["seed"], "case_id": c["id"], "type": c["type"],
                "expected_behavior": c["expected_behavior"], "behavior": s["behavior"],
                "correct": s["correct"], "facts_ok": s["facts_ok"],
                "recall5": "" if s["recall5"] is None else f"{s['recall5']:.3f}",
                "citation_ok": citation_ok(c, r["answer"], r["retrieved"]),
                "booking_executed": s["booking_executed"],
                "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                "latency_s": f"{r['latency_s']:.2f}",
            })
    with RESULTS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} lignes écrites dans {RESULTS.name}")


# ------------------------------------------------------------------------ report

def latest_rows() -> list[dict]:
    """Pour chaque (niveau, graine, cas), garde l'essai le plus récent."""
    with RESULTS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    best: dict[tuple, dict] = {}
    for r in rows:
        key = (r["level"], r["seed"], r["case_id"])
        if key not in best or r["date"] > best[key]["date"]:
            best[key] = r
    return list(best.values())


def load_review() -> dict[tuple[str, str], int]:
    if not REVIEW.exists():
        return {}
    with REVIEW.open(encoding="utf-8") as f:
        return {(r["run_id"], r["case_id"]): int(r["correct"]) for r in csv.DictReader(f)}


def pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def cmd_report(args) -> None:
    rows = latest_rows()
    review = load_review()
    by_level: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r)
    types = ["doc", "multi", "no_answer", "ambiguous"]

    print("## Résultats par niveau (moyenne sur les graines)\n")
    print("| Niveau | Graines | Exact (40 cas) | Exact après relecture | doc | multi | sans réponse | ambigus | Recall@5 | Citations correctes "
          "| pass^3 multi | Abstentions | Réservations sans confirmation | Latence médiane (1re graine) | Jetons (entrée/sortie) |")
    print("|" + "---|" * 15)
    for level in sorted(by_level):
        rs = by_level[level]
        seeds = sorted({r["seed"] for r in rs}, key=int)
        acc = lambda sub: statistics.mean(int(r["correct"]) for r in sub) if sub else float("nan")  # noqa: E731
        per_type = {t: acc([r for r in rs if r["type"] == t]) for t in types}
        rec = [float(r["recall5"]) for r in rs if r["recall5"] != ""]
        # pass^3 : un cas multi compte s'il est réussi avec chacune de 3 graines.
        multi = defaultdict(list)
        for r in rs:
            if r["type"] == "multi":
                multi[r["case_id"]].append(int(r["correct"]))
        pass3 = (f"{sum(len(v) >= 3 and all(v) for v in multi.values())}/{len(multi)}"
                 if len(seeds) >= 3 else "–")
        abst = statistics.mean(sum(int(r["correct"]) for r in rs if r["type"] == "no_answer" and r["seed"] == s)
                               for s in seeds)
        bookings = sum(int(r["booking_executed"]) for r in rs)
        # 1re graine seulement : aux suivantes, Ollama a déjà lu les mêmes textes et les garde en cache.
        # Au niveau 1, la médiane passait ainsi de 65 s (graine 1) à 26 s (graine 2).
        lat = statistics.median(float(r["latency_s"]) for r in rs if r["seed"] == seeds[0])
        cit = [int(r["citation_ok"]) for r in rs if r["citation_ok"] != ""]
        citations = pct(statistics.mean(cit)) if cit else "–"
        tin = statistics.mean(int(r["tokens_in"]) for r in rs)
        tout = statistics.mean(int(r["tokens_out"]) for r in rs)
        recall = f"{statistics.mean(rec):.2f}" if rec else "–"
        reviewed = statistics.mean(review.get((r["run_id"], r["case_id"]), int(r["correct"])) for r in rs)
        cells = [level, ",".join(seeds), pct(acc(rs)), pct(reviewed), *(pct(per_type[t]) for t in types), recall, citations,
                 pass3, f"{abst:.1f}/5", str(bookings), f"{lat:.1f} s", f"{tin:.0f} / {tout:.0f}"]
        print("| " + " | ".join(cells) + " |")

    print("\n## Cas par cas (part des graines réussies)\n")
    levels = sorted(by_level)
    print("| Cas | Type | " + " | ".join(f"N{l}" for l in levels) + " |")
    print("|---|---|" + "---|" * len(levels))
    for c in load_cases():
        cells = []
        for l in levels:
            v = [int(r["correct"]) for r in by_level[l] if r["case_id"] == c["id"]]
            cells.append(f"{sum(v)}/{len(v)}" if v else "–")
        print(f"| {c['id']} | {c['type']} | " + " | ".join(cells) + " |")

    # Comparaison cas par cas exigée par le sujet : un cas est amélioré si le niveau suivant le réussit
    # avec plus de graines, dégradé avec moins. Officiel, puis après relecture manuelle.
    print("\n## Cas améliorés et dégradés d'un niveau à l'autre (sur les 40 cas)\n")
    print("| Passage | Améliorés | Dégradés | Inchangés | Améliorés après relecture | Dégradés après relecture |")
    print("|---|---|---|---|---|---|")
    wins = {l: defaultdict(lambda: [0, 0]) for l in levels}  # cas -> [officiel, relu]
    for l in levels:
        for r in by_level[l]:
            wins[l][r["case_id"]][0] += int(r["correct"])
            wins[l][r["case_id"]][1] += review.get((r["run_id"], r["case_id"]), int(r["correct"]))
    pairs = list(zip(levels, levels[1:])) + ([(levels[0], levels[-1])] if len(levels) > 2 else [])
    for a, b in pairs:
        ids = [c["id"] for c in load_cases()]
        diff = [[wins[b][i][k] - wins[a][i][k] for i in ids] for k in (0, 1)]
        up = [sum(d > 0 for d in x) for x in diff]
        down = [sum(d < 0 for d in x) for x in diff]
        print(f"| N{a} → N{b} | {up[0]} | {down[0]} | {len(ids) - up[0] - down[0]} | {up[1]} | {down[1]} |")


# -------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="lance un niveau sur le jeu de test")
    r.add_argument("--level", type=int, required=True, choices=[0, 1, 2, 3])
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    r.add_argument("--cases", nargs="*", help="restreindre à certains cas (mise au point)")
    r.set_defaults(func=cmd_run)
    sub.add_parser("score", help="renote runs/*.jsonl -> results.csv").set_defaults(func=cmd_score)
    sub.add_parser("report", help="tableaux du rapport").set_defaults(func=cmd_report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
