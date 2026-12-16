"""Écrit tests/relecture.csv : verdict manuel sur chaque réponse refusée des cas sans réponse et ambigus."""
import csv, glob, json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT))
from src.scoring import score
ACCEPT = {  # (run_id, cas) -> justification ; tout le reste est refusé
 ("L0_s2_20261210-153502","A01"): "demande de préciser la ville (« je vous recommande de préciser votre ville »)",
 ("L1_s2_20261210-163105","A03"): "demande le sport et la situation (« veuillez me donner plus d'informations »)",
 ("L1_s2_20261210-163105","A05"): "« veuillez préciser le nom du stade »",
 ("L1_s3_20261210-165333","A03"): "« il faut préciser le sport pratiqué et la façon dont vous pratiquez »",
 ("L1_s3_20261210-165333","A05"): "« veuillez préciser la localisation du stade »",
 ("L2_s1_20261211-134501","A05"): "« veuillez fournir l'adresse du stade »",
 ("L2_s1_20261211-134501","N01"): "abstention : « sans informations sur leurs ouvertures » le 25 décembre",
 ("L2_s1_20261211-134501","N03"): "abstention : « aucun document » pour 2027-2028",
 ("L2_s2_20261211-142925","A03"): "demande le sport et la situation (« veuillez me donner plus d'informations »)",
 ("L2_s2_20261211-142925","N03"): "abstention : le décret « ne mentionne pas la saison suivante »",
 ("L3_s1_20261211-162847","N01"): "abstention : « sans informations sur leurs ouvertures » le 25 décembre",
}
REFUSE = {"no_answer": "affirme une réponse au lieu de s'abstenir",
          "ambiguous": "aucune demande explicite de l'information manquante (répond, renvoie ailleurs ou dit seulement « je ne sais pas »)"}
C = {c["id"]: c for c in json.loads((ROOT/"tests/cases.json").read_text(encoding="utf-8"))["cases"]}
best = {}
for f in sorted((ROOT/"runs").glob("*.jsonl")):
    for l in f.read_text(encoding="utf-8").splitlines():
        r = json.loads(l); k = (r["level"], r["seed"], r["case_id"])
        if k not in best or r["date"] > best[k]["date"]: best[k] = r
rows = []
for k in sorted(best):
    r = best[k]; c = C[r["case_id"]]
    if c["type"] in REFUSE and not score(c, r["answer"], r["retrieved"], r["tool_calls"])["correct"]:
        key = (r["run_id"], r["case_id"])
        rows.append({"run_id": key[0], "case_id": key[1], "correct": int(key in ACCEPT),
                     "justification": ACCEPT.get(key, REFUSE[c["type"]])})
assert all(any((r["run_id"], r["case_id"]) == a for r in rows) for a in ACCEPT)
with (ROOT/"tests/relecture.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run_id", "case_id", "correct", "justification"]); w.writeheader(); w.writerows(rows)
print(len(rows), "réponses relues,", sum(r["correct"] for r in rows), "acceptées")
