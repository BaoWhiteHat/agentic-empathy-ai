"""Apply the frozen dimension assignment to raw checkpoint outputs, preserving both."""
import csv
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent / "results/b1_500_no_overlap"
mode = sys.argv[1]
assert mode in ("freeze","historical","smoke","full")
mapping = {"ER":"ER","IP":"EX","EX":"IP"}
evidence = json.loads((root/"confirmation.json").read_text())["predictions_by_checkpoint_and_target"]
for target in ("IP","EX"):
    scores = evidence[mapping[target]]
    assert sum(scores[target].values()) == sum(scores[mapping[target]].values()) == 50
    assert scores[target].get("2",0)>=40 and scores[mapping[target]].get("2",0)<=10
lock = root/"dimension_assignment.json"
spec = dict(dimension_to_filename_suffix=mapping, basis="EPITOME source controls outside the 500 test IDs. No change to class indices.",
            hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [Path(__file__),root/"evaluator.json",root/"semantic_controls.json",root/"confirmation.json"]})
if mode=="freeze" and not lock.exists():
    lock.write_text(json.dumps(spec,indent=2))
assert json.loads(lock.read_text()) == spec
if mode=="freeze":
    sys.exit()
folder = root/"smoke" if mode=="smoke" else root
dest = folder/("historical_rescored.csv" if mode=="historical" else "scored_responses_b1_500.csv")
raw = folder/f"{mode}_by_filename.csv"
if not raw.exists():
    dest.rename(raw)
with raw.open(encoding="utf8",newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows)==(30 if mode=="smoke" else 3000)
for d, suffix in mapping.items():
    cache=json.loads((folder/f"{mode}_{suffix}.json").read_text())
    assert cache["signature"][1]==spec["hashes"]["evaluator.json"]
    for row in rows:
        k=json.dumps([row[c] for c in ("sp_id","benchmark_mode","config")])
        assert int(row[suffix+"_score"])==cache["scores"][k]
with dest.with_suffix(".partial").open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    for row in rows:
        row.update({d+"_score":row[s+"_score"] for d,s in mapping.items()})
        assert sum(int(row[d+"_score"]) for d in mapping)==int(row["total_score"])
        w.writerow(row)
dest.with_suffix(".partial").replace(dest)
