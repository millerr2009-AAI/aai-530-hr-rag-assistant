import csv, json, glob
from pathlib import Path

SCORED = Path("evaluation/results_dev_scored.csv")
OUT = Path("evaluation/results_dev_merged.csv")
RUN = sorted(glob.glob("evaluation/runs/gemini-3.8-flash-baseline_*.json"))[-1]

with open(RUN, encoding="utf-8") as f:
    recs = {r["question_id"]: r for r in json.load(f)["records"]}

with SCORED.open(newline="", encoding="utf-8-sig") as f:
    rd = csv.DictReader(f)
    cols = rd.fieldnames
    rows = list(rd)

def enc(v):
    return json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v

COPY = ["run_status", "answer_text", "evidence_coverage", "insufficient_info",
        "pipeline_ok", "retrieval_s", "generation_s", "total_s", "error"]

merged = 0
for row in rows:
    r = recs.get(row["question_id"])
    if not r:
        print("No run record for", row["question_id"])
        continue
    for k in COPY:
        if k in cols:
            v = r.get(k)
            row[k] = "" if v is None else v
    row["retrieved_evidence"] = enc(r.get("retrieved_passages"))
    row["reported_sources"] = enc(r.get("reported_sources"))
    merged += 1

with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

print(f"Run file: {RUN}")
print(f"Wrote {OUT}; merged {merged} of {len(rows)} rows")