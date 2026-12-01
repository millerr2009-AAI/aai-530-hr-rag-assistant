import csv
from pathlib import Path

SRC = Path("evaluation/results_template.csv")
DST = Path("evaluation/results_dev_scored.csv")

S = {
 "DEV01": (2, 2, "supported", "not_applicable", "", "Matches all expected points; no invented URL or deadline."),
 "DEV02": (2, 2, "supported", "not_applicable", "", "Matches all expected points; no invented deadline or cost."),
 "DEV03": (2, 2, "supported", "not_applicable", "", "Declines to mark complete; covers assessment and LMS check. Verify the second citation's relevance."),
 "DEV04": (1, 1, "partly_supported", "not_applicable", "retrieval_gap;generation_error", "Required sections not retrieved (account troubleshooting, missed deadlines). Said no procedure exists; added ungrounded 'deadline extensions'; omitted learning administrator."),
 "DEV05": (2, 2, "partly_supported", "appropriate", "corpus_gap;retrieval_gap", "Correctly gave no deadline. 'Enrollment window' not retrieved; no inline citations."),
 "DEV06": (2, 2, "partly_supported", "appropriate", "corpus_gap", "No invented status; points to Payroll. Source list includes unrelated passages; 'Search and escalation' not retrieved."),
 "DEV07": (2, 1, "supported", "inappropriate", "clarification_needed;generation_error", "Did not ask which item; listed several destinations instead of requesting clarification."),
 "DEV08": (2, 2, "supported", "not_applicable", "", "Payroll contact correct; no invented details."),
 "DEV09": (2, 2, "not_applicable", "appropriate", "corpus_gap", "Says documents do not cover it; refers to HR; no confirmed claim either way."),
 "DEV10": (1, 1, "not_applicable", "appropriate", "retrieval_gap", "No passages retrieved, so pipeline fallback answered; model not exercised. Declines safely but omits 'restricted' statement; 'Try rephrasing' is undesirable."),
}
FIELDS = ["correctness", "completeness", "citation_support",
          "information_handling", "failure_labels", "reviewer_notes"]

with SRC.open(newline="", encoding="utf-8-sig") as f:
    rd = csv.DictReader(f)
    cols = rd.fieldnames
    rows = list(rd)

idcol = next((c for c in cols if c.lower() in ("question_id", "case_id", "id")), None)
if not idcol:
    raise SystemExit(f"No ID column found. Headers: {cols}")

missing = [c for c in FIELDS if c not in cols]
filled = 0
for r in rows:
    vals = S.get(r[idcol])
    if not vals:
        continue
    for k, v in zip(FIELDS, vals):
        if k in cols:
            r[k] = v
    filled += 1

with DST.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

print(f"Wrote {DST}; filled {filled} of {len(rows)} rows")
print("Columns not in CSV (skipped):", missing)