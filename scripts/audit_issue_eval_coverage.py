#!/usr/bin/env python3
"""Check whether fresh candidates have party-input and issue-label source records."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
CANDIDATES = ROOT / "experiments/curated_readiness_candidates.jsonl"
SOURCE = WORKSPACE / "supreme_court_judgments-20261128T034915Z-1-003/supreme_court_judgments/dataset_land_dispute/land 2 (1).jsonl"
OUTPUT = ROOT / "experiments/evaluation_pilot/issue_input_coverage.json"


def main():
    candidate_rows = [json.loads(line) for line in CANDIDATES.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    wanted = {str(row["doc_id"]) for row in candidate_rows}
    source_rows = {}
    with SOURCE.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row.get("doc_id") or "")
            if doc_id in wanted:
                source_rows[doc_id] = row

    cases = []
    for candidate in candidate_rows:
        doc_id = str(candidate["doc_id"])
        row = source_rows.get(doc_id)
        petitioner = str((row or {}).get("petitioners_arguments") or "").strip()
        respondent = str((row or {}).get("respondents_arguments") or "").strip()
        issues = (row or {}).get("issues")
        cases.append({
            "doc_id": doc_id,
            "source_record_present": row is not None,
            "party_argument_input_available": max(len(petitioner), len(respondent)) >= 80,
            "both_party_arguments_available": len(petitioner) >= 80 and len(respondent) >= 80,
            "issue_targets_present": isinstance(issues, list) and bool(issues),
            "split_metadata": (row or {}).get("split") or (row or {}).get("partition"),
            "source_status": (row or {}).get("status"),
        })

    counts = {
        "candidate_cases": len(cases),
        "source_record_present": sum(item["source_record_present"] for item in cases),
        "party_argument_input_available": sum(item["party_argument_input_available"] for item in cases),
        "both_party_arguments_available": sum(item["both_party_arguments_available"] for item in cases),
        "issue_targets_present": sum(item["issue_targets_present"] for item in cases),
    }
    payload = {
        "candidate_file": str(CANDIDATES.relative_to(ROOT)),
        "source_file": str(SOURCE),
        "counts": counts,
        "case_coverage": cases,
        "interpretation": "Coverage only; any issue annotations found here remain unverified silver labels until source review.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "output": str(OUTPUT.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
