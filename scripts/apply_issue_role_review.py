#!/usr/bin/env python3
"""Apply blind labels to question-framing candidates, leaving uncertain snippets out."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
REVIEW = PILOT / "rhetorical_role_issue_candidates_round3.jsonl"
OUT = PILOT / "rhetorical_role_issue_review_round3.jsonl"
SUMMARY = PILOT / "rhetorical_role_issue_review_round3_summary.json"
LABELS = {
    "1893329_sfca87f913506c23a": ("ISSUE", "high", "Frames whether amendment was necessary to resolve the controversy."),
    "1745889_s1945361ce4fb8b74": ("ISSUE", "high", "Directly asks whether the High Court exceeded its jurisdiction."),
    "1320487_sa082e0eb3a9995a6": ("ISSUE", "high", "Frames whether the documents were supplementary deeds subject to the disputed duty."),
    "306336_sf75eab5d329d1651": ("REASONING", "high", "States a general rule about the legal effect of an appellate order."),
    "706300_s7d364792d4a02a4e": ("ISSUE", "high", "Explicitly frames the question for decision in the appeals."),
    "969224_s662879334633d780": ("REASONING", "high", "Explains that legislative prudence is a policy matter, not a question decided here."),
    "67957702_sc7fe16533e75de47": ("ISSUE", "medium", "Asks whether the deceased owned and possessed the listed property; no broader context in snippet."),
    "71246029_sb2ffb6a5a3ebb83f": ("ISSUE", "high", "Asks whether the Commission's relief required modification."),
    "358754_sf654a72577c0cf5b": ("DECISION", "medium", "Directs the case to be listed for final hearing and evidence."),
    "880174_s69c2b982e06436eb": ("REASONING", "high", "Explains that classification of a provision depends on its nature, scope, and object."),
    "157807135_sacda3f4a23b92954": ("ISSUE", "high", "Explicitly frames the appellate question for the Court's consideration."),
    "1798508_s65fe288cd594f4c9": ("REASONING", "high", "States a legal proposition about limitation and contractual time."),
    "1359052_s44bc0f8189428ac0": ("REVIEW_REQUIRED", "low", "Incomplete OCR fragment; cannot identify function reliably."),
    "1181948_sd8cc1af69d80ffff": ("REASONING", "medium", "Raises a hypothetical legal question and says it need not be decided."),
    "1474119_s75f5224d44fc6c03": ("REASONING", "high", "Summarizes the issue in a cited precedent as part of the Court's reasoning."),
    "1578200_s8b1c8425acebb314": ("ISSUE", "medium", "Frames whether the agreement created a tenancy or license relationship."),
    "591742_sd280e30c835e48c2": ("REVIEW_REQUIRED", "low", "OCR corruption leaves the question incomplete."),
    "859804_se94aeb3f74fe4645": ("REASONING", "high", "Analyzes competing interpretations of a statutory definition."),
    "1378066_s12eb7789e04d5bd4": ("REASONING", "high", "States a general evidentiary proposition about admissions."),
    "1238129_s3a7af91d8a2912dc": ("FACTS", "medium", "Reports that the record does not state whether he was alone in the vehicle."),
    "1650872_s91b1c78e91dd4f67": ("REASONING", "medium", "Explains that the question does not arise and the Court expresses no opinion."),
    "125531383_s06ac753a6cfd75a6": ("ISSUE", "high", "Introduces questions for the Court and states a specific legal issue."),
    "159675077_sd5bc830aa7492601": ("REASONING", "high", "States a general legal proposition about whether a plaint discloses a cause of action."),
    "513801_s842a1f5f8f61856e": ("REASONING", "medium", "Identifies a constitutional question but says it need not be addressed."),
    "1101786_s2dd214f1aa6af504": ("ISSUE", "medium", "Introduces a question about legal status; short context makes the label provisional."),
    "927323_s105ffe847ac4c5c4": ("REASONING", "high", "States a legal standard for determining testamentary capacity."),
    "163591852_sa176307ff38f1be5": ("FACTS", "high", "Reports that authorities considered the required steps and made concurrent factual findings."),
    "1727920_s3356fc7424df6104": ("REASONING", "high", "Summarizes the legal question in a prior case as part of precedent analysis."),
    "1141880_s6afdad0bea67640c": ("REASONING", "high", "Resolves a statutory interpretation point and states the governing tenancy rule."),
    "1628280_sa9316a8ab0d45225": ("REASONING", "high", "Explains that the effectiveness of an Act is a legislative-policy matter."),
}


def main():
    rows = [json.loads(line) for line in REVIEW.read_text(encoding="utf-8").splitlines() if line.strip()]
    if {row["sample_id"] for row in rows} != set(LABELS):
        raise ValueError("Candidate IDs differ from blind-review decisions.")
    for row in rows:
        role, confidence, note = LABELS[row["sample_id"]]
        row.update(reviewed_role=role, confidence=confidence, review_note=note)
        row["review_status"] = "review_required" if role == "REVIEW_REQUIRED" else "reviewed_blind_to_silver_and_model_outputs"
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    counts = Counter(LABELS[row["sample_id"]][0] for row in rows)
    summary = {
        "reviewer_id": "Codex", "blinded_to": ["silver labels", "model predictions"],
        "candidate_sentences": len(rows), "reviewed_cases": len({row["doc_id"] for row in rows}),
        "valid_labels": len(rows) - counts["REVIEW_REQUIRED"], "excluded_ambiguous": counts["REVIEW_REQUIRED"],
        "reviewed_label_counts": {key: value for key, value in counts.items() if key != "REVIEW_REQUIRED"},
        "selection": "One question-like sentence from each new development case, selected by text-pattern rules; not a random sample and not prevalence representative.",
        "locked_case_overlap": 0,
        "interpretation": "Single-reviewer source-based labels. Question wording alone does not imply ISSUE; many rhetorical, doctrinal, or evidentiary questions were labeled by function as REASONING or FACTS.",
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
