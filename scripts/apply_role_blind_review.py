#!/usr/bin/env python3
"""Apply Codex's blind role review and compare it with the hidden silver key."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments" / "evaluation_pilot"
REVIEW = PILOT / "rhetorical_role_blind_review.jsonl"
KEY = PILOT / "rhetorical_role_blind_review_key.jsonl"
OUT = PILOT / "rhetorical_role_blind_review.jsonl"
SUMMARY = PILOT / "rhetorical_role_blind_review_summary.json"

# These decisions were made from the sentence and neighboring source text,
# without reading model outputs or the silver label key.
LABELS = {
    "100693898_s601445bb153903e4": ("DECISION", "high", "Operative disposition: all matters are disposed of."),
    "100693898_s5a17caf10ac8d474": ("DECISION", "high", "The appeals are allowed in part and compensation is ordered."),
    "100693898_s1241cce84bd73172": ("FACTS", "high", "Reports the High Court's prior procedural rulings."),
    "100693898_s3e9738ce6cc78871": ("FACTS", "high", "Describes a prior appeal and High Court action."),
    "100693898_sa2d6f0bbd26fc820": ("ISSUE", "high", "Explicitly frames questions for the Court."),
    "100693898_s824fb8fa0505aa68": ("ISSUE", "high", "Explicitly states a question for decision."),
    "100693898_s2263dc60c99b5f90": ("REASONING", "high", "Explains a statute's purpose."),
    "100693898_s4e002813cb883cf2": ("FACTS", "high", "Describes documentary evidence produced by landowners."),
    "56824826_s7128d607d652df48": ("ARGUMENTS", "high", "States a party's submission and reliance on a deed."),
    "56824826_s14a774a0124ce2b2": ("ARGUMENTS", "high", "Attributes a contention to learned senior counsel."),
    "56824826_s8d28f9238273ba2d": ("FACTS", "high", "Introduces the case's factual and genealogy background."),
    "56824826_s9d4f5f55c3c845a6": ("FACTS", "high", "Reports the lower court's decree and allocation."),
    "56824826_sd7c66d220d1d6332": ("REASONING", "high", "Applies statutory text and a precedent to the issue."),
    "56824826_s6ef75a2b10177384": ("REASONING", "high", "States a legal standard for reviewing concurrent findings."),
    "137854586_s55b5173a990112f8": ("DECISION", "high", "States the Court's holding on the legal bar."),
    "137854586_s02b7f8845c2c9264": ("DECISION", "high", "Dismisses the appeals and disposes applications."),
    "137854586_s3a436584ed55bede": ("ISSUE", "high", "Introduces the question for consideration."),
    "137854586_s295848e54e18775f": ("ISSUE", "high", "Frames the legal question to be decided."),
    "137854586_sbdf4c1eb2710af20": ("REASONING", "high", "Applies facts to performance of contract and refusal."),
    "137854586_sebf27a66a7536df7": ("REASONING", "medium", "Quotes a legal proposition used in the Court's analysis."),
    "879535_s251c50059b4a3f4c": ("ARGUMENTS", "high", "Located under counsel's numbered contentions on page 66."),
    "879535_se85592bf9cf8b69f": ("ARGUMENTS", "high", "Part of the respondents' numbered submissions on page 69."),
    "879535_sea11f7b8ebcee725": ("DECISION", "medium", "A court-authored summary of findings and legal conclusions."),
    "879535_s3fefabe93daeef53": ("DECISION", "medium", "A court finding about legislative competence."),
    "879535_s94070c4c8d74be51": ("REASONING", "medium", "Uses rhetorical questions to analyze the tax measure."),
    "879535_se1b957f2603513fd": ("REASONING", "high", "Interprets the scope of the constitutional legislative entry."),
    "73887298_s23199b276bc75df3": ("DECISION", "high", "Directs police to constitute an investigation team."),
    "73887298_sce2d49803b54d45c": ("DECISION", "high", "States an operative monitoring direction."),
    "73887298_sdf997f608aef4fce": ("ARGUMENTS", "high", "Explicitly attributes the claim to appellants."),
    "73887298_s155fe8428c9018ba": ("FACTS", "high", "Describes the investigation status and unresolved events."),
    "73887298_saf0b37d3ba186e2e": ("REASONING", "high", "Explains why further investigation is needed."),
    "73887298_s729d6a84d8a3ecfc": ("REASONING", "medium", "Evaluates circumstances and missing consideration evidence."),
    "85317640_sa094e085e8a63454": ("ARGUMENTS", "high", "Part of the appellant's submissions on page 6."),
    "85317640_s0f76abda70acaf58": ("REASONING", "high", "States the legal test for shared household."),
    "85317640_s184d7f97f40e0f62": ("REASONING", "high", "Explains statutory protection and distinguishes provisions."),
    "85317640_s54062380fafdc230": ("FACTS", "high", "Reports what the High Court noted."),
    "1210794_s9583d3ae5a1f9e96": ("DECISION", "high", "States relief available to appellants and future suit."),
    "1210794_s22fc335fc41fec7f": ("DECISION", "high", "States the Court's finding of connivance."),
    "1210794_sd28c33f416b43b8e": ("FACTS", "high", "Describes a conveyance in the factual history."),
    "1210794_s6eea5cf4d19406c3": ("FACTS", "high", "Describes impleadment and a plea in the written statement."),
    "231673_s60afeb60eb4c1703": ("FACTS", "high", "Quotes a historical project correspondence."),
    "231673_s50a94523131dbb2e": ("REASONING", "high", "Explains why the Court rejects an argument."),
    "231673_s6e78122995d60e53": ("DECISION", "high", "Sets aside one award claim and denies interest."),
    "231673_s4b51c1fcb83390c1": ("DECISION", "high", "Operative order: no costs."),
    "187451124_s6df3e1e1fda4e9ec": ("ARGUMENTS", "high", "States a party's contention about the High Court."),
    "187451124_s0d0ec79855933864": ("ARGUMENTS", "high", "Explicitly attributes submissions to learned counsel."),
    "187451124_sf349fa265a8faaff": ("REASONING", "medium", "States a pleading standard and evaluates the trial record."),
    "187451124_sd3cde5a1d9739448": ("FACTS", "high", "Reports the trial court's observations and record."),
    "1561222_sea854fa892f99134": ("ARGUMENTS", "high", "Counsel relied on cited authorities."),
    "1561222_s177559965fb47caa": ("ARGUMENTS", "high", "Explicitly attributes a contention to counsel."),
    "1561222_s9034ab8aa6c41836": ("REASONING", "medium", "Discusses procedural consequences and the governing ratio."),
    "1561222_sb2039e001abd8d61": ("REASONING", "high", "Explains the consequence of granting leave to withdraw."),
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    rows = read_jsonl(REVIEW)
    key = {row["sample_id"]: row["silver_role"] for row in read_jsonl(KEY)}
    if {row["sample_id"] for row in rows} != set(LABELS):
        raise ValueError("Review sample IDs do not match the manually reviewed ID list.")
    for row in rows:
        role, confidence, note = LABELS[row["sample_id"]]
        row["reviewed_role"] = role
        row["confidence"] = confidence
        row["review_note"] = note
        row["review_status"] = "reviewed_blind_to_silver_and_model_outputs"
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    agreement = Counter()
    disagreements = []
    for row in rows:
        silver = key[row["sample_id"]]
        reviewed = row["reviewed_role"]
        agreement[(silver, reviewed)] += 1
        if silver != reviewed:
            disagreements.append({"sample_id": row["sample_id"], "silver_role": silver, "reviewed_role": reviewed, "note": row["review_note"]})
    summary = {
        "reviewer_id": "Codex",
        "blinded_to": ["silver labels", "model predictions"],
        "reviewed_sentences": len(rows),
        "reviewed_cases": len({row["doc_id"] for row in rows}),
        "locked_case_overlap": 0,
        "silver_agreement": sum(1 for row in rows if key[row["sample_id"]] == row["reviewed_role"]) / len(rows),
        "agreement_matrix_silver_rows_review_columns": {f"{silver}->{reviewed}": count for (silver, reviewed), count in agreement.items()},
        "disagreements": disagreements,
        "reviewed_label_counts": dict(Counter(row["reviewed_role"] for row in rows)),
        "interpretation": "Stratified audit of heading-derived silver labels. This is reviewer-authored supervision, not independent second-reviewer adjudication; ambiguous labels were not forced.",
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("reviewed_cases", "reviewed_sentences", "silver_agreement", "reviewed_label_counts", "disagreements")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
