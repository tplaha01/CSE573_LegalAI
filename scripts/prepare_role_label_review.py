#!/usr/bin/env python3
"""Prepare blind, case-grouped audit samples for rhetorical-role silver labels."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sentences.jsonl"
LOCKED = ROOT / "experiments" / "evaluation_pilot" / "locked_test_queries.jsonl"
OUT = ROOT / "experiments" / "evaluation_pilot" / "rhetorical_role_blind_review.jsonl"
KEY = ROOT / "experiments" / "evaluation_pilot" / "rhetorical_role_blind_review_key.jsonl"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")
SEED = 20261130
CASES_TO_REVIEW = 10
SAMPLES_PER_ROLE_CASE = 2


def role_for(row):
    role = str(row.get("rhetorical_role") or "").strip().upper()
    if role not in ROLES and row.get("label_source") == "explicit_heading_silver":
        role = str(row.get("section") or "").strip().upper()
    return role if role in ROLES else None


def main():
    locked_ids = {
        str(json.loads(line)["doc_id"])
        for line in LOCKED.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    docs = defaultdict(list)
    with DATA.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                row["_role"] = role_for(row)
                docs[str(row.get("doc_id", ""))].append(row)
    eligible = {}
    for doc_id, rows in docs.items():
        if doc_id in locked_ids:
            continue
        rows.sort(key=lambda row: (row.get("page", 0), row.get("char_start", 0)))
        counts = Counter(row["_role"] for row in rows if row["_role"])
        if counts:
            eligible[doc_id] = (rows, counts)

    # Greedy set cover prioritizes cases that add coverage for underrepresented
    # labels; deterministic random tie-breaking avoids selecting by model output.
    rng = random.Random(SEED)
    candidates = list(eligible)
    rng.shuffle(candidates)
    selected = []
    covered = Counter()
    while candidates and len(selected) < CASES_TO_REVIEW:
        best = max(
            candidates,
            key=lambda doc_id: sum(1.0 / (1 + covered[label]) for label in eligible[doc_id][1]),
        )
        selected.append(best)
        covered.update(eligible[best][1].keys())
        candidates.remove(best)

    review_rows, key_rows = [], []
    for doc_id in selected:
        rows, _ = eligible[doc_id]
        for role in ROLES:
            examples = [
                index for index, row in enumerate(rows)
                if row["_role"] == role and len(str(row.get("text") or "").strip()) >= 40
            ]
            rng.shuffle(examples)
            for index in examples[:SAMPLES_PER_ROLE_CASE]:
                row = rows[index]
                context = "\n".join(
                    str(rows[j].get("text") or "").strip()
                    for j in range(max(0, index - 1), min(len(rows), index + 2))
                    if str(rows[j].get("text") or "").strip()
                )
                sample_id = str(row.get("sentence_id") or f"{doc_id}:{row.get('char_start', index)}")
                review_rows.append({
                    "sample_id": sample_id,
                    "doc_id": doc_id,
                    "page": row.get("page"),
                    "context": context,
                    "reviewer_id": "Codex",
                    "reviewed_role": "",
                    "confidence": "",
                    "review_note": "",
                    "review_status": "needs_blind_review",
                })
                key_rows.append({"sample_id": sample_id, "silver_role": role})

    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in review_rows), encoding="utf-8")
    KEY.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in key_rows), encoding="utf-8")
    print(json.dumps({
        "review_cases": len(selected),
        "review_sentences": len(review_rows),
        "role_sample_counts": dict(Counter(next(key["silver_role"] for key in key_rows if key["sample_id"] == row["sample_id"]) for row in review_rows)),
        "locked_case_overlap": sorted(set(selected) & locked_ids),
        "review_template": str(OUT),
        "blind_key": str(KEY),
    }, indent=2))


if __name__ == "__main__":
    main()
