#!/usr/bin/env python3
"""Blindly sample question-framing sentences for targeted ISSUE label review."""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
DATA = ROOT / "data/processed/sentences.jsonl"
LOCKED = PILOT / "locked_test_queries.jsonl"
REVIEW_FILES = (PILOT / "rhetorical_role_blind_review.jsonl", PILOT / "rhetorical_role_blind_review_round2.jsonl")
OUT = PILOT / "rhetorical_role_issue_candidates_round3.jsonl"
SEED, TARGET = 20261202, 30
PATTERNS = [
    re.compile(r"^\s*(?:whether|whether or not)\b", re.I),
    re.compile(r"\b(?:the|following|only)\s+(?:legal\s+)?question(?:s)?\s+(?:that\s+)?(?:arises?|falls?|for consideration|for determination|before (?:us|this court))\b", re.I),
    re.compile(r"\bissues?\s+(?:for consideration|for determination|to be determined|that arise)\b", re.I),
    re.compile(r"\bquestion (?:before|for) (?:this court|the court|our consideration)\b", re.I),
]


def main():
    locked = {str(json.loads(line)["doc_id"]) for line in LOCKED.read_text(encoding="utf-8").splitlines() if line.strip()}
    previously_reviewed = {str(json.loads(line)["doc_id"]) for path in REVIEW_FILES if path.exists() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    docs = defaultdict(list)
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            doc_id = str(row.get("doc_id", ""))
            if doc_id in locked or doc_id in previously_reviewed:
                continue
            text = str(row.get("text") or "").strip()
            if not (35 <= len(text) <= 700) or not any(p.search(text) for p in PATTERNS):
                continue
            row["_score"] = sum(2 for p in PATTERNS if p.search(text)) + (1 if text.rstrip().endswith("?") else 0)
            docs[doc_id].append(row)
    rng = random.Random(SEED)
    candidates = []
    for doc_id, rows in docs.items():
        rows.sort(key=lambda row: (-row["_score"], int(row.get("page") or 0), int(row.get("char_start") or 0)))
        # A random tie-breaker avoids always picking the earliest boilerplate question.
        max_score = rows[0]["_score"]
        best = [row for row in rows if row["_score"] == max_score]
        candidates.append((doc_id, rng.choice(best)))
    rng.shuffle(candidates)
    selected = candidates[:TARGET]
    if len(selected) < 15:
        raise RuntimeError(f"Only {len(selected)} question-framing candidates found; inspect data coverage.")

    result = []
    for doc_id, row in selected:
        result.append({
            "sample_id": str(row.get("sentence_id") or f"{doc_id}:{row.get('char_start', '')}"),
            "doc_id": doc_id,
            "page": row.get("page"),
            "sentence": str(row.get("text") or "").strip(),
            "reviewer_id": "Codex",
            "reviewed_role": "",
            "confidence": "",
            "review_note": "",
            "review_status": "needs_blind_review",
        })
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result), encoding="utf-8")
    print(json.dumps({"candidate_count": len(result), "new_cases": len({row['doc_id'] for row in result}), "locked_overlap": sorted(locked & {row['doc_id'] for row in result}), "previous_review_overlap": sorted(previously_reviewed & {row['doc_id'] for row in result}), "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
