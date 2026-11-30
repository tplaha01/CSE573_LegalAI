#!/usr/bin/env python3
"""Select additional blind source-review examples from unused development cases."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
DATA = ROOT / "data/processed/sentences.jsonl"
LOCKED = PILOT / "locked_test_queries.jsonl"
PRIOR = PILOT / "rhetorical_role_blind_review.jsonl"
OUT = PILOT / "rhetorical_role_blind_review_round2.jsonl"
KEY = PILOT / "rhetorical_role_blind_review_round2_key.jsonl"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")
SEED = 20261201
N_CASES = 25


def get_role(row):
    role = str(row.get("rhetorical_role") or "").strip().upper()
    if role not in ROLES and row.get("label_source") == "explicit_heading_silver":
        role = str(row.get("section") or "").strip().upper()
    return role if role in ROLES else None


def main():
    locked = {str(json.loads(line)["doc_id"]) for line in LOCKED.read_text(encoding="utf-8").splitlines() if line.strip()}
    prior = [json.loads(line) for line in PRIOR.read_text(encoding="utf-8").splitlines() if line.strip()]
    old_cases = {str(row["doc_id"]) for row in prior}
    docs = defaultdict(list)
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row["_role"] = get_role(row)
            docs[str(row.get("doc_id", ""))].append(row)
    candidates = {}
    for doc_id, rows in docs.items():
        if doc_id in locked or doc_id in old_cases:
            continue
        rows.sort(key=lambda row: (row.get("page", 0), row.get("char_start", 0)))
        role_indices = defaultdict(list)
        for i, row in enumerate(rows):
            if row["_role"] in ROLES and len(str(row.get("text") or "").strip()) >= 40:
                role_indices[row["_role"]].append(i)
        if role_indices:
            candidates[doc_id] = (rows, role_indices)
    rng = random.Random(SEED)
    pool = list(candidates)
    rng.shuffle(pool)
    selected, covered = [], Counter()
    while pool and len(selected) < N_CASES:
        best = max(pool, key=lambda doc: sum(1 / (1 + covered[role]) for role in candidates[doc][1]))
        selected.append(best)
        covered.update(candidates[best][1].keys())
        pool.remove(best)

    review_rows, key_rows = [], []
    for doc_id in selected:
        rows, role_indices = candidates[doc_id]
        # Double-sample the rare ISSUE role; one sample from each other role.
        for role in ROLES:
            count = 2 if role == "ISSUE" else 1
            indices = role_indices[role][:]
            rng.shuffle(indices)
            for index in indices[:count]:
                row = rows[index]
                context = "\n".join(str(rows[j].get("text") or "").strip() for j in range(max(0, index - 1), min(len(rows), index + 2)) if str(rows[j].get("text") or "").strip())
                sid = str(row.get("sentence_id") or f"{doc_id}:{row.get('char_start', index)}")
                review_rows.append({"sample_id": sid, "doc_id": doc_id, "page": row.get("page"), "context": context, "reviewer_id": "Codex", "reviewed_role": "", "confidence": "", "review_note": "", "review_status": "needs_blind_review"})
                key_rows.append({"sample_id": sid, "silver_role": role})
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in review_rows), encoding="utf-8")
    KEY.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in key_rows), encoding="utf-8")
    print(json.dumps({"selected_cases": len(selected), "review_sentences": len(review_rows), "role_counts": dict(Counter(row["silver_role"] for row in key_rows)), "prior_case_overlap": sorted(old_cases & set(selected)), "locked_overlap": sorted(locked & set(selected)), "template": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
