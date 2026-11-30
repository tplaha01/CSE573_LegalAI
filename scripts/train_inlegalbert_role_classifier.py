#!/usr/bin/env python3
"""Train the final InLegalBERT context classifier on reviewed development labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.inlegalbert_role_classifier import (BASE_ENCODER, CLASSIFIER_PATH, ROLES, make_context, save_classifier, train_classifier, write_training_manifest)

PILOT = ROOT / "experiments/evaluation_pilot"
REVIEW_FILES = (PILOT / "rhetorical_role_blind_review.jsonl", PILOT / "rhetorical_role_blind_review_round2.jsonl", PILOT / "rhetorical_role_issue_review_round3.jsonl")
DATA = ROOT / "data/processed/sentences.jsonl"
LOCKED = PILOT / "locked_test_queries.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLASSIFIER_PATH)
    args = parser.parse_args()
    reviews = [json.loads(line) for path in REVIEW_FILES if path.exists() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = {str(row["sample_id"]): row for row in reviews if row.get("review_status") == "reviewed_blind_to_silver_and_model_outputs" and str(row.get("reviewed_role") or "").upper() in ROLES}
    gold_cases = {str(row["doc_id"]) for row in gold.values()}
    locked_ids = {str(json.loads(line)["doc_id"]) for line in LOCKED.read_text(encoding="utf-8").splitlines() if line.strip()}
    if gold_cases & locked_ids:
        raise ValueError("Refusing to train on any locked-test case.")
    docs = defaultdict(list)
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if str(row.get("doc_id", "")) in gold_cases:
                docs[str(row["doc_id"])].append(row)
    contexts, labels, sample_ids = [], [], []
    for doc_id, doc in docs.items():
        doc.sort(key=lambda r: (r.get("page", 0), r.get("char_start", 0)))
        for i, row in enumerate(doc):
            sid = str(row.get("sentence_id") or f"{doc_id}:{row.get('char_start', '')}")
            if sid not in gold:
                continue
            previous = str(doc[i - 1].get("text") or "") if i else ""
            current = str(row.get("text") or "")
            following = str(doc[i + 1].get("text") or "") if i + 1 < len(doc) else ""
            contexts.append(make_context(previous, current, following))
            labels.append(str(gold[sid]["reviewed_role"]).upper())
            sample_ids.append(sid)
    if set(sample_ids) != set(gold):
        raise ValueError("Not all reviewed sentence IDs map to corpus rows.")
    groups = [str(gold[sid]['doc_id']) for sid in sample_ids]
    classifier = train_classifier(contexts, labels, groups)
    save_classifier(classifier, sample_ids, args.output)
    manifest_path = args.output.with_suffix(".manifest.json")
    write_training_manifest(manifest_path, sample_ids, dict(Counter(labels)), classifier)
    print(json.dumps({"model_artifact": str(args.output), "manifest": str(manifest_path), "encoder": str(BASE_ENCODER), "training_reviewed_sentences": len(labels), "training_cases": len(gold_cases), "label_counts": dict(Counter(labels)), "locked_test_overlap": sorted(gold_cases & locked_ids)}, indent=2))


if __name__ == "__main__":
    main()
