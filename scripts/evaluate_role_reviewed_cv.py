#!/usr/bin/env python3
"""Evaluate rhetorical-role models on blind-reviewed sentences with case-held-out CV."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/sentences.jsonl"
REVIEWS = ROOT / "experiments/evaluation_pilot/rhetorical_role_blind_review.jsonl"
REVIEWS_ROUND2 = ROOT / "experiments/evaluation_pilot/rhetorical_role_blind_review_round2.jsonl"
REVIEWS_ROUND3 = ROOT / "experiments/evaluation_pilot/rhetorical_role_issue_review_round3.jsonl"
LOCKED = ROOT / "experiments/evaluation_pilot/locked_test_queries.jsonl"
OUT = ROOT / "experiments/evaluation_pilot/rhetorical_role_reviewed_cv.json"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")


def main() -> None:
    review_rows = [json.loads(line) for path in (REVIEWS, REVIEWS_ROUND2, REVIEWS_ROUND3) if path.exists() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reviewed = {str(row["sample_id"]): row for row in review_rows if row.get("review_status") == "reviewed_blind_to_silver_and_model_outputs"}
    review_required = [row for row in review_rows if row.get("review_status") == "review_required"]
    if len(reviewed) + len(review_required) != len(review_rows) or not reviewed:
        raise ValueError("The blind review must be completed before evaluation.")
    locked = {str(json.loads(line)["doc_id"]) for line in LOCKED.read_text(encoding="utf-8").splitlines() if line.strip()}
    reviewed_cases = {str(row["doc_id"]) for row in review_rows if row.get("review_status") == "reviewed_blind_to_silver_and_model_outputs"}
    overlap = sorted(locked & reviewed_cases)
    if overlap:
        raise ValueError(f"Reviewed cases overlap locked test: {overlap}")

    digest = hashlib.sha256()
    docs: dict[str, list[dict]] = defaultdict(list)
    with DATA.open(encoding="utf-8") as stream:
        for line in stream:
            digest.update(line.encode("utf-8"))
            if not line.strip():
                continue
            row = json.loads(line)
            row["_role"] = str(row.get("rhetorical_role") or "").strip().upper()
            if row["_role"] not in ROLES and row.get("label_source") == "explicit_heading_silver":
                row["_role"] = str(row.get("section") or "").strip().upper()
            row["_sample_id"] = str(row.get("sentence_id") or f"{row.get('doc_id')}:{row.get('char_start', '')}")
            row["_reviewed"] = row["_sample_id"] in reviewed
            if row["_reviewed"]:
                row["_role"] = str(reviewed[row["_sample_id"]]["reviewed_role"]).upper()
            docs[str(row.get("doc_id", ""))].append(row)

    examples = []
    for doc_id, doc in docs.items():
        doc.sort(key=lambda row: (row.get("page", 0), row.get("char_start", 0)))
        pages = [int(row.get("page") or 0) for row in doc]
        page_min, page_max = min(pages, default=0), max(pages, default=0)
        max_char = defaultdict(int)
        for row in doc:
            page = int(row.get("page") or 0)
            max_char[page] = max(max_char[page], int(row.get("char_end") or row.get("char_start") or 0))
        for i, row in enumerate(doc):
            if row["_role"] not in ROLES or not str(row.get("text") or "").strip():
                continue
            prev = str(doc[i - 1].get("text") or "") if i else ""
            cur = str(row.get("text") or "")
            nxt = str(doc[i + 1].get("text") or "") if i + 1 < len(doc) else ""
            page = int(row.get("page") or 0)
            span = max(page_max - page_min + 1, 1)
            page_bin = min(9, int(10 * (page - page_min) / span))
            char_bin = min(4, int(5 * int(row.get("char_start") or 0) / max(max_char[page], 1)))
            pos = f"__DOC_PAGE_{page_bin}__ __PAGE_CHAR_{char_bin}__ __DOC_PAGES_{min(span, 20)}__"
            examples.append({"doc": doc_id, "id": row["_sample_id"], "role": row["_role"], "reviewed": row["_reviewed"], "sentence": cur, "context": " ".join((prev, cur, nxt)), "position": " ".join((pos, prev, cur, nxt))})

    gold_idx = [i for i, row in enumerate(examples) if row["reviewed"]]
    if {examples[i]["id"] for i in gold_idx} != set(reviewed):
        missing = sorted(set(reviewed) - {examples[i]["id"] for i in gold_idx})
        raise ValueError(f"Could not map all reviewed IDs to corpus sentences: {missing}")
    groups = [row["doc"] for row in examples]
    per_case = defaultdict(Counter)
    for row in examples:
        per_case[row["doc"]][row["role"]] += 1
    strata = [per_case[doc].most_common(1)[0][0] for doc in groups]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261130)
    variants = {
        "sentence_word_balanced": (TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english"), "sentence"),
        "context_word_balanced": (TfidfVectorizer(max_features=25000, ngram_range=(1, 2), stop_words="english"), "context"),
        "context_word_char_balanced": (FeatureUnion([("word", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")), ("char", TfidfVectorizer(analyzer="char_wb", max_features=30000, ngram_range=(3, 5), min_df=2, max_df=0.98))]), "context"),
        "context_position_word_char_balanced": (FeatureUnion([("word", TfidfVectorizer(max_features=22000, ngram_range=(1, 2), stop_words="english")), ("char", TfidfVectorizer(analyzer="char_wb", max_features=30000, ngram_range=(3, 5), min_df=2, max_df=0.98))]), "position"),
    }
    predictions = {name: [None] * len(gold_idx) for name in variants}
    fold_cases = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split([r["role"] for r in examples], strata, groups), 1):
        train_cases, test_cases = {groups[i] for i in train_idx}, {groups[i] for i in test_idx}
        if train_cases & test_cases:
            raise RuntimeError("Case leakage in grouped fold")
        fold_cases.append({"fold": fold, "train_cases": len(train_cases), "test_cases": len(test_cases), "reviewed_test_cases": len(test_cases & reviewed_cases)})
        fold_gold = [i for i in test_idx if examples[i]["reviewed"]]
        for name, (vectorizer, feature) in variants.items():
            model = Pipeline([("features", vectorizer), ("clf", LinearSVC(random_state=42, dual="auto", class_weight="balanced"))])
            model.fit([examples[i][feature] for i in train_idx], [examples[i]["role"] for i in train_idx])
            preds = model.predict([examples[i][feature] for i in fold_gold])
            for index, pred in zip(fold_gold, preds):
                predictions[name][gold_idx.index(index)] = str(pred)

    y = [examples[i]["role"] for i in gold_idx]
    metrics = {}
    for name, pred in predictions.items():
        if any(value is None for value in pred):
            raise RuntimeError(f"Missing out-of-fold reviewed predictions for {name}")
        precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=ROLES, zero_division=0)
        metrics[name] = {
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=ROLES, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, labels=ROLES, average="weighted", zero_division=0)),
            "per_class": {role: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i, role in enumerate(ROLES)},
            "confusion_matrix_true_rows_pred_columns": confusion_matrix(y, pred, labels=ROLES).tolist(),
        }
    payload = {
        "interpretation": "Exploratory five-fold case-grouped out-of-fold scores on one-reviewer, blind-authored labels. Training labels include the reviewed label corrections for training-side cases and heading-derived silver elsewhere. Not independent multi-reviewer gold.",
        "split": "StratifiedGroupKFold by document ID; all sentences from a reviewed case are excluded from its fold's training data.",
        "reviewed_cases": len(reviewed_cases), "reviewed_sentences": len(reviewed), "reviewed_label_counts": dict(Counter(y)),
        "all_training_cases": len(per_case), "all_training_sentences": len(examples), "folds": fold_cases,
        "metrics_on_reviewed_sentences": metrics,
        "provenance": {"sentence_corpus_sha256": digest.hexdigest(), "locked_case_overlap": overlap, "locked_test_used": False},
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "reviewed_cases": payload["reviewed_cases"], "reviewed_sentences": payload["reviewed_sentences"], "label_counts": payload["reviewed_label_counts"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
