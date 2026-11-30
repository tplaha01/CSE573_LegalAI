#!/usr/bin/env python3
"""Run a case-held-out TF-IDF + LinearSVC diagnostic on heading-derived labels.

UNKNOWN/unlabeled sentences are excluded from fitting and scoring. The remaining
labels are still silver (heading-derived), not source-reviewed rhetorical-role
gold. This script uses data/processed/split_manifest.json and never splits by
sentence, avoiding case leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
LABELS = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")


def read_labeled(path: Path, train_ids: set[str], test_ids: set[str]):
    train, test = [], []
    digest = hashlib.sha256()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            digest.update(line.encode("utf-8"))
            if not line.strip():
                continue
            row = json.loads(line)
            label = str(row.get("section") or "UNKNOWN").upper()
            if row.get("label_source") != "explicit_heading_silver" or label not in LABELS:
                continue
            item = (str(row["doc_id"]), str(row["text"]), label)
            if item[0] in train_ids:
                train.append(item)
            elif item[0] in test_ids:
                test.append(item)
    return train, test, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "evaluation_pilot" / "rhetorical_role_tfidf_svm_silver_diagnostic.json")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    split = json.loads((DATA / "split_manifest.json").read_text(encoding="utf-8"))
    train_ids = set(map(str, split.get("train_text_ids", [])))
    test_ids = set(map(str, split.get("test_case_ids", [])))
    if not train_ids or not test_ids or train_ids.intersection(test_ids):
        raise ValueError("Split manifest is empty or has train/test case overlap")

    train, test, corpus_sha = read_labeled(DATA / "sentences.jsonl", train_ids, test_ids)
    if not train or not test:
        raise ValueError("No explicitly heading-labeled train/test sentences found")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LinearSVC(random_state=42, dual="auto")),
    ])
    model.fit([row[1] for row in train], [row[2] for row in train])
    y_true = [row[2] for row in test]
    y_pred = model.predict([row[1] for row in test]).tolist()
    y_doc = [row[0] for row in test]
    present_labels = [label for label in LABELS if label in set(y_true)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    per_class = {
        label: {"precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i])}
        for i, label in enumerate(LABELS)
    }

    cases = defaultdict(lambda: ([], []))
    for doc_id, truth, pred in zip(y_doc, y_true, y_pred):
        cases[doc_id][0].append(truth)
        cases[doc_id][1].append(pred)
    case_ids = sorted(cases)
    rng = random.Random(args.seed)
    boot = []
    for _ in range(args.bootstrap):
        sampled = [case_ids[rng.randrange(len(case_ids))] for _ in case_ids]
        true_sample = [label for case in sampled for label in cases[case][0]]
        pred_sample = [label for case in sampled for label in cases[case][1]]
        boot.append(float(f1_score(true_sample, pred_sample, labels=LABELS,
                                   average="macro", zero_division=0)))
    boot.sort()

    payload = {
        "interpretation": "Case-held-out TF-IDF + LinearSVC diagnostic against heading-derived silver labels; not human-reviewed gold or legal-quality evidence.",
        "system": "TF-IDF unigrams+bigrams (10,000 max features) + LinearSVC",
        "label_source": "explicit_heading_silver only; UNKNOWN/unlabeled rows excluded",
        "split": "data/processed/split_manifest.json",
        "train_cases": len(train_ids), "test_cases_in_manifest": len(test_ids),
        "scored_test_cases": len(case_ids), "train_sentences": len(train),
        "test_sentences": len(test), "excluded_test_cases_without_labeled_sentences": len(test_ids - set(case_ids)),
        "train_label_counts": dict(Counter(row[2] for row in train)),
        "test_label_counts": dict(Counter(y_true)),
        "metrics": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)[0]),
            "macro_recall": float(precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)[1]),
            "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
            "macro_f1_case_bootstrap_ci_95": [boot[int((args.bootstrap-1)*0.025)], boot[int((args.bootstrap-1)*0.975)]],
            "weighted_precision": float(precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)[0]),
            "weighted_recall": float(precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)[1]),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        },
        "per_class": per_class,
        "confusion_matrix": {"labels": list(LABELS), "rows_true_columns_predicted": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
        "provenance": {"sentence_corpus_sha256": corpus_sha,
                       "split_manifest_sha256": hashlib.sha256((DATA / "split_manifest.json").read_bytes()).hexdigest(),
                       "independent_label_review": False, "locked_project_test_used": False},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "metrics": payload["metrics"],
                      "test_cases": payload["scored_test_cases"], "test_sentences": payload["test_sentences"]}, indent=2))


if __name__ == "__main__":
    main()
