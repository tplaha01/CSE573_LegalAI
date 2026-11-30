#!/usr/bin/env python3
"""Compare SVM class weighting with grouped CV on explicit-heading silver labels."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sentences.jsonl"
OUT = ROOT / "experiments" / "evaluation_pilot" / "rhetorical_role_class_weighting_grouped_cv.json"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")


def main() -> None:
    rows = []
    digest = hashlib.sha256()
    with DATA.open(encoding="utf-8") as stream:
        for line in stream:
            digest.update(line.encode("utf-8"))
            if not line.strip():
                continue
            row = json.loads(line)
            label = str(row.get("rhetorical_role") or "").strip().upper()
            if label not in ROLES and row.get("label_source") == "explicit_heading_silver":
                label = str(row.get("section") or "").strip().upper()
            if label not in ROLES:
                continue
            text = str(row.get("text") or "").strip()
            doc_id = str(row.get("doc_id") or "")
            if text and doc_id:
                rows.append((doc_id, text, label))

    groups_by_case = defaultdict(Counter)
    for doc_id, _, label in rows:
        groups_by_case[doc_id][label] += 1
    X = [row[1] for row in rows]
    y = [row[2] for row in rows]
    groups = [row[0] for row in rows]
    # A case's most frequent heading label drives fold stratification; sentence
    # labels remain the target. Group assignment prevents same-case leakage.
    case_strata = {
        doc_id: counts.most_common(1)[0][0]
        for doc_id, counts in groups_by_case.items()
    }
    strata = [case_strata[group] for group in groups]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261129)
    predictions = {"unweighted": [None] * len(rows), "balanced": [None] * len(rows)}
    fold_info = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, strata, groups), 1):
        train_groups = {groups[i] for i in train_idx}
        test_groups = {groups[i] for i in test_idx}
        if train_groups & test_groups:
            raise RuntimeError(f"case leakage in fold {fold}")
        fold_info.append({"fold": fold, "train_cases": len(train_groups), "test_cases": len(test_groups)})
        for name, class_weight in (("unweighted", None), ("balanced", "balanced")):
            model = Pipeline([
                ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")),
                ("clf", LinearSVC(random_state=42, dual="auto", class_weight=class_weight)),
            ])
            model.fit([X[i] for i in train_idx], [y[i] for i in train_idx])
            predicted = model.predict([X[i] for i in test_idx])
            for index, label in zip(test_idx, predicted):
                predictions[name][int(index)] = str(label)

    metrics = {}
    per_case = defaultdict(list)
    for i, (doc_id, _, _) in enumerate(rows):
        per_case[doc_id].append(i)
    for name, values in predictions.items():
        if any(value is None for value in values):
            raise RuntimeError(f"incomplete out-of-fold predictions for {name}")
        metrics[name] = {
            "accuracy": float(accuracy_score(y, values)),
            "balanced_accuracy": float(balanced_accuracy_score(y, values)),
            "macro_f1": float(f1_score(y, values, labels=ROLES, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, values, labels=ROLES, average="weighted", zero_division=0)),
            "per_class_f1": {
                role: float(f1_score(y, values, labels=[role], average="macro", zero_division=0))
                for role in ROLES
            },
            "predicted_label_counts": dict(Counter(values)),
        }

    payload = {
        "interpretation": "Out-of-fold case-grouped classifier diagnostic on heading-derived silver labels; no locked project readiness cases used. Not human-reviewed gold.",
        "system": "TF-IDF (15k unigrams+bigrams) + LinearSVC; comparison is class_weight=None vs balanced.",
        "label_source": "explicit_heading_silver and valid rhetorical_role only; unlabeled rows excluded",
        "split": "5-fold StratifiedGroupKFold; cases are the grouping unit; dominant per-case label used only to balance fold assignment",
        "sentences": len(rows),
        "cases": len(groups_by_case),
        "label_counts": dict(Counter(y)),
        "folds": fold_info,
        "metrics": metrics,
        "provenance": {"sentence_corpus_sha256": digest.hexdigest(), "locked_project_test_used": False},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "cases": payload["cases"], "sentences": len(rows), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
