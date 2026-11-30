#!/usr/bin/env python3
"""Compare lexical context features for grouped rhetorical-role classification."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


DATA = ROOT / "data" / "processed" / "sentences.jsonl"
OUT = ROOT / "experiments" / "evaluation_pilot" / "rhetorical_role_context_cv.json"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")


def main() -> None:
    digest = hashlib.sha256()
    docs: dict[str, list[dict]] = defaultdict(list)
    with DATA.open(encoding="utf-8") as stream:
        for line in stream:
            digest.update(line.encode("utf-8"))
            if line.strip():
                row = json.loads(line)
                row["_role"] = str(row.get("rhetorical_role") or "").strip().upper()
                if row["_role"] not in ROLES and row.get("label_source") == "explicit_heading_silver":
                    row["_role"] = str(row.get("section") or "").strip().upper()
                docs[str(row.get("doc_id", ""))].append(row)

    examples = []
    for doc_id, doc in docs.items():
        doc.sort(key=lambda row: (row.get("page", 0), row.get("char_start", 0)))
        pages = [int(row.get("page") or 0) for row in doc]
        page_min, page_max = min(pages, default=0), max(pages, default=0)
        max_char_by_page = defaultdict(int)
        for row in doc:
            page = int(row.get("page") or 0)
            max_char_by_page[page] = max(max_char_by_page[page], int(row.get("char_end") or row.get("char_start") or 0))
        for i, row in enumerate(doc):
            label = row["_role"]
            text = str(row.get("text") or "").strip()
            if label not in ROLES or not text:
                continue
            prev_text = str(doc[i - 1].get("text") or "") if i else ""
            next_text = str(doc[i + 1].get("text") or "") if i + 1 < len(doc) else ""
            page = int(row.get("page") or 0)
            page_span = max(page_max - page_min + 1, 1)
            page_bin = min(9, int(10 * (page - page_min) / page_span))
            char_start = int(row.get("char_start") or 0)
            char_span = max(max_char_by_page[page], 1)
            char_bin = min(4, int(5 * char_start / char_span))
            position_tokens = f"__DOC_PAGE_{page_bin}__ __PAGE_CHAR_{char_bin}__ __DOC_PAGES_{min(page_span, 20)}__"
            examples.append((doc_id, text, label, " ".join((prev_text, text, next_text)), " ".join((position_tokens, prev_text, text, next_text))))

    y = [row[2] for row in examples]
    groups = [row[0] for row in examples]
    per_case = defaultdict(Counter)
    for doc_id, _, label, _, _ in examples:
        per_case[doc_id][label] += 1
    dominant = {doc_id: counts.most_common(1)[0][0] for doc_id, counts in per_case.items()}
    strata = [dominant[doc_id] for doc_id in groups]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261129)
    variants = {
        "current_sentence_balanced": TfidfVectorizer(
            max_features=15000, ngram_range=(1, 2), stop_words="english"
        ),
        "neighbor_context_balanced": TfidfVectorizer(
            max_features=25000, ngram_range=(1, 2), stop_words="english"
        ),
        "context_word_char_balanced": FeatureUnion([
            ("word", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", max_features=30000, ngram_range=(3, 5), min_df=2, max_df=0.98)),
        ]),
        "context_position_word_char_balanced": FeatureUnion([
            ("word", TfidfVectorizer(max_features=22000, ngram_range=(1, 2), stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", max_features=30000, ngram_range=(3, 5), min_df=2, max_df=0.98)),
        ]),
    }
    all_predictions = {name: [None] * len(examples) for name in variants}
    fold_info = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(y, strata, groups), 1):
        if {groups[i] for i in train_idx} & {groups[i] for i in test_idx}:
            raise RuntimeError(f"Case leakage in fold {fold}")
        fold_info.append({"fold": fold, "train_cases": len({groups[i] for i in train_idx}), "test_cases": len({groups[i] for i in test_idx})})
        for name, vectorizer in variants.items():
            model = Pipeline([("features", vectorizer), ("clf", LinearSVC(random_state=42, dual="auto", class_weight="balanced"))])
            feature_column = 1 if name == "current_sentence_balanced" else 4 if name == "context_position_word_char_balanced" else 3
            train_texts = [examples[i][feature_column] for i in train_idx]
            test_texts = [examples[i][feature_column] for i in test_idx]
            model.fit(train_texts, [y[i] for i in train_idx])
            preds = model.predict(test_texts)
            for i, label in zip(test_idx, preds):
                all_predictions[name][int(i)] = str(label)

    metrics = {}
    for name, predictions in all_predictions.items():
        if any(value is None for value in predictions):
            raise RuntimeError(f"Incomplete predictions for {name}")
        metrics[name] = {
            "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "macro_f1": float(f1_score(y, predictions, labels=ROLES, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, predictions, labels=ROLES, average="weighted", zero_division=0)),
            "per_class_f1": {role: float(f1_score(y, predictions, labels=[role], average="macro", zero_division=0)) for role in ROLES},
        }
    payload = {
        "interpretation": "Exploratory, case-grouped out-of-fold comparison on heading-derived silver labels. Development data only; not human-reviewed gold.",
        "split": "5-fold StratifiedGroupKFold; document id is the group; dominant case label used only for fold balance.",
        "cases": len(per_case), "sentences": len(examples), "label_counts": dict(Counter(y)),
        "folds": fold_info, "metrics": metrics,
        "provenance": {"sentence_corpus_sha256": digest.hexdigest(), "locked_project_test_used": False},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "cases": payload["cases"], "sentences": payload["sentences"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
