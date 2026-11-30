#!/usr/bin/env python3
"""Evaluate the main-branch CRF design with case-grouped out-of-fold labels."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import sklearn_crfsuite
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold


DATA = ROOT / "data" / "processed" / "sentences.jsonl"
OUT = ROOT / "experiments" / "evaluation_pilot" / "rhetorical_role_crf_grouped_cv.json"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")
WORD = re.compile(r"[a-z0-9]+", re.I)


def read_examples():
    digest = hashlib.sha256()
    documents = defaultdict(list)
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
                label = None
            row["_role"] = label
            documents[str(row.get("doc_id", ""))].append(row)
    grouped_sequences = {}
    case_counts = {}
    for doc_id, rows in documents.items():
        rows.sort(key=lambda row: (row.get("page", 0), row.get("char_start", 0)))
        sequences = []
        current = []
        labels_for_case = Counter()
        for row in rows:
            if row["_role"] in ROLES and str(row.get("text") or "").strip():
                item = {"text": str(row["text"]).strip(), "label": row["_role"]}
                current.append(item)
                labels_for_case[row["_role"]] += 1
            elif current:
                sequences.append(current)
                current = []
        if current:
            sequences.append(current)
        if sequences:
            grouped_sequences[doc_id] = sequences
            case_counts[doc_id] = labels_for_case
    return grouped_sequences, case_counts, digest.hexdigest()


def flatten_sequences(sequences):
    return [sentence for sequence in sequences for sentence in sequence]


def make_features(sequences, vectorizer):
    texts = [sentence["text"] for sentence in flatten_sequences(sequences)]
    matrix = vectorizer.transform(texts)
    vocabulary = np.asarray(vectorizer.get_feature_names_out())
    result = []
    offset = 0
    for sequence in sequences:
        features = []
        count = len(sequence)
        for i, sentence in enumerate(sequence):
            row = matrix[offset + i].toarray().ravel()
            top_indices = np.argsort(row)[::-1][:8]
            terms = [str(vocabulary[j]) for j in top_indices if row[j] > 0]
            tokens = WORD.findall(sentence["text"].lower())
            feature = {
                "bias": 1.0,
                "relative_position": round(i / max(count - 1, 1), 3),
                "word_count": len(tokens),
                "text_length": min(len(sentence["text"]) // 100, 20),
                "has_digit": any(char.isdigit() for char in sentence["text"]),
                "first_word": tokens[0] if tokens else "",
                "last_word": tokens[-1] if tokens else "",
                "tfidf_terms": "|".join(terms),
            }
            for offset_delta, prefix in ((-1, "prev"), (1, "next")):
                neighbor_i = i + offset_delta
                if 0 <= neighbor_i < count:
                    neighbor_row = matrix[offset + neighbor_i].toarray().ravel()
                    neighbor_terms = [str(vocabulary[j]) for j in np.argsort(neighbor_row)[::-1][:5] if neighbor_row[j] > 0]
                    cosine = float(np.dot(row, neighbor_row) / ((np.linalg.norm(row) * np.linalg.norm(neighbor_row)) + 1e-9))
                    feature[f"{prefix}_terms"] = "|".join(neighbor_terms)
                    feature[f"{prefix}_cosine"] = round(cosine, 3)
                else:
                    feature["BOS" if offset_delta < 0 else "EOS"] = True
            features.append(feature)
        offset += count
        result.append(features)
    return result


def main():
    cases, case_counts, digest = read_examples()
    case_ids = sorted(cases)
    groups = [doc_id for doc_id in case_ids for sequence in cases[doc_id] for _ in sequence]
    labels = [sentence["label"] for doc_id in case_ids for sequence in cases[doc_id] for sentence in sequence]
    dominant = {doc_id: counts.most_common(1)[0][0] for doc_id, counts in case_counts.items()}
    strata = [dominant[doc_id] for doc_id in groups]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261129)
    truth_oof, pred_oof = [], []
    fold_info = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(labels, strata, groups), 1):
        train_case_ids = set(groups[i] for i in train_idx)
        test_case_ids = set(groups[i] for i in test_idx)
        if train_case_ids & test_case_ids:
            raise RuntimeError(f"case leakage in fold {fold}")
        train_sequences = [seq for cid in case_ids if cid in train_case_ids for seq in cases[cid]]
        test_sequences = [seq for cid in case_ids if cid in test_case_ids for seq in cases[cid]]
        vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")
        vectorizer.fit([sentence["text"] for sentence in flatten_sequences(train_sequences)])
        x_train = make_features(train_sequences, vectorizer)
        y_train = [[sentence["label"] for sentence in seq] for seq in train_sequences]
        x_test = make_features(test_sequences, vectorizer)
        y_test = [[sentence["label"] for sentence in seq] for seq in test_sequences]
        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=50,
            all_possible_transitions=True, verbose=False,
        )
        crf.fit(x_train, y_train)
        y_pred = crf.predict(x_test)
        fold_truth = [label for seq in y_test for label in seq]
        fold_pred = [label for seq in y_pred for label in seq]
        truth_oof.extend(fold_truth)
        pred_oof.extend(fold_pred)
        fold_info.append({"fold": fold, "train_cases": len(train_case_ids), "test_cases": len(test_case_ids), "scored_sentences": len(fold_truth)})

    payload = {
        "interpretation": "Case-grouped 5-fold out-of-fold CRF diagnostic on heading-derived silver labels; not human-reviewed gold.",
        "system": "Main-branch CRF design: TF-IDF term/context, relative position, text-shape, and neighbor similarity features.",
        "cases": len(cases), "sentences": len(truth_oof),
        "label_counts": dict(Counter(truth_oof)), "folds": fold_info,
        "metrics": {
            "accuracy": float(accuracy_score(truth_oof, pred_oof)),
            "balanced_accuracy": float(balanced_accuracy_score(truth_oof, pred_oof)),
            "macro_f1": float(f1_score(truth_oof, pred_oof, labels=ROLES, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(truth_oof, pred_oof, labels=ROLES, average="weighted", zero_division=0)),
            "per_class_f1": {role: float(f1_score(truth_oof, pred_oof, labels=[role], average="macro", zero_division=0)) for role in ROLES},
        },
        "provenance": {"sentence_corpus_sha256": digest, "locked_project_test_used": False},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "cases": payload["cases"], "sentences": payload["sentences"], "metrics": payload["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
