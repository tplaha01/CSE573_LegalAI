#!/usr/bin/env python3
"""Nested, case-grouped evaluation of literature-based kNN score interpolation."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_recall_fscore_support)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/sentences.jsonl"
REVIEWS = ROOT / "experiments/evaluation_pilot/rhetorical_role_blind_review.jsonl"
REVIEWS_ROUND2 = ROOT / "experiments/evaluation_pilot/rhetorical_role_blind_review_round2.jsonl"
REVIEWS_ROUND3 = ROOT / "experiments/evaluation_pilot/rhetorical_role_issue_review_round3.jsonl"
LOCKED = ROOT / "experiments/evaluation_pilot/locked_test_queries.jsonl"
OUT = ROOT / "experiments/evaluation_pilot/rhetorical_role_neighbor_interpolation.json"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")
LAMBDAS = (0.25, 0.5, 0.75, 1.0)
KS = (4, 8, 16, 32)
TEMPERATURES = (0.05, 0.1, 0.2)


def make_model():
    features = FeatureUnion([
        ("word", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("char", TfidfVectorizer(analyzer="char_wb", max_features=30000, ngram_range=(3, 5), min_df=2, max_df=0.98)),
    ])
    return Pipeline([("features", features), ("clf", LinearSVC(random_state=42, dual="auto", class_weight="balanced"))])


def case_strata(rows):
    per_case = defaultdict(Counter)
    for row in rows:
        per_case[row["doc"]][row["role"]] += 1
    return [per_case[row["doc"]].most_common(1)[0][0] for row in rows]


def predict_distributions(model, train_text, train_labels, query_text, max_k):
    feature = model.named_steps["features"]
    classifier = model.named_steps["clf"]
    train_x = feature.transform(train_text)
    query_x = feature.transform(query_text)
    raw = classifier.decision_function(query_x)
    baseline = softmax(raw / 0.2, axis=1)
    sims = cosine_similarity(query_x, train_x, dense_output=True)
    top_idx = np.argpartition(sims, -min(max_k, sims.shape[1]), axis=1)[:, -min(max_k, sims.shape[1]):]
    top_sims = np.take_along_axis(sims, top_idx, axis=1)
    order = np.argsort(-top_sims, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_sims = np.take_along_axis(top_sims, order, axis=1)
    labels = np.asarray(train_labels)
    class_order = list(classifier.classes_)
    label_positions = {role: i for i, role in enumerate(class_order)}
    neighbor_probs = {}
    for k in KS:
        used_k = min(k, top_idx.shape[1])
        for temp in TEMPERATURES:
            dist = np.zeros((len(query_text), len(class_order)), dtype=float)
            for i in range(len(query_text)):
                inds = top_idx[i, :used_k]
                weights = np.exp((top_sims[i, :used_k] - 1.0) / temp)
                weights /= max(weights.sum(), 1e-12)
                for idx, weight in zip(inds, weights):
                    dist[i, label_positions[labels[idx]]] += weight
            neighbor_probs[(k, temp)] = dist
    return baseline, neighbor_probs, class_order


def evaluate(y_true, y_pred):
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=ROLES, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ROLES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=ROLES, average="weighted", zero_division=0)),
        "per_class": {role: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(support[i])} for i, role in enumerate(ROLES)},
    }


def main():
    reviews = [json.loads(line) for path in (REVIEWS, REVIEWS_ROUND2, REVIEWS_ROUND3) if path.exists() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = {str(row["sample_id"]): row for row in reviews if row.get("review_status") == "reviewed_blind_to_silver_and_model_outputs"}
    review_required = [row for row in reviews if row.get("review_status") == "review_required"]
    if len(gold) + len(review_required) != len(reviews) or not gold:
        raise ValueError("Complete the blind review before running this evaluation.")
    locked = {str(json.loads(line)["doc_id"]) for line in LOCKED.read_text(encoding="utf-8").splitlines() if line.strip()}
    gold_cases = {str(row["doc_id"]) for row in gold.values()}
    if locked & gold_cases:
        raise ValueError("A reviewed case overlaps the locked test set.")

    docs = defaultdict(list)
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        role = str(row.get("rhetorical_role") or "").strip().upper()
        if role not in ROLES and row.get("label_source") == "explicit_heading_silver":
            role = str(row.get("section") or "").strip().upper()
        sid = str(row.get("sentence_id") or f"{row.get('doc_id')}:{row.get('char_start', '')}")
        row.update(_role=role, _sid=sid)
        if sid in gold:
            row["_role"] = str(gold[sid]["reviewed_role"]).upper()
        docs[str(row.get("doc_id", ""))].append(row)

    examples = []
    for doc_id, doc in docs.items():
        doc.sort(key=lambda row: (row.get("page", 0), row.get("char_start", 0)))
        for i, row in enumerate(doc):
            if row["_role"] not in ROLES or not str(row.get("text") or "").strip():
                continue
            prev = str(doc[i - 1].get("text") or "") if i else ""
            cur = str(row.get("text") or "")
            nxt = str(doc[i + 1].get("text") or "") if i + 1 < len(doc) else ""
            examples.append({"doc": doc_id, "id": row["_sid"], "role": row["_role"], "gold": row["_sid"] in gold, "text": " ".join((prev, cur, nxt))})
    gold_ids = {row["id"] for row in examples if row["gold"]}
    if gold_ids != set(gold):
        raise ValueError(f"Could not find all reviewed corpus rows: {sorted(set(gold) - gold_ids)}")

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261130)
    oof_base, oof_knn = {}, {}
    fold_report = []
    all_labels = [row["role"] for row in examples]
    groups = [row["doc"] for row in examples]
    strata = case_strata(examples)
    for fold, (outer_train, outer_test) in enumerate(outer.split(all_labels, strata, groups), 1):
        train_rows = [examples[i] for i in outer_train]
        test_rows = [examples[i] for i in outer_test]
        review_train = {row["doc"] for row in train_rows if row["gold"]}
        review_test = [row for row in test_rows if row["gold"]]
        # Inner group CV selects k, temperature, and interpolation weight without
        # looking at the outer-fold reviewed sentences.
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=20261131 + fold)
        inner_gold_y, inner_base_pred, inner_probs = [], [], []
        inner_labels = [row["role"] for row in train_rows]
        inner_groups = [row["doc"] for row in train_rows]
        inner_strata = case_strata(train_rows)
        for itrain, ival in inner.split(inner_labels, inner_strata, inner_groups):
            val_gold = [j for j in ival if train_rows[j]["gold"]]
            if not val_gold:
                continue
            tr_text = [train_rows[j]["text"] for j in itrain]
            tr_y = [train_rows[j]["role"] for j in itrain]
            va_text = [train_rows[j]["text"] for j in val_gold]
            model = make_model()
            model.fit(tr_text, tr_y)
            base, knn, order = predict_distributions(model, tr_text, tr_y, va_text, max(KS))
            inner_gold_y.extend(train_rows[j]["role"] for j in val_gold)
            inner_base_pred.extend([order[j] for j in np.argmax(base, axis=1)])
            inner_probs.extend((base[i], {key: value[i] for key, value in knn.items()}, order) for i in range(len(val_gold)))
        if not inner_gold_y:
            raise RuntimeError(f"No reviewed inner-fold labels for outer fold {fold}")
        best = {"macro_f1": -1.0}
        for k in KS:
            for temp in TEMPERATURES:
                for lam in LAMBDAS:
                    pred = []
                    for base, knn, order in inner_probs:
                        p = base * lam + knn[(k, temp)] * (1 - lam)
                        pred.append(order[int(np.argmax(p))])
                    score = f1_score(inner_gold_y, pred, labels=ROLES, average="macro", zero_division=0)
                    candidate = {"k": k, "temperature": temp, "lambda_baseline": lam, "macro_f1": float(score)}
                    if (candidate["macro_f1"], candidate["lambda_baseline"], -candidate["k"], -candidate["temperature"]) > (best["macro_f1"], best.get("lambda_baseline", -1), -best.get("k", 10**9), -best.get("temperature", 10**9)):
                        best = candidate

        outer_train_text = [row["text"] for row in train_rows]
        outer_train_y = [row["role"] for row in train_rows]
        model = make_model()
        model.fit(outer_train_text, outer_train_y)
        gold_test_text = [row["text"] for row in review_test]
        if gold_test_text:
            base, knn, order = predict_distributions(model, outer_train_text, outer_train_y, gold_test_text, max(KS))
            for i, row in enumerate(review_test):
                oof_base[row["id"]] = order[int(np.argmax(base[i]))]
                final = best["lambda_baseline"] * base[i] + (1 - best["lambda_baseline"]) * knn[(best["k"], best["temperature"])][i]
                oof_knn[row["id"]] = order[int(np.argmax(final))]
        fold_report.append({"fold": fold, "train_cases": len({r['doc'] for r in train_rows}), "reviewed_inner_cases": len(review_train), "reviewed_test_cases": len({r['doc'] for r in review_test}), "selected_on_inner_cv": best})

    ordered_gold = [row for row in reviews]
    y = [str(row["reviewed_role"]).upper() for row in ordered_gold]
    base_pred = [oof_base[str(row["sample_id"])] for row in ordered_gold]
    knn_pred = [oof_knn[str(row["sample_id"])] for row in ordered_gold]
    result = {
        "interpretation": "Nested, five-fold, case-grouped evaluation on 52 one-reviewer labels. Inner case-grouped folds select k, distance temperature and interpolation weight; outer case groups are held out. Silver labels are used for training outside reviewed cases. The locked test set is untouched.",
        "method_reference": "kNN probability interpolation as in Santosh et al., LREC-COLING 2024, applied here to word/character TF-IDF context with LinearSVC scores; this is a lightweight adaptation, not their BERT-BiLSTM-CRF implementation.",
        "reviewed_cases": len(gold_cases), "reviewed_sentences": len(gold), "reviewed_label_counts": dict(Counter(y)),
        "baseline_metrics": evaluate(y, base_pred), "nested_knn_interpolation_metrics": evaluate(y, knn_pred),
        "folds": fold_report,
        "predictions": [{"sample_id": row["sample_id"], "doc_id": row["doc_id"], "gold": gold[str(row["sample_id"])]["reviewed_role"], "baseline": oof_base[str(row["sample_id"])], "interpolated": oof_knn[str(row["sample_id"])]} for row in ordered_gold],
        "locked_case_overlap": sorted(locked & gold_cases),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "baseline_metrics": result["baseline_metrics"], "nested_knn_interpolation_metrics": result["nested_knn_interpolation_metrics"], "fold_tuning": fold_report}, indent=2))


if __name__ == "__main__":
    main()
