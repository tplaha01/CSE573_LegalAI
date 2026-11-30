#!/usr/bin/env python3
"""Case-grouped benchmark of frozen InLegalBERT with sentence/document context."""
from __future__ import annotations

import hashlib
import sys
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.role_cues import augment, resolve_role
DATA = ROOT / "data/processed/sentences.jsonl"
REVIEW_FILES = (ROOT / "experiments/evaluation_pilot/rhetorical_role_blind_review.jsonl", ROOT / "experiments/evaluation_pilot/rhetorical_role_blind_review_round2.jsonl", ROOT / "experiments/evaluation_pilot/rhetorical_role_issue_review_round3.jsonl")
LOCKED = ROOT / "experiments/evaluation_pilot/locked_test_queries.jsonl"
MODEL = ROOT / "vector_store/inlegalbert_model"
OUT = ROOT / "experiments/evaluation_pilot/rhetorical_role_target_context_cv.json"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")


def metric_payload(y, pred):
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=ROLES, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=ROLES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=ROLES, average="weighted", zero_division=0)),
        "per_class": {role: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i, role in enumerate(ROLES)},
    }


def main():
    review_rows = [json.loads(line) for path in REVIEW_FILES if path.exists() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = {str(row["sample_id"]): row for row in review_rows if row.get("review_status") == "reviewed_blind_to_silver_and_model_outputs" and str(row.get("reviewed_role") or "").upper() in ROLES}
    if not gold:
        raise ValueError("No completed reviewed labels found.")
    gold_cases = {str(row["doc_id"]) for row in gold.values()}
    locked = {str(json.loads(line)["doc_id"]) for line in LOCKED.read_text(encoding="utf-8").splitlines() if line.strip()}
    if gold_cases & locked:
        raise ValueError("Reviewed development cases overlap the locked test set.")

    digest = hashlib.sha256()
    docs = defaultdict(list)
    with DATA.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("doc_id", "")) not in gold_cases:
                continue
            digest.update(line.encode("utf-8"))
            docs[str(row["doc_id"])].append(row)

    samples = []
    for doc_id, doc in docs.items():
        doc.sort(key=lambda r: (r.get("page", 0), r.get("char_start", 0)))
        page_vals = [int(row.get("page") or 0) for row in doc]
        pmin, pmax = min(page_vals, default=0), max(page_vals, default=0)
        total = max(len(doc) - 1, 1)
        for i, row in enumerate(doc):
            sid = str(row.get("sentence_id") or f"{doc_id}:{row.get('char_start', '')}")
            if sid not in gold:
                continue
            previous = str(doc[i-1].get("text") or "") if i else ""
            current = str(row.get("text") or "")
            following = str(doc[i+1].get("text") or "") if i + 1 < len(doc) else ""
            samples.append({"id": sid, "doc": doc_id, "label": str(gold[sid]["reviewed_role"]).upper(), "sentence": current, "context": f"Previous sentence: {previous} Target sentence: {current} Next sentence: {following}", "position": [(i / total), ((int(row.get('page') or pmin) - pmin) / max(pmax-pmin, 1))]})
    if {row["id"] for row in samples} != set(gold):
        raise ValueError("Some reviewed IDs could not be matched to corpus sentences.")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(MODEL), local_files_only=True).eval()
    batch_size, device = 16, torch.device("cpu")
    encoder.to(device)
    vectors = {"sentence": [], "context": [], "target_first": []}
    texts = {kind: [row[kind] for row in samples] for kind in ("sentence", "context")}
    texts["target_first"] = [row["sentence"] + " [SEP] " + row["context"].partition(" Target sentence: ")[0] + " Next sentence: " + row["context"].partition(" Next sentence: ")[2] for row in samples]
    with torch.inference_mode():
        for kind in vectors:
            for start in range(0, len(samples), batch_size):
                batch = tokenizer(texts[kind][start:start+batch_size], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
                hidden = encoder(**batch).last_hidden_state[:, 0, :]
                vectors[kind].append(hidden.cpu().numpy().astype("float32"))
    sentence_vec = np.vstack(vectors["sentence"])
    context_vec = np.vstack(vectors["context"])
    positions = np.asarray([row["position"] for row in samples], dtype="float32")
    embeddings = {
        "inlegalbert_sentence_cls": sentence_vec,
        "inlegalbert_context_window_cls": context_vec,
        "inlegalbert_context_role_cues": augment(context_vec, texts["context"]),
        "inlegalbert_context_target_role_cues": augment(np.column_stack((context_vec, sentence_vec)), texts["context"]),
        "inlegalbert_target_first_role_cues": augment(np.vstack(vectors["target_first"]), texts["context"]),
        "inlegalbert_context_plus_position": np.hstack((context_vec, positions * 0.25)),
    }

    labels = np.asarray([row["label"] for row in samples])
    groups = np.asarray([row["doc"] for row in samples])
    per_doc = defaultdict(Counter)
    for row in samples:
        per_doc[row["doc"]][row["label"]] += 1
    strata = np.asarray([per_doc[row["doc"]].most_common(1)[0][0] for row in samples])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261201).split(labels, strata, groups))
    predictions = {key: [None] * len(samples) for key in embeddings}
    predictions["tfidf_context_word_char_gold_only"] = [None] * len(samples)
    fold_rows = []
    for fold, (train, test) in enumerate(folds, 1):
        train_cases, test_cases = set(groups[train]), set(groups[test])
        if train_cases & test_cases:
            raise RuntimeError("Document leakage found in group split")
        for name, matrix in embeddings.items():
            clf = LinearSVC(C=1.0, class_weight="balanced", random_state=42, dual="auto")
            clf.fit(matrix[train], labels[train])
            for i, pred in zip(test, clf.predict(matrix[test])):
                predictions[name][int(i)] = str(pred)
        tfidf = Pipeline([("features", FeatureUnion([
            ("word", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", max_features=30000, ngram_range=(3, 5), min_df=2, max_df=0.98)),
        ])), ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=42, dual="auto"))])
        tfidf.fit([samples[i]["context"] for i in train], labels[train])
        for i, pred in zip(test, tfidf.predict([samples[i]["context"] for i in test])):
            predictions["tfidf_context_word_char_gold_only"][int(i)] = str(pred)
        fold_rows.append({"fold": fold, "train_cases": len(train_cases), "test_cases": len(test_cases), "reviewed_test_sentences": len(test)})

    predictions["context_role_cues_with_attribution"] = [
        resolve_role(row["sentence"], pred)
        for row, pred in zip(samples, predictions["inlegalbert_context_role_cues"])
    ]
    predictions["target_first_with_attribution"] = [
        resolve_role(row["sentence"], pred)
        for row, pred in zip(samples, predictions["inlegalbert_target_first_role_cues"])
    ]
    metrics = {name: metric_payload(labels, pred) for name, pred in predictions.items()}
    if any(any(value is None for value in pred) for pred in predictions.values()):
        raise RuntimeError("Missing out-of-fold predictions")
    result = {
        "interpretation": "Exploratory 5-fold case-grouped OOF evaluation on source-reviewed sentences only. Frozen InLegalBERT features and text baselines are trained only on reviewed training-fold sentences. Single-reviewer labels; not adjudicated gold.",
        "architecture": "Frozen local law-ai/InLegalBERT encoder; compare target-sentence CLS, three-sentence previous/target/next CLS, and context CLS plus normalized document/page position; class-balanced LinearSVC head.",
        "reviewed_cases": len(gold_cases), "reviewed_sentences": len(gold), "label_counts": dict(Counter(labels)),
        "folds": fold_rows, "metrics": metrics,
        "provenance": {"reviewed_corpus_sha256": digest.hexdigest(), "locked_case_overlap": [], "locked_test_used": False, "model_path": "vector_store/inlegalbert_model", "max_length": 192, "encoder_trainable": False},
        "predictions": [{"sample_id": row["id"], "doc_id": row["doc"], "gold": row["label"], **{name: predictions[name][i] for name in predictions}} for i, row in enumerate(samples)],
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "reviewed_cases": result["reviewed_cases"], "reviewed_sentences": result["reviewed_sentences"], "label_counts": result["label_counts"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
