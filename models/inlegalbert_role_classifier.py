"""Frozen InLegalBERT context encoder plus a linear rhetorical-role head."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from models.role_cues import CUES, augment, resolve_role

ROOT = Path(__file__).resolve().parents[1]
BASE_ENCODER = ROOT / "vector_store" / "inlegalbert_model"
CLASSIFIER_PATH = ROOT / "models" / "inlegalbert_context_role_classifier.joblib"
ROLES = ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")
MAX_LENGTH = 192


def make_context(previous: str, current: str, following: str) -> str:
    return f"Previous sentence: {previous} Target sentence: {current} Next sentence: {following}"


def encode_contexts(texts: list[str], model_path: Path = BASE_ENCODER, batch_size: int = 16) -> np.ndarray:
    # Keep the lightweight classifier head usable without installing the optional
    # transformer runtime (for example, in CI tests that use precomputed features).
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(model_path), local_files_only=True).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
            vectors.append(encoder(**encoded).last_hidden_state[:, 0, :].cpu().numpy().astype("float32"))
    return np.vstack(vectors) if vectors else np.empty((0, 768), dtype="float32")


def select_role_head(features, labels, groups):
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(features, labels, groups))
    search = GridSearchCV(Pipeline([
        ('scale', StandardScaler()),
        ('clf', LinearSVC(class_weight='balanced', random_state=42, dual='auto', max_iter=10000)),
    ]), {'scale': [StandardScaler(), 'passthrough'], 'clf__C': [0.01, 0.1, 1.0, 10.0]},
        scoring='f1_macro', cv=folds, error_score='raise')
    return search.fit(features, labels)


def train_classifier(contexts: list[str], labels: list[str], groups=None):
    if len(contexts) != len(labels) or not contexts:
        raise ValueError("Contexts and labels must be nonempty and have equal length.")
    unknown = sorted(set(labels) - set(ROLES))
    if unknown:
        raise ValueError(f"Unsupported role labels: {unknown}")
    features = augment(encode_contexts(contexts), contexts)
    if groups is not None:
        return select_role_head(features, labels, groups).best_estimator_
    classifier = LinearSVC(C=1.0, class_weight="balanced", random_state=42, dual="auto")
    classifier.fit(features, labels)
    return classifier


def save_classifier(classifier, sample_ids: list[str], path: Path = CLASSIFIER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = classifier.named_steps['clf'] if isinstance(classifier, Pipeline) else classifier
    joblib.dump({
        "classifier": classifier,
        "head_selection": "case-grouped scaling and regularization search" if isinstance(classifier, Pipeline) else "fixed balanced LinearSVC",
        "feature_format": "context_cls_with_role_cues" if head.n_features_in_ == 768 + 3 * len(CUES) else "context_cls",
        "roles": list(ROLES),
        "encoder_path": str(BASE_ENCODER),
        "max_length": MAX_LENGTH,
        "context_format": "previous/current/next sentence strings",
        "reviewed_sample_ids": list(sample_ids),
        "training_label_count": len(sample_ids),
    }, path)


class InLegalBertRoleClassifier:
    """Small inference wrapper; predicts one role per input sentence."""

    def __init__(self, artifact_path: Path = CLASSIFIER_PATH, encoder_path: Path = BASE_ENCODER):
        artifact = joblib.load(artifact_path)
        self.classifier = artifact["classifier"]
        self.use_cues = artifact.get("feature_format") == "context_cls_with_role_cues"
        self.encoder_path = Path(encoder_path)

    def predict_document(self, sentences: list[dict]) -> list[dict]:
        if not sentences:
            return []
        ordered = sorted(enumerate(sentences), key=lambda pair: (pair[1].get("page", 0), pair[1].get("char_start", 0)))
        contexts, original = [], []
        for index, (original_index, row) in enumerate(ordered):
            previous = str(ordered[index - 1][1].get("text") or "") if index else ""
            current = str(row.get("text") or "")
            following = str(ordered[index + 1][1].get("text") or "") if index + 1 < len(ordered) else ""
            contexts.append(make_context(previous, current, following))
            original.append((original_index, row))
        features = encode_contexts(contexts, self.encoder_path)
        if self.use_cues:
            features = augment(features, contexts)
        predictions = self.classifier.predict(features)
        results = [None] * len(sentences)
        for (original_index, row), role in zip(original, predictions):
            if self.use_cues:
                role = resolve_role(str(row.get("text") or ""), role)
            results[original_index] = {"sentence_id": row.get("sentence_id"), "rhetorical_role_prediction": str(role)}
        return results


def write_training_manifest(path: Path, sample_ids: list[str], label_counts: dict[str, int], classifier=None) -> None:
    payload = {"sample_ids": sample_ids, "label_counts": label_counts,
               "model": "frozen local InLegalBERT + rhetorical cues + balanced LinearSVC",
               "split_policy": "all available reviewed development labels; no locked-test cases"}
    if isinstance(classifier, Pipeline):
        payload['head_selection'] = 'three-fold case-grouped development search'
        payload['scaling'] = str(classifier.named_steps['scale'])
        payload['C'] = classifier.named_steps['clf'].C
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
