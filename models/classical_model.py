import json
from pathlib import Path
from itertools import groupby
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report
import sklearn_crfsuite
from sklearn_crfsuite import metrics as crf_metrics
import joblib

# Define absolute paths (pointing one level up from 'models/' to repository root)
ROOT_DIR = Path(__file__).resolve().parent.parent
SENTENCES_JSONL_PATH = ROOT_DIR / "data" / "processed" / "sentences.jsonl"
SPLIT_MANIFEST_PATH = ROOT_DIR / "data" / "processed" / "split_manifest.json"
MODEL_DIR = ROOT_DIR / "models"

VALID_ROLES = {"ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING"}
ROLE_REVIEW_PATH = ROOT_DIR / "experiments" / "evaluation_pilot" / "rhetorical_role_blind_review.jsonl"
ROLE_REVIEW_ROUND2_PATH = ROOT_DIR / "experiments" / "evaluation_pilot" / "rhetorical_role_blind_review_round2.jsonl"
ROLE_REVIEW_ROUND3_PATH = ROOT_DIR / "experiments" / "evaluation_pilot" / "rhetorical_role_issue_review_round3.jsonl"


def load_reviewed_roles():
    """Use only completed, reviewer-authored labels as per-sentence overrides."""
    overrides = {}
    for path in (ROLE_REVIEW_PATH, ROLE_REVIEW_ROUND2_PATH, ROLE_REVIEW_ROUND3_PATH):
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                role = str(row.get("reviewed_role") or "").strip().upper()
                if row.get("review_status") == "reviewed_blind_to_silver_and_model_outputs" and role in VALID_ROLES:
                    overrides[str(row["sample_id"])] = role
    return overrides


REVIEWED_ROLE_OVERRIDES = load_reviewed_roles()


def get_role(sentence):
    """Read a usable gold/silver role; never turn unlabeled text into UNKNOWN gold."""
    sentence_id = str(sentence.get("sentence_id") or f"{sentence.get('doc_id')}:{sentence.get('char_start', '')}")
    if sentence_id in REVIEWED_ROLE_OVERRIDES:
        return REVIEWED_ROLE_OVERRIDES[sentence_id]
    role = str(sentence.get("rhetorical_role") or "").strip().upper()
    if role in VALID_ROLES:
        return role
    if sentence.get("label_source") == "explicit_heading_silver":
        role = str(sentence.get("section") or "").strip().upper()
        if role in VALID_ROLES:
            return role
    return None


def add_neighbor_context(sentences):
    """Attach adjacent sentence text before filtering out unlabeled sentences."""
    grouped = {}
    for sentence in sentences:
        grouped.setdefault(str(sentence["doc_id"]), []).append(sentence)
    labeled = []
    for doc_id, document in grouped.items():
        document.sort(key=lambda row: (row.get("page", 0), row.get("char_start", 0)))
        pages = [int(row.get("page") or 0) for row in document]
        page_min, page_max = min(pages, default=0), max(pages, default=0)
        max_char_by_page = {}
        for row in document:
            page = int(row.get("page") or 0)
            max_char_by_page[page] = max(
                max_char_by_page.get(page, 0),
                int(row.get("char_end") or row.get("char_start") or 0),
            )
        for index, sentence in enumerate(document):
            role = get_role(sentence)
            if role not in VALID_ROLES:
                continue
            previous = str(document[index - 1].get("text") or "") if index else ""
            current = str(sentence.get("text") or "")
            following = str(document[index + 1].get("text") or "") if index + 1 < len(document) else ""
            page = int(sentence.get("page") or 0)
            page_span = max(page_max - page_min + 1, 1)
            page_bin = min(9, int(10 * (page - page_min) / page_span))
            char_span = max(max_char_by_page.get(page, 1), 1)
            char_bin = min(4, int(5 * int(sentence.get("char_start") or 0) / char_span))
            position = f"__DOC_PAGE_{page_bin}__ __PAGE_CHAR_{char_bin}__ __DOC_PAGES_{min(page_span, 20)}__"
            labeled.append({
                **sentence,
                "_role": role,
                "_context": " ".join((previous, current, following)),
                "_context_position": " ".join((position, previous, current, following)),
            })
    return labeled

def read_jsonl(path):
    """Safely stream records from a JSONL file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def main():
    print(f"Loading sentences from {SENTENCES_JSONL_PATH}...")
    if not SENTENCES_JSONL_PATH.exists():
        print("Error: sentences.jsonl not found. Run PDF extraction pipeline first.")
        return

    sentences = add_neighbor_context(list(read_jsonl(SENTENCES_JSONL_PATH)))
    if not sentences:
        print("Error: sentences.jsonl is empty.")
        return

    print(f"Loaded {len(sentences)} total sentences.")

    # 1. Load split manifest if available, otherwise fallback to GroupShuffleSplit
    train_ids, test_ids = set(), set()
    if SPLIT_MANIFEST_PATH.exists():
        print(f"Loading split manifest from {SPLIT_MANIFEST_PATH}...")
        with SPLIT_MANIFEST_PATH.open(encoding="utf-8") as f:
            manifest = json.load(f)
            train_ids = set(map(str, manifest.get("train_text_ids", [])))
            test_ids = set(map(str, manifest.get("test_case_ids", [])))
        print(f"Manifest loaded: {len(train_ids)} train doc IDs, {len(test_ids)} test doc IDs.")
        if train_ids.intersection(test_ids):
            raise ValueError("The classifier split manifest contains train/test case overlap.")

    # 2. Filter or split sentences at the case level (preventing information leakage)
    if train_ids and test_ids:
        train_sentences = [s for s in sentences if str(s["doc_id"]) in train_ids]
        test_sentences = [s for s in sentences if str(s["doc_id"]) in test_ids]
    else:
        print("Fallback: Using GroupShuffleSplit for case-level splitting...")
        texts = [s["text"] for s in sentences]
        labels = [s["_role"] for s in sentences]
        doc_ids = [str(s["doc_id"]) for s in sentences]
        
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(texts, labels, groups=doc_ids))
        
        train_sentences = [sentences[i] for i in train_idx]
        test_sentences = [sentences[i] for i in test_idx]

    if not train_sentences or not test_sentences:
        raise ValueError(
            "No explicit heading labels were found in one classifier split; check "
            "data/processed/sentences.jsonl and split_manifest.json."
        )

    print(f"Training set: {len(train_sentences)} sentences | Test set: {len(test_sentences)} sentences")

    # Extract actual texts and silver/gold labels from dataset
    X_train_text = [s["_context"] for s in train_sentences]
    y_train = [s["_role"] for s in train_sentences]
    X_test_text = [s["_context"] for s in test_sentences]
    y_test = [s["_role"] for s in test_sentences]



    # ==========================================
    # Model 1: TF-IDF + Linear SVM Baseline
    # ==========================================
    print("\n--- Training TF-IDF + Linear SVM ---")
    svm_pipeline = Pipeline([
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words='english')),
            ('char', TfidfVectorizer(analyzer='char_wb', max_features=30000, ngram_range=(3, 5), min_df=2, max_df=0.98)),
        ])),
        ('clf', LinearSVC(random_state=42, dual="auto", class_weight="balanced"))
    ])

    svm_pipeline.fit(X_train_text, y_train)
    y_pred_svm = svm_pipeline.predict(X_test_text)
    
    print("Linear SVM Classification Report:")
    print(classification_report(y_test, y_pred_svm, zero_division=0))

    # ==========================================
    # Model 2: Conditional Random Field (CRF)
    # ==========================================
    print("\n--- Training Conditional Random Field (CRF) ---")
    
    def extract_crf_features(doc_sentences, i):
        text = doc_sentences[i]["text"]
        words = text.split()
        features = {
            'bias': 1.0,
            'word_count': len(words),
            'first_word': words[0].lower() if words else '',
            'has_digit': any(char.isdigit() for char in text),
            'text_lower': text.lower(),
        }
        if i > 0:
            features['-1:text_lower'] = doc_sentences[i-1]["text"].lower()
        else:
            features['BOS'] = True

        if i < len(doc_sentences) - 1:
            features['+1:text_lower'] = doc_sentences[i+1]["text"].lower()
        else:
            features['EOS'] = True

        return features

    def group_into_sequences(sent_list):
        sorted_sents = sorted(
            sent_list,
            key=lambda x: (str(x["doc_id"]), x.get("page", 0), x.get("char_start", 0)),
        )
        return [list(group) for _, group in groupby(sorted_sents, key=lambda x: x["doc_id"])]

    train_docs = group_into_sequences(train_sentences)
    test_docs = group_into_sequences(test_sentences)

    X_train_seq = [[extract_crf_features(doc, i) for i in range(len(doc))] for doc in train_docs]
    y_train_seq = [[s["_role"] for s in doc] for doc in train_docs]

    X_test_seq = [[extract_crf_features(doc, i) for i in range(len(doc))] for doc in test_docs]
    y_test_seq = [[s["_role"] for s in doc] for doc in test_docs]

    crf = sklearn_crfsuite.CRF(
        algorithm='lbfgs',
        c1=0.1,
        c2=0.1,
        max_iterations=50,
        all_possible_transitions=True
    )
    crf.fit(X_train_seq, y_train_seq)

    y_pred_seq = crf.predict(X_test_seq)
    print("CRF Sequence Classification Report:")
    print(crf_metrics.flat_classification_report(y_test_seq, y_pred_seq, zero_division=0))

    # ==========================================
    # Save Models to Disk
    # ==========================================
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


    joblib.dump(svm_pipeline, MODEL_DIR / "classical_tfidf_svm_classifier.joblib")
  

    joblib.dump(crf, MODEL_DIR / "classical_crf_classifier.joblib")


if __name__ == "__main__":
    main()
