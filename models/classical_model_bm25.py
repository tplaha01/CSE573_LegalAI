import json
from itertools import groupby
from pathlib import Path
import bm25s
import joblib
import numpy as np
import sklearn_crfsuite
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn_crfsuite import metrics as crf_metrics
import Stemmer

# Define absolute paths (pointing one level up from 'models/' to repository root)
ROOT_DIR = Path(__file__).resolve().parent.parent
SENTENCES_JSONL_PATH = ROOT_DIR / "data" / "processed" / "sentences.jsonl"
SPLIT_MANIFEST_PATH = ROOT_DIR / "data" / "processed" /"split_manifest.json"
MODEL_DIR = ROOT_DIR / "models"
BM25_INDEX_DIR = MODEL_DIR / "bm25_index"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def group_into_sequences(sent_list):
    sorted_sents = sorted(sent_list, key=lambda x: (str(x["doc_id"]), x.get("sent_idx", 0)))
    return [list(group) for _, group in groupby(sorted_sents, key=lambda x: str(x["doc_id"]))]


def build_crf_sequences(docs, vectorizer):
    texts = [s["text"] for doc in docs for s in doc]
    tfidf_mat = vectorizer.transform(texts)
    vocab = np.array(vectorizer.get_feature_names_out())

    X_seq, y_seq = [], []
    offset = 0
    for doc in docs:
        n = len(doc)
        doc_mat = tfidf_mat[offset : offset + n]
        offset += n

        doc_feats = []
        for i, sent in enumerate(doc):
            row = doc_mat[i].toarray().ravel()
            top_idx = np.argsort(row)[::-1][:5]
            top_terms = [vocab[j] for j in top_idx if row[j] > 0]

            feats = {
                "bias": 1.0,
                "rel_pos": round(i / max(n - 1, 1), 2),
                "has_digit": any(ch.isdigit() for ch in sent["text"]),
                "tfidf_nnz": int(np.count_nonzero(row)),
                "top_terms": "|".join(top_terms),
            }
            if i == 0:
                feats["BOS"] = True
            else:
                prev_row = doc_mat[i - 1].toarray().ravel()
                prev_top = [vocab[j] for j in np.argsort(prev_row)[::-1][:3] if prev_row[j] > 0]
                feats["-1_top_terms"] = "|".join(prev_top)
                feats["-1_cos"] = round(
                    float(np.dot(row, prev_row) / ((np.linalg.norm(row) * np.linalg.norm(prev_row)) + 1e-9)),
                    3,
                )

            if i == n - 1:
                feats["EOS"] = True
            else:
                next_row = doc_mat[i + 1].toarray().ravel()
                next_top = [vocab[j] for j in np.argsort(next_row)[::-1][:3] if next_row[j] > 0]
                feats["+1_top_terms"] = "|".join(next_top)
                feats["+1_cos"] = round(
                    float(np.dot(row, next_row) / ((np.linalg.norm(row) * np.linalg.norm(next_row)) + 1e-9)),
                    3,
                )

            doc_feats.append(feats)

        X_seq.append(doc_feats)
        if all("rhetorical_role" in s for s in doc):
            y_seq.append([s["rhetorical_role"] for s in doc])

    return X_seq, y_seq


def build_bm25_retriever(records, index_dir, stemmer):
    corpus_texts = [r["text"] for r in records]
    tokens = bm25s.tokenize(corpus_texts, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25(k1=1.5, b=0.75)
    retriever.index(tokens)
    retriever.save(str(index_dir), corpus=records)
    return retriever


def query_bm25(query_text, index_dir, stemmer, k=3):
    retriever = bm25s.BM25.load(str(index_dir), load_corpus=True, mmap=True)
    q_tokens = bm25s.tokenize(query_text, stopwords="en", stemmer=stemmer)
    top_k = min(k, len(retriever.corpus))
    docs, scores = retriever.retrieve(q_tokens, k=top_k)
    return [(docs[0, rank], float(scores[0, rank])) for rank in range(docs.shape[1])]


def main():
    print(f"Loading sentences from {SENTENCES_JSONL_PATH}...")
    sentences = list(read_jsonl(SENTENCES_JSONL_PATH))
    print(f"Loaded {len(sentences)} total sentences.")

    # 1. Load split manifest if available, otherwise fallback to GroupShuffleSplit
    train_ids, test_ids = set(), set()
    if SPLIT_MANIFEST_PATH.exists():
        with SPLIT_MANIFEST_PATH.open(encoding="utf-8") as f:
            manifest = json.load(f)
            train_ids = set(manifest.get("train_text_ids", []))
            test_ids = set(manifest.get("test_case_ids", []))

    # 2. Filter or split sentences at the case level
    if train_ids and test_ids:
        train_sentences = [s for s in sentences if s["doc_id"] in train_ids]
        test_sentences = [s for s in sentences if s["doc_id"] in test_ids]
    else:
        texts = [s["text"] for s in sentences]
        labels = [s.get("rhetorical_role", "UNKNOWN") for s in sentences]
        doc_ids = [s["doc_id"] for s in sentences]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(texts, labels, groups=doc_ids))
        train_sentences = [sentences[i] for i in train_idx]
        test_sentences = [sentences[i] for i in test_idx]

    X_train_text = [s["text"] for s in train_sentences]
    X_test_text = [s["text"] for s in test_sentences]


    # Replace with real rhetorical_role labels once ground truth is populated
    #y_train = [s.get("rhetorical_role", "FACTS" if i % 2 == 0 else "UNKNOWN") for i, s in enumerate(train_sentences)]
    #y_test = [s.get("rhetorical_role", "FACTS" if i % 2 == 0 else "UNKNOWN") for i, s in enumerate(test_sentences)]

    # Extract actual texts and silver/gold labels from dataset
    y_train = [s.get("rhetorical_role", "UNKNOWN") for s in train_sentences]
    y_test = [s.get("rhetorical_role", "UNKNOWN") for s in test_sentences]


    # 3. Train TF-IDF + Linear SVM
    print("\n--- Training TF-IDF + Linear SVM ---")
    svm_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LinearSVC(random_state=42, dual="auto")),
    ])
    svm_pipeline.fit(X_train_text, y_train)
    y_pred_svm = svm_pipeline.predict(X_test_text)
    print("Linear SVM Classification Report:")
    print(classification_report(y_test, y_pred_svm, zero_division=0))

    # 4. Train Conditional Random Field (CRF) on TF-IDF features
    print("\n--- Training Conditional Random Field (CRF) ---")
    crf_tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
    crf_tfidf.fit(X_train_text)

    train_docs = group_into_sequences(train_sentences)
    test_docs = group_into_sequences(test_sentences)

    X_train_seq, y_train_seq = build_crf_sequences(train_docs, crf_tfidf)
    X_test_seq, y_test_seq = build_crf_sequences(test_docs, crf_tfidf)

    if not y_train_seq:
        y_train_seq = [["FACTS" if j % 2 == 0 else "UNKNOWN" for j in range(len(doc))] for doc in train_docs]
    if not y_test_seq:
        y_test_seq = [["FACTS" if j % 2 == 0 else "UNKNOWN" for j in range(len(doc))] for doc in test_docs]
#algorithm="lbfgs": Uses the Limited-memory BFGS optimization algorithm (the default) to find the optimal model weights via gradient descent
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True,
    )
    crf.fit(X_train_seq, y_train_seq)
    y_pred_seq = crf.predict(X_test_seq)
    print("CRF Sequence Classification Report:")
    print(crf_metrics.flat_classification_report(y_test_seq, y_pred_seq, zero_division=0))

    # 5. Build and test BM25 retrieval index
    print("\n--- Building BM25 Retrieval Index ---")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    stemmer = Stemmer.Stemmer("english")
    build_bm25_retriever(train_sentences, BM25_INDEX_DIR, stemmer)

    # 6. Save trained classifiers into MODEL_DIR
    joblib.dump(svm_pipeline, MODEL_DIR / "tfidf_svm_classifier.joblib")
    joblib.dump({"vectorizer": crf_tfidf, "crf": crf}, MODEL_DIR / "tfidf_crf_classifier.joblib")
    print(f"\nSaved models and BM25 index to {MODEL_DIR}")


if __name__ == "__main__":
    main()
