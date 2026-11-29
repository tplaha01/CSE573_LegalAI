Classical Model

This pipeline performs three core tasks:
    1. Sentence-Level Classification (TF-IDF + Linear SVM)
    2. Sequence-Level Classification (TF-IDF + CRF)
    3. Lexical Search Indexing (BM25)

The script expects to be placed inside a subdirectory (e.g., models/ or scripts/) one level below the repository root:

repository-root/
├── data/
│   ├── processed/
│      └── sentences.jsonl       # Input sentence dataset
│          split_manifest.json   #Predefined train/test document IDs
├── models/
│   ├── classical_model_bm25.py     
│   ├── bm25_index/               
│   ├── crf_classifier.joblib
│   └── svm_classifier.joblib
└── README.md

Installation & Dependencies

pip install numpy scikit-learn sklearn-crfsuite bm25s PyStemmer joblib

Input Data Format

1. data/processed/sentences.jsonl

A JSON Lines file where each line represents a single sentence object:

{"doc_id": "case_001", "sent_idx": 0, "text": "The plaintiff filed a complaint on January 12.", "rhetorical_role": "FACTS"}
{"doc_id": "case_001", "sent_idx": 1, "text": "The defendant moved to dismiss the claim.", "rhetorical_role": "PROCEDURAL_HISTORY"}

doc_id : Unique identifier for the parent document (used for grouping sequences and preventing data leakage during splitting).

sent_idx (int, optional): Zero-based index indicating sentence order within the document.

text (str): Raw sentence text.

rhetorical_role : Ground-truth label. (Note: Currently includes a fallback dummy labeler if ground truth is missing).

2. data/split_manifest.json 
The pipeline uses predefined document IDs for deterministic train/test splitting. If omitted, it automatically falls back to a 80/20 GroupShuffleSplit grouped by doc_id.

{
  "train_text_ids": ["case_001", "case_002"],
  "test_case_ids": ["case_003"]
}

Training & Indexing

python models/train_pipeline.py

Because I was unable to load the entire dataset I have created a mock label:

line: 142
# Replace with real rhetorical_role labels once ground truth is populated
    y_train = [s.get("rhetorical_role", "FACTS" if i % 2 == 0 else "UNKNOWN") for i, s in enumerate(train_sentences)]
    y_test = [s.get("rhetorical_role", "FACTS" if i % 2 == 0 else "UNKNOWN") for i, s in enumerate(test_sentences)]

Uncomment to use real rhetorical_role labels once ground truth
# Extract actual texts and silver/gold labels from dataset
    #y_train = [s.get("rhetorical_role", "UNKNOWN") for s in train_sentences]
    #y_test = [s.get("rhetorical_role", "UNKNOWN") for s in test_sentences]

During execution, the script will:

Load and split the sentences at the document level.

Train the Linear SVM and output a scikit-learn classification report.

Extract sequence features and train the CRF (lbfgs optimization), outputting a flat sequence classification report.

Build and save the BM25 index to models/bm25_index/.

Serialize both trained classifiers to models/ using joblib.

Querying the BM25 Index

python bm25_retrieval.py --query "Enter Query" -k n (list to k)



Deep Learning  Model
Installation

pip install faiss-cpu numpy torch rank-bm25 transformers tqdm

Step 1: Build the Dense FAISS Index
Read data/processed/chunks.jsonl, compute mean-pooled, L2-normalized law-ai/InLegalBERT embeddings (up to 512 tokens, batch size 16), and save inlegalbert_faiss.index and chunk_metadata.json under models/deep_learning_index/:

Bash
python deep_learning.py

Step 2: Query Retrievers 
Query from the command line using -q / --query or positional arguments:

Bash
python scripts/evaluate_and_query.py -q "What are the grounds for bail?" -k 5

If no arguments passed it will run benchmark evaluation against data/eval/queries.jsonl

queries.jsonl

{"query": "What does Section 12 say about limitation periods?", "relevant_chunk_ids": ["chunk_1", "chunk_2"]}
{"query": "What are the statutory requirements for notice of termination?", "relevant_chunk_ids": ["doc4_p2_c0"]}
{"query": "Grounds for setting aside an arbitral award", "relevant_chunk_ids": ["104", "105", "112"]}




